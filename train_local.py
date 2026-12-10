"""Train the shared CNN with federated averaging in one local process (no NVFlare).

Each round, every organization trains a copy of the global model on its own genomes;
the copies are then averaged. Afterwards the model is probed to find which 100 bp
windows drive its predictions, and those are compared with the generator's truth.
"""

import argparse
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
from data import open_repository, sample_rows, split_samples
from model import create_model, encode_sequence, model_spec

WINDOW = 100


def load_organization(path):
    repo = open_repository(path)
    train, validation = split_samples(repo)
    [reference] = [sample for sample in repo.samples if sample.name == "reference"]
    [graph] = reference.sequence_graphs
    [sequence] = graph.all_sequences()

    def encode(samples):
        return [(encode_sequence(dna), score) for dna, score in sample_rows(samples)]

    return encode(train), encode(validation), encode_sequence(str(sequence))


def train_epoch(model, rows, learning_rate, generator):
    """One local epoch on standardized scores, as client.py does."""
    scores = [score for _, score in rows]
    mean, scale = statistics.mean(scores), statistics.pstdev(scores) or 1.0
    model.train()
    model.normalize_output(mean, scale)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for index in torch.randperm(len(rows), generator=generator).tolist():
        bases, score = rows[index]
        optimizer.zero_grad(set_to_none=True)
        loss = (model(bases) - (score - mean) / scale) ** 2
        loss.backward()
        optimizer.step()
    model.restore_output(mean, scale)


def predict_all(model, rows):
    model.eval()
    with torch.inference_mode():
        return [model(bases).item() for bases, _ in rows]


def mean_squared_error(predictions, scores):
    return statistics.mean((prediction - score) ** 2 for prediction, score in zip(predictions, scores))


def window_effects(model, rows, reference):
    """Average change in prediction caused by each window that differs from the reference."""
    changes = defaultdict(list)
    model.eval()
    with torch.inference_mode():
        for bases, _ in rows:
            prediction = model(bases).item()
            for window in torch.nonzero(bases != reference).flatten().div(WINDOW, rounding_mode="floor").unique():
                start = int(window) * WINDOW
                reverted = bases.clone()
                reverted[start:start + WINDOW] = reference[start:start + WINDOW]
                changes[start].append(prediction - model(reverted).item())
    return {start: statistics.mean(values) for start, values in changes.items()}


def report_loci(effects, truth_path):
    loci = {locus["start"]: locus["effect"] for locus in json.loads(truth_path.read_text())["loci"]}
    ranked = sorted(effects, key=lambda start: abs(effects[start]), reverse=True)[:len(loci)]
    print(f"\nTop {len(loci)} of {len(effects)} variable windows, ranked by the model's estimated effect:")
    print(f"{'window':>16}  {'estimated':>9}  {'true':>6}")
    for start in ranked:
        true = f"{loci[start]:+.0f}" if start in loci else "none"
        print(f"{start:>7}-{start + WINDOW:<8}  {effects[start]:>+9.2f}  {true:>6}")
    print(f"Recovered {len(set(ranked) & set(loci))} of {len(loci)} causal loci")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("signal-data"), help="Output of make_signal_data.py")
    parser.add_argument("--num_rounds", type=int, default=15)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--probe_samples", type=int, default=20, help="Held-out genomes per organization to probe")
    parser.add_argument("--output", type=Path, default=Path("models/local_model.pt"))
    args = parser.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 1))

    organizations = [load_organization(args.data / name) for name in ("organization-a", "organization-b")]
    validation = [row for _, rows, _ in organizations for row in rows]
    scores = [score for _, score in validation]
    training_mean = statistics.mean(score for rows, _, _ in organizations for _, score in rows)
    baseline = mean_squared_error([training_mean] * len(scores), scores)
    print(f"{len(validation)} held-out genomes; predicting the training mean gives MSE={baseline:.1f}", flush=True)

    model = create_model()
    generator = torch.Generator().manual_seed(42)
    for round_number in range(1, args.num_rounds + 1):
        start = time.perf_counter()
        states, weights = [], []
        for train, _, _ in organizations:
            local = create_model()
            local.load_state_dict(model.state_dict())
            train_epoch(local, train, args.learning_rate, generator)
            states.append(local.state_dict())
            weights.append(len(train))
        model.load_state_dict({
            key: sum(state[key] * (weight / sum(weights)) for state, weight in zip(states, weights))
            for key in states[0]
        })
        mse = mean_squared_error(predict_all(model, validation), scores)
        print(
            f"round {round_number:>2}: held-out MSE={mse:7.1f}  R^2={1 - mse / statistics.pvariance(scores):+.3f}  "
            f"({time.perf_counter() - start:.0f}s)",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "model_spec": model_spec()}, args.output)
    print("Saved model:", args.output)

    probe = [row for _, rows, _ in organizations for row in rows[:args.probe_samples]]
    report_loci(window_effects(model, probe, organizations[0][2]), args.data / "truth.json")


if __name__ == "__main__":
    main()
