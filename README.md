# Multiple organizations: full-sequence score regression

In this repo, two organizations can train a shared CNN using complete DNA sequences from their local gen
repositories. Each genome has one target score from sample metadata.  Sequences and scores remain on clients; NVFlare
aggregates model parameters.

## Run federated training with the full data split

Use Python 3.11 or newer with NVFlare installed. From this directory:

```bash
python -m pip install -r requirements.txt
python job.py
```

The defaults run **160 training genomes and 40 held-out evaluation genomes per client** (320 training and 80 evaluation
genomes total), one local epoch, and one federated round. By default, Python clones
`https://www.genhub.bio/api/repos/organization-a/nvflare-data` for `site-1` and
`https://www.genhub.bio/api/repos/organization-b/nvflare-data` for `site-2` using `gen.clone`.
Each download uses a separate temporary directory owned by the run. These temporary directories are removed
when the run ends, including on setup, download, or training failure.

Use `--org_a_repo` and `--org_b_repo` to select existing local Gen repositories:

```bash
python job.py --org_a_repo /path/to/organization-a --org_b_repo /path/to/organization-b
```

Supplied paths must contain `.gen/gen.db`; missing or invalid repositories cause an error without cloning
into those paths. Supplied repositories and all other files in their directories are preserved on both success
and failure. You can supply just one path and use a temporary example download for the other organization.
Existing `organization-a/` and `organization-b/` directories are only used when explicitly selected.

## Benchmarking

To reproduce the CPU benchmark explicitly:

```bash
python job.py --num_samples 160 --eval_samples 40 --num_rounds 1 --device cpu
```

Each client prints loading/encoding time, evaluation time, training time per
round, and average training time per genome. The launcher also prints federated
wall time, including startup, communication, aggregation, and final evaluation.
CUDA/MPS work is synchronized before recording times. The automatic device
selection prefers CUDA, then Apple MPS, then CPU. Each client uses at most four CPU threads.

Sample counts are **per client** and must fit within that client's training and
evaluation splits. Each supplied organization has 200 scored samples: the
reproducible split puts 160 in training and 40 in evaluation. The benchmark limits
select from those separate splits before loading DNA, so no training genome is
used for evaluation. Five samples are for timing, not a reliable quality estimate.

## Complete sequences and model

The client reads complete DNA sequences from each organization's Gen repository and uses sample metadata (`Score`
by default) as the regression target. Unscored samples are excluded, and scored samples are split reproducibly into
training and held-out evaluation sets. Every A/C/G/T base in each selected genome is encoded and used.

The CNN learns local sequence patterns with two convolutional layers, then averages features within ordered
regions of about 200 bases to preserve position within the genome before predicting a score. Overlapping chunks and activation
checkpointing keep memory use manageable while preserving context across chunk boundaries. Training uses one complete
genome per optimizer step and one local epoch per federated round.

Each client normalizes targets using its training scores and converts predictions back to original score units for
evaluation and FedAvg aggregation. Clients report mean squared error (MSE) on held-out genomes alongside a baseline
that always predicts their training-score mean; lower MSE is better. Training-set metrics help assess local fitting,
and a final evaluation measures the aggregated model on each client's training and held-out samples.

## Prediction

A successful run saves `models/global_model.pt`, including the CNN weights and architecture configuration. It replaces
the previous checkpoint. Earlier checkpoints (v1/v2/v3) are incompatible; rerun `job.py` to
produce a strided regional-pooling CNN (v4) model. The checkpoint records the channel and region counts used for prediction.


## Run on data with a learnable signal

The scores in the example GenHub repositories are random, so no model can predict them. To see the CNN learn a
relationship, generate synthetic repositories and train on those:

```bash
python make_signal_data.py
python job.py --num_rounds 50 --device cpu \
  --org_a_repo signal-data/organization-a --org_b_repo signal-data/organization-b
python plot_mse.py   # saves models/mse.png
```

The reference is the first 20 kb of *E. coli* K-12 (U00096.3); the variants and scores are made up. Each of 200
samples per organization carries:

- each of ten causal haplotypes with probability one half. A haplotype is 30 substitutions inside one 100 bp window,
  and both organizations share the same ten.
- random background substitutions, about one per kilobase (at most 1000), which have no effect.

Its score is 50, plus or minus half the effect of each causal haplotype depending on whether it carries it (effects
range from -14 to +16), plus Gaussian noise with a standard deviation of 4.

For the whole 4.6 Mb genome, pass `--genome_length 4641652` to `make_signal_data.py` and train for 100 rounds,
which takes about an hour on a laptop.

With 50 rounds on 20 kb, held-out MSE falls to about 14, compared with about 266 for always predicting the training
mean.

## Files

- `make_signal_data.py`: synthetic Gen repositories whose scores depend on their DNA.
- `plot_mse.py`: plot held-out MSE per round from the last run.
- `job.py`: federated recipe, per-client settings, timing, and checkpoint export.
- `client.py`: full-sequence datasets, local training, evaluation, and timings.
- `data.py`: Gen sample selection and validation.
- `model.py`: shared CNN, full-sequence encoding, and device helpers.
- `predict.py`: score FASTA sequences with the saved CNN.
- `benchmark_full_sequences.py`: local timing using the same model.
- `organization-a/`, `organization-b/`: optional existing local Gen repositories, selected with the repository flags.
- `models/global_model.pt`: generated federated CNN checkpoint.

## Tests

Run repository preservation and temporary download cleanup tests without installing training dependencies:

```bash
python3 -m unittest -v test_repository_cleanup
```
