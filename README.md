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

The CNN learns local sequence patterns with two convolutional layers, then averages features across 100 ordered
regions to preserve coarse position within the genome before predicting a score. Overlapping chunks and activation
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


## Local run on data with a known signal (no NVFlare)

The scores in the example GenHub repositories are random, so no model can predict them. To see the CNN recover a
real relationship, generate synthetic data and train locally:

```bash
python -m pip install torch numpy gen==0.5.3
python make_signal_data.py   # writes signal-data/organization-a and organization-b
python train_local.py        # about 3 minutes on a laptop CPU
```

Both organizations share ten causal haplotypes (30 substitutions within a 100 bp window), each with an additive
effect between -14 and +16 on the score. Random background SNPs and Gaussian noise are added. The genome is 20 kb;
at 100 kb the same model did not learn the signal from 320 training genomes.

`train_local.py` runs federated averaging in a single process using the same model and data loading as the NVFlare
client. With the default seed it reaches a held-out R² of about 0.9 (MSE about 24, against 224 for predicting the
mean) and ranks all ten causal windows at the top, with the correct signs.

It uses Adam. With `client.py`'s SGD optimizer the model did not learn this data in 15 rounds, so change the
optimizer before expecting the same result from `job.py`.

## Files

- `make_signal_data.py`: synthetic Gen repositories with a known genotype-to-score model (`truth.json`).
- `train_local.py`: single-process federated training and causal-window recovery.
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
