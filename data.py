"""Select scored Gen samples and read complete DNA sequences."""

import math
import random
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def repository_path(url, path=None):
    """Preserve supplied repositories; clean up only run-owned downloads."""
    if path is not None:
        path = Path(path).expanduser().resolve()
        if not (path / ".gen" / "gen.db").is_file():
            raise ValueError(f"Not an existing Gen repository: {path}")
        yield path
        return

    import gen

    with TemporaryDirectory(prefix="nvflare-example-") as temporary:
        path = Path(temporary) / "repository"
        gen.clone(url, path=path)
        yield path


def open_repository(path):
    """Open an existing repository; do not silently initialize a missing one."""
    import gen

    path = Path(path).expanduser().resolve()
    if not (path / ".gen" / "gen.db").is_file():
        raise ValueError(f"Not an existing Gen repository: {path}")
    return gen.Repository(str(path))


def split_samples(repo, score_key="Score", seed=42):
    """Select labeled samples, then reserve 20% for evaluation before reading DNA."""
    samples = sorted((s for s in repo.samples if score_key in s.metadata), key=lambda s: (s.collection, s.name))
    if len(samples) < 2:
        raise ValueError(f"Repository must contain at least two samples with {score_key!r} metadata")
    random.Random(seed).shuffle(samples)
    evaluation_size = max(1, len(samples) // 5)
    return samples[evaluation_size:], samples[:evaluation_size]


def sample_score(sample, score_key="Score"):
    try:
        score = float(sample.metadata[score_key])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Sample {sample.name}: {score_key} must be numeric") from error
    if not math.isfinite(score) or abs(score) > 3.4028234663852886e38:
        raise ValueError(f"Sample {sample.name}: {score_key} must be a finite float32 value")
    return score


def sample_rows(samples, score_key="Score"):
    """Yield one (sequence, score) per sample, keeping only one genome in memory."""
    for sample in samples:
        score = sample_score(sample, score_key)
        [sequence_graph] = sample.sequence_graphs
        [sequence] = sequence_graph.all_sequences()
        yield str(sequence), score


def region_count(path, region_size=200):
    """Number of model regions needed to keep each one about `region_size` bases long."""
    [sample, *_], _ = split_samples(open_repository(path))
    [(sequence, _)] = sample_rows([sample])
    return math.ceil(len(sequence) / region_size)


def dna_sequence(sequence):
    sequence = sequence.upper()
    if not sequence or set(sequence) - set("ACGT"):
        raise ValueError("Expected a nonempty DNA sequence containing only A/C/G/T")
    return sequence
