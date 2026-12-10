"""Generate two organization Gen repositories whose scores depend on their DNA.

Ground truth: a few causal haplotypes (clusters of substitutions inside one 100 bp
window) shared by both organizations, each with its own additive effect.

    score = 50 + sum(effect * (carried - 0.5)) + Gaussian noise

Every sample also gets random background substitutions that do not affect the score.
The genome is short (20 kb) so that the CNN can learn this from a few hundred samples.
"""

import argparse
import random
from pathlib import Path

import gen

CONTIG = "synthetic"
WINDOW = 100
HAPLOTYPE_SNPS = 30
EFFECTS = (16, -14, 12, -11, 10, -9, 8, -7, 6, -5)
BASELINE = 50.0
GENOME_LENGTH = 20_000
BACKGROUND_SNPS = 20
NOISE = 4.0
SAMPLES_PER_ORGANIZATION = 200


def substitute(base, rng):
    return rng.choice([other for other in "ACGT" if other != base])


def causal_loci(reference, rng):
    """Place each haplotype in its own window, spread across the genome."""
    span = len(reference) // len(EFFECTS)
    loci = []
    for index, effect in enumerate(EFFECTS):
        start = index * span + rng.randrange(span // WINDOW) * WINDOW
        positions = sorted(rng.sample(range(start, start + WINDOW), HAPLOTYPE_SNPS))
        loci.append({
            "start": start,
            "end": start + WINDOW,
            "effect": effect,
            "variants": [[position, substitute(reference[position], rng)] for position in positions],
        })
    return loci


def sample_genotypes(reference, loci, rng):
    """Return one ({position: alt}, score) per sample."""
    causal_windows = {locus["start"] // WINDOW for locus in loci}
    samples = []
    for _ in range(SAMPLES_PER_ORGANIZATION):
        variants = {}
        while len(variants) < BACKGROUND_SNPS:
            position = rng.randrange(len(reference))
            if position // WINDOW not in causal_windows:
                variants[position] = substitute(reference[position], rng)
        score = BASELINE + rng.gauss(0, NOISE)
        for locus in loci:
            carried = rng.random() < 0.5
            score += locus["effect"] * (carried - 0.5)
            if carried:
                variants.update((position, alt) for position, alt in locus["variants"])
        samples.append((variants, score))
    return samples


def write_vcf(path, reference, samples, names):
    sites = sorted({(position, alt) for variants, _ in samples for position, alt in variants.items()})
    # One record per position, listing every alternate base seen there.
    alts = {}
    for position, alt in sites:
        alts.setdefault(position, []).append(alt)
    with path.open("w") as stream:
        stream.write("##fileformat=VCFv4.2\n##source=make_signal_data.py\n")
        stream.write(f"##contig=<ID={CONTIG},length={len(reference)}>\n")
        stream.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        stream.write("\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", *names]) + "\n")
        for position, choices in alts.items():
            genotypes = [
                str(choices.index(variants[position]) + 1) if position in variants else "0"
                for variants, _ in samples
            ]
            row = [CONTIG, str(position + 1), ".", reference[position], ",".join(choices), ".", "PASS", ".", "GT"]
            stream.write("\t".join(row + genotypes) + "\n")


def build_repository(directory, reference, samples):
    directory.mkdir(parents=True)
    fasta = directory / "reference.fa"
    fasta.write_text(f">{CONTIG}\n{reference}\n")
    names = [f"sample_{index + 1:03d}" for index in range(len(samples))]
    vcf = directory / "variants.vcf"
    write_vcf(vcf, reference, samples, names)
    repo = gen.Repository(str(directory))
    repo.import_reference_fasta(str(fasta), "reference")
    created = {sample.name: sample for sample in repo.update_with_vcf(str(vcf), reference="reference")}
    for name, (_, score) in zip(names, samples):
        created[name].add_metadata({"Score": round(score, 2)})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("signal-data"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists; remove it or choose another --output")

    rng = random.Random(1)
    reference = "".join(rng.choices("ACGT", k=GENOME_LENGTH))
    loci = causal_loci(reference, rng)
    for organization in ("organization-a", "organization-b"):
        samples = sample_genotypes(reference, loci, rng)
        build_repository(args.output / organization, reference, samples)
        print(f"Wrote {len(samples)} scored samples to {args.output / organization}", flush=True)


if __name__ == "__main__":
    main()
