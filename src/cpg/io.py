"""Readers for FASTA chromosomes, cpgIslandExt, and EPDnew TSS files.

None of the real-data paths here are exercised by the test suite (tests run
on synthetic data from cpg.synth); they are wired up for scripts/run_all.py
once data/ has been populated per the README.
"""

from __future__ import annotations

import gzip
from collections import defaultdict
from collections.abc import Iterator
from os import PathLike

import numpy as np

from cpg.regions import Interval, clip_intervals, merge_intervals

EXCLUDED = 4

_UPPER_CODE = {"A": 0, "C": 1, "G": 2, "T": 3}


def _opener(path: str | PathLike):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path, "rt")


def encode(seq: str, mask_lowercase: bool) -> np.ndarray:
    """Encode a sequence string to uint8 codes: A=0, C=1, G=2, T=3, 4 =
    N/excluded. If mask_lowercase, soft-masked (lowercase) bases are also
    excluded (code 4); otherwise they are folded to their uppercase code."""
    arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    table = np.full(256, EXCLUDED, dtype=np.uint8)
    for base, code in _UPPER_CODE.items():
        table[ord(base)] = code
        if not mask_lowercase:
            table[ord(base.lower())] = code
    return table[arr]


def iter_fasta_records(path: str | PathLike) -> Iterator[tuple[str, str]]:
    """Yield (record_name, sequence) for every record in a (optionally
    gzipped) FASTA file. record_name is the header up to the first
    whitespace, without the leading '>'."""
    name: str | None = None
    chunks: list[str] = []
    with _opener(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(chunks)
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
    if name is not None:
        yield name, "".join(chunks)


def read_chromosome(path: str | PathLike, chrom: str | None = None) -> str:
    """Read a single chromosome's raw sequence from a FASTA file. If the
    file holds one record, `chrom` is optional; for a multi-record file
    (e.g. the full hg38.fa.gz), `chrom` selects the matching header."""
    for name, seq in iter_fasta_records(path):
        if chrom is None or name == chrom:
            return seq
    raise KeyError(f"chromosome {chrom!r} not found in {path}")


MAIN_CHROMS = [f"chr{i}" for i in range(1, 23)]


def read_cpg_island_ext(path: str | PathLike) -> dict[str, list[Interval]]:
    """Read cpgIslandExt.txt(.gz), dropping the `bin` column, keeping only
    chr1-chr22. Columns: bin, chrom, chromStart, chromEnd, name, length,
    cpgNum, gcNum, perCpg, perGc, obsExp.

    Detects whether the leading `bin` column is present (11 fields) or
    absent, e.g. a Table Browser export (10 fields), so a differently
    exported file doesn't silently parse as all-empty."""
    main = set(MAIN_CHROMS)
    result: dict[str, list[Interval]] = {c: [] for c in MAIN_CHROMS}
    total_lines = 0
    with _opener(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            total_lines += 1
            fields = line.split("\t")
            if len(fields) == 11:
                chrom, start, end = fields[1], fields[2], fields[3]
            elif len(fields) == 10:
                chrom, start, end = fields[0], fields[1], fields[2]
            else:
                raise ValueError(f"unexpected cpgIslandExt column count ({len(fields)}) in {path}")
            if chrom not in main:
                continue
            result[chrom].append((int(start), int(end)))
    if total_lines and not any(result.values()):
        raise RuntimeError(
            f"parsed {total_lines} lines from {path} but found no chr1-chr22 intervals; check column layout"
        )
    return result


def read_epdnew_bed(path: str | PathLike) -> list[dict]:
    """Read an EPDnew BED file (6 columns: chrom, chromStart, chromEnd,
    name, score, strand). Each feature spans 49 bp upstream of the TSS, the
    TSS itself, and 10 bp downstream (60 bp total in genomic +-strand
    coordinates, regardless of the feature's own strand).

    On the + strand, upstream is the low-coordinate side, so
    TSS = chromStart + 49. On the - strand, transcription runs toward
    decreasing coordinates, so upstream is the *high*-coordinate side and
    downstream the low-coordinate side: TSS = chromStart + 10
    (equivalently chromEnd - 50). Verify this convention against the
    Genome Browser on one + and one - strand gene before trusting it on a
    new file."""
    records = []
    with _opener(path) as f:
        for line in f:
            if not line.strip() or line.startswith(("track", "#")):
                continue
            fields = line.rstrip("\n").split("\t")
            chrom, start, end = fields[0], int(fields[1]), int(fields[2])
            name = fields[3] if len(fields) > 3 else ""
            strand = fields[5] if len(fields) > 5 else "+"
            tss = start + 49 if strand == "+" else start + 10
            records.append({"chrom": chrom, "tss": tss, "strand": strand, "name": name})
    return records


def tss_windows(
    records: list[dict],
    upstream: int = 2500,
    downstream: int = 2500,
    chrom_lengths: dict[str, int] | None = None,
) -> dict[str, list[Interval]]:
    """[TSS - upstream, TSS + downstream) per record, clipped to chromosome
    bounds (if chrom_lengths given) and merged per chromosome."""
    by_chrom: dict[str, list[Interval]] = defaultdict(list)
    for r in records:
        by_chrom[r["chrom"]].append((r["tss"] - upstream, r["tss"] + downstream))

    result: dict[str, list[Interval]] = {}
    for chrom, intervals in by_chrom.items():
        if chrom_lengths and chrom in chrom_lengths:
            intervals = clip_intervals(intervals, 0, chrom_lengths[chrom])
        else:
            intervals = [(max(0, s), e) for s, e in intervals]
        result[chrom] = merge_intervals(intervals)
    return result
