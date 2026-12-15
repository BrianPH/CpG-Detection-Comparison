"""Real-chromosome training and evaluation: load -> train -> predict -> evaluate.

Thin glue over io/regions/markov/hmm/evaluate, kept separate from
scripts/run_all.py so the fold/tier orchestration script stays a CLI shell.
"""

from __future__ import annotations

from os import PathLike
from pathlib import Path

import numpy as np

from cpg.evaluate import call_lengths, confusion, time_call
from cpg.hmm import collapse_to_calls, postprocess, viterbi
from cpg.io import encode, read_chromosome
from cpg.markov import calls_from_scores, count_transitions, estimate_matrix, score_chromosome
from cpg.regions import Interval, clip_intervals, intervals_to_mask, merge_intervals, segments

EXCLUDED = 4


def load_chromosome_codes(chrom: str, genome_dir: str | PathLike, mask_lowercase: bool) -> np.ndarray:
    seq = read_chromosome(Path(genome_dir) / f"{chrom}.fa.gz")
    return encode(seq, mask_lowercase=mask_lowercase)


def background_intervals(island_intervals: list[Interval]) -> list[Interval]:
    """Gaps between consecutive (sorted, non-overlapping) islands on one
    chromosome -- the mean of these gap lengths is L-bar-minus (mean
    distance between consecutive islands), and chromosome ends are
    excluded by construction since there is no gap past the first or last
    island."""
    ordered = sorted(island_intervals)
    gaps = []
    for (_, prev_end), (next_start, _) in zip(ordered, ordered[1:]):
        if next_start > prev_end:
            gaps.append((prev_end, next_start))
    return gaps


def valid_lengths(codes: np.ndarray, intervals: list[Interval]) -> list[int]:
    """Length of each interval counted in valid (non-excluded) bases, not
    raw genomic span. The HMM/Markov scanner never sees an excluded base --
    cpg.regions.segments() splices them out entirely rather than treating
    them as part of a run -- so a span that is e.g. half soft-masked
    repeat corresponds to far fewer actual decoder steps than its raw
    `end - start` suggests. Intervals with zero valid bases are dropped:
    they are invisible to the decoder and would otherwise drag the mean
    down for no real information."""
    valid = codes != EXCLUDED
    lengths = (int(valid[s:e].sum()) for s, e in intervals)
    return [length for length in lengths if length > 0]


def train_markov(
    train_chroms: list[str],
    genome_dir: str | PathLike,
    islands_by_chrom: dict[str, list[Interval]],
    mask_lowercase: bool,
    pseudocount: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Pool dinucleotide counts and island/gap lengths across all training
    chromosomes, then estimate (a_plus, a_minus, mean_len_plus,
    mean_len_minus) once from the pooled totals."""
    plus_counts = np.zeros((4, 4), dtype=np.int64)
    minus_counts = np.zeros((4, 4), dtype=np.int64)
    plus_lengths: list[int] = []
    minus_lengths: list[int] = []

    for chrom in train_chroms:
        codes = load_chromosome_codes(chrom, genome_dir, mask_lowercase)
        islands = merge_intervals(clip_intervals(islands_by_chrom.get(chrom, []), 0, codes.size))
        background = background_intervals(islands)

        plus_counts += count_transitions(codes, islands)
        minus_counts += count_transitions(codes, background)
        plus_lengths.extend(valid_lengths(codes, islands))
        minus_lengths.extend(valid_lengths(codes, background))

    if not plus_lengths or not minus_lengths:
        raise ValueError(
            f"no usable island/background length samples from {train_chroms}; "
            "check cpgIslandExt coverage for these chromosomes"
        )

    a_plus = estimate_matrix(plus_counts, pseudocount)
    a_minus = estimate_matrix(minus_counts, pseudocount)
    mean_len_plus = float(np.mean(plus_lengths))
    mean_len_minus = float(np.mean(minus_lengths))
    return a_plus, a_minus, mean_len_plus, mean_len_minus


def decode_chromosome(codes: np.ndarray, log_a: np.ndarray, log_pi: np.ndarray, min_len: int = 2) -> list[Interval]:
    """Viterbi-decode one chromosome segment by segment (segments.py
    guarantees no segment contains an excluded base), stitching calls back
    into whole-chromosome coordinates.

    `min_len` should be set to the same `w` the Markov scorer uses
    (see evaluate_chromosome) so the HMM decodes exactly the segments the
    Markov scorer can reach -- not some larger domain -- matching a
    methods section that excludes repeat-masked bases identically for
    both methods. The default of 2 (the smallest a Viterbi path can be)
    is for callers that don't need that parity, e.g. ad hoc decoding."""
    calls: list[Interval] = []
    for seg_start, seg_end in segments(codes, min_len=min_len):
        path = viterbi(codes[seg_start:seg_end], log_a, log_pi)
        for call_start, call_end in collapse_to_calls(path):
            calls.append((call_start + seg_start, call_end + seg_start))
    return calls


def evaluate_chromosome(
    chrom: str,
    genome_dir: str | PathLike,
    islands_by_chrom: dict[str, list[Interval]],
    mask_lowercase: bool,
    beta: np.ndarray,
    w: int,
    tau: float,
    log_a: np.ndarray,
    log_pi: np.ndarray,
    max_gap: int,
    min_len: int,
    repeats: int = 3,
) -> dict:
    """Score + call + evaluate one test chromosome with all three methods
    (markov, HMM raw, HMM post-processed).
    Returns per-chromosome confusion counts, call lists, call lengths, and
    timings so the caller can sum/concatenate across the test set.

    All three methods are scored over the SAME domain --
    segments(min_len=w), the region markov's sliding window can actually
    reach -- rather than each over its own maximal domain. markov cannot
    score a valid-but-shorter-than-w segment at all, so including those
    bases only for the HMM would hand the HMM bases markov was never in a
    position to call, making the headline comparison not apples-to-apples
    (confirmed by direct measurement: scoring each method over its own
    domain left markov's precision unchanged to 4dp while its sensitivity
    jumped, because the removed bases were exclusively TN/FN, not
    predictions). decode_chromosome is called with min_len=w so the HMM
    doesn't just get restricted at the confusion-counting step -- it
    never decodes those sub-w segments in the first place, matching a
    methods section that says repeat-masked bases are excluded identically
    for both methods: "processed" and "evaluated" base counts are now the
    same number, not two different domains reconciled after the fact."""
    codes = load_chromosome_codes(chrom, genome_dir, mask_lowercase)
    n = codes.size
    island_intervals = merge_intervals(clip_intervals(islands_by_chrom.get(chrom, []), 0, n))
    truth = intervals_to_mask(island_intervals, n)
    eval_valid = intervals_to_mask(segments(codes, min_len=w), n)

    (starts, scores), markov_time = time_call(score_chromosome, codes, beta, w, step=1, repeats=repeats)
    markov_calls = calls_from_scores(starts, scores, w, tau, n)

    hmm_raw_calls, hmm_time = time_call(decode_chromosome, codes, log_a, log_pi, min_len=w, repeats=repeats)
    hmm_post_calls = postprocess(hmm_raw_calls, max_gap=max_gap, min_len=min_len)

    return {
        "chrom": chrom,
        "n_bases": n,
        "n_eval_valid_bases": int(eval_valid.sum()),
        "island_intervals": island_intervals,
        "markov_starts": starts,
        "markov_scores": scores,
        "markov_calls": markov_calls,
        "hmm_raw_calls": hmm_raw_calls,
        "hmm_post_calls": hmm_post_calls,
        "markov_time": markov_time,
        "hmm_time": hmm_time,
        "confusion": {
            "markov": confusion(intervals_to_mask(markov_calls, n), truth, eval_valid),
            "hmm_raw": confusion(intervals_to_mask(hmm_raw_calls, n), truth, eval_valid),
            "hmm_post": confusion(intervals_to_mask(hmm_post_calls, n), truth, eval_valid),
        },
        "lengths": {
            "UCSC cpgIslandExt": call_lengths(island_intervals),
            "Markov chain calls": call_lengths(markov_calls),
            "HMM raw calls": call_lengths(hmm_raw_calls),
            "HMM post-processed calls": call_lengths(hmm_post_calls),
        },
    }
