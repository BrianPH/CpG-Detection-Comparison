import gzip

import numpy as np
import pytest

from cpg.hmm import build_hmm
from cpg.markov import log_odds
from cpg.pipeline import background_intervals, decode_chromosome, evaluate_chromosome, train_markov, valid_lengths
from cpg.synth import exaggerated_matrices


def test_background_intervals_are_gaps_between_sorted_islands():
    islands = [(1000, 1100), (500, 600), (2000, 2050)]
    assert background_intervals(islands) == [(600, 1000), (1100, 2000)]


def test_background_intervals_empty_for_fewer_than_two_islands():
    assert background_intervals([]) == []
    assert background_intervals([(10, 20)]) == []


def test_decode_chromosome_respects_min_len():
    # Two valid segments (50bp, 10bp) separated by an excluded base.
    # With min_len=2 (default) both get decoded; with min_len=50, the
    # 10bp segment is skipped entirely -- not just excluded afterwards.
    rng = np.random.default_rng(0)
    seg1 = rng.integers(0, 4, size=50).astype(np.uint8)
    seg2 = rng.integers(0, 4, size=10).astype(np.uint8)
    codes = np.concatenate([seg1, [4], seg2])  # 4 = excluded
    log_a, log_pi = build_hmm(*exaggerated_matrices(), mean_len_plus=20.0, mean_len_minus=20.0)

    calls_default = decode_chromosome(codes, log_a, log_pi)
    calls_restricted = decode_chromosome(codes, log_a, log_pi, min_len=50)

    assert all(end <= 50 for start, end in calls_restricted)  # never touches seg2 (positions 51-60)
    assert calls_restricted == [c for c in calls_default if c[1] <= 50]


def test_background_intervals_skips_touching_islands():
    # adjacent islands with no gap between them contribute nothing
    assert background_intervals([(0, 10), (10, 20), (30, 40)]) == [(20, 30)]


def test_valid_lengths_counts_only_non_excluded_bases():
    # codes: 10 bases, with excluded (4) bases at positions 2-4 inside the
    # interval -- raw span is 8, but only 5 bases are actually visible to
    # the decoder.
    codes = np.array([0, 1, 4, 4, 4, 1, 2, 3, 0, 1], dtype=np.uint8)
    lengths = valid_lengths(codes, [(0, 8)])
    assert lengths == [5]


def test_valid_lengths_drops_fully_excluded_intervals():
    codes = np.array([0, 1, 4, 4, 4, 1, 2, 3], dtype=np.uint8)
    lengths = valid_lengths(codes, [(2, 5), (0, 8)])
    assert lengths == [5]  # the fully-excluded (2, 5) interval is dropped


def _write_chromosome(genome_dir, chrom, seq):
    genome_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(genome_dir / f"{chrom}.fa.gz", "wt") as f:
        f.write(f">{chrom}\n{seq}\n")


def test_train_markov_raises_when_no_islands_on_any_training_chromosome(tmp_path):
    genome_dir = tmp_path / "genome"
    _write_chromosome(genome_dir, "chrTest", "ACGT" * 100)
    with pytest.raises(ValueError):
        train_markov(["chrTest"], genome_dir, {}, mask_lowercase=True, pseudocount=1.0)


def test_train_markov_uses_valid_base_length_not_raw_span(tmp_path):
    # Two islands, each with a soft-masked (lowercase, excluded under
    # mask_lowercase=True) middle: raw span is 60, but only 40 bases are
    # valid. mean_len_plus must reflect the 40, not the 60 -- this is a
    # regression test for the bug where it used `end - start` directly.
    genome_dir = tmp_path / "genome"
    island_seq = "ACGT" * 5 + "acgt" * 5 + "ACGT" * 5  # 20 valid + 20 excluded + 20 valid = 40 valid / 60 raw
    gap_seq = "ACGT" * 1235  # 4940 valid bases, bridges island 1's end (60) to island 2's start (5000)
    seq = island_seq + gap_seq + island_seq
    _write_chromosome(genome_dir, "chrTest", seq)

    islands_by_chrom = {"chrTest": [(0, 60), (5000, 5060)]}
    a_plus, a_minus, mean_len_plus, mean_len_minus = train_markov(
        ["chrTest"], genome_dir, islands_by_chrom, mask_lowercase=True, pseudocount=1.0
    )
    assert mean_len_plus == pytest.approx(40.0)
    assert mean_len_minus == pytest.approx(4940.0)
    assert a_plus.shape == (4, 4)
    assert np.allclose(a_plus.sum(axis=1), 1.0)


def test_evaluate_chromosome_scores_all_methods_over_the_same_shared_domain(tmp_path):
    # Three valid segments separated by N-gaps: 50bp (too short for a
    # w=100 markov window, long enough for the HMM's min_len=2), 300bp
    # (long enough for both), and 1bp (too short for either). Regression
    # test: all three methods' confusion totals must match the SAME
    # domain (segments(min_len=w) -- what markov can reach), not each
    # method's own maximal domain, or the headline comparison hands the
    # HMM bases markov was never in a position to call.
    genome_dir = tmp_path / "genome"
    seg1 = "ACGT" * 12 + "AC"  # 50bp
    seg2 = "ACGT" * 75  # 300bp
    seg3 = "A"  # 1bp
    seq = seg1 + "N" * 10 + seg2 + "N" * 10 + seg3
    _write_chromosome(genome_dir, "chrTest", seq)

    islands_by_chrom = {"chrTest": [(70, 170)]}  # inside seg2, which spans [60, 360)
    a_plus, a_minus = exaggerated_matrices()
    beta = log_odds(a_plus, a_minus)
    log_a, log_pi = build_hmm(a_plus, a_minus, mean_len_plus=50.0, mean_len_minus=50.0)

    result = evaluate_chromosome(
        "chrTest",
        genome_dir,
        islands_by_chrom,
        mask_lowercase=True,
        beta=beta,
        w=100,
        tau=0.0,
        log_a=log_a,
        log_pi=log_pi,
        max_gap=0,
        min_len=0,
    )

    def total(method):
        c = result["confusion"][method]
        return c["TP"] + c["FP"] + c["TN"] + c["FN"]

    # All three share the same denominator: only seg2 (seg1 is 50bp,
    # shorter than w=100, so markov never scores it -- and decode_chromosome
    # is now called with min_len=w too, so the HMM never even decodes
    # seg1, not just excluded from the confusion count after the fact).
    assert total("markov") == 300
    assert total("hmm_raw") == 300
    assert total("hmm_post") == 300
    assert result["n_eval_valid_bases"] == 300
