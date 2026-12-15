import struct

import numpy as np

from cpg.plots import _break_gaps, _promoter_xlabel, _score_range_with_tau, figure_promoter


def test_score_range_widens_to_include_tau_above_range():
    # Every window scores above tau (a strong CpG-island promoter): the
    # reference line must not fall outside the plotted range.
    lo, hi = _score_range_with_tau(2.0, 5.0, tau=0.0)
    assert lo <= 0.0 <= hi


def test_score_range_widens_to_include_tau_below_range():
    lo, hi = _score_range_with_tau(-5.0, -2.0, tau=0.0)
    assert lo <= 0.0 <= hi


def test_score_range_unchanged_when_tau_already_inside():
    assert _score_range_with_tau(-1.0, 1.0, tau=0.0) == (-1.0, 1.0)


def test_score_range_unchanged_when_tau_is_none():
    assert _score_range_with_tau(-1.0, 1.0, tau=None) == (-1.0, 1.0)


def test_break_gaps_inserts_nan_at_a_large_gap():
    # Evenly spaced (step=1) except for one real chromosome-style gap
    # (an excluded-base region cpg.regions.segments() skipped).
    centers = np.array([0.0, 1.0, 2.0, 500.0, 501.0, 502.0])
    scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    out_centers, out_scores = _break_gaps(centers, scores)
    assert out_centers.size == 7  # one NaN inserted
    nan_idx = np.flatnonzero(np.isnan(out_centers))[0]
    assert np.isnan(out_scores[nan_idx])
    # everything before and after the break is preserved, in order
    assert out_centers[:nan_idx].tolist() == [0.0, 1.0, 2.0]
    assert out_centers[nan_idx + 1 :].tolist() == [500.0, 501.0, 502.0]


def test_break_gaps_no_op_on_evenly_spaced_data():
    centers = np.arange(10.0)
    scores = np.arange(10.0)
    out_centers, out_scores = _break_gaps(centers, scores)
    assert out_centers.tolist() == centers.tolist()
    assert out_scores.tolist() == scores.tolist()


def test_break_gaps_handles_tiny_or_degenerate_input():
    out_centers, out_scores = _break_gaps(np.array([]), np.array([]))
    assert out_centers.tolist() == []
    assert out_scores.tolist() == []

    out_centers, out_scores = _break_gaps(np.array([1.0]), np.array([2.0]))
    assert out_centers.tolist() == [1.0]
    assert out_scores.tolist() == [2.0]


def test_break_gaps_is_a_documented_no_op_at_exactly_two_points():
    # With only 2 points there is no way to establish a "typical step" to
    # compare a gap against (see the docstring) -- even a real, large gap
    # is left un-broken. Pinned here so this is a known, intentional
    # limitation rather than something that could silently regress.
    centers = np.array([0.0, 10_000.0])
    scores = np.array([1.0, 2.0])
    out_centers, out_scores = _break_gaps(centers, scores)
    assert out_centers.tolist() == [0.0, 10_000.0]
    assert out_scores.tolist() == [1.0, 2.0]


def test_break_gaps_inserts_nan_at_multiple_gaps():
    centers = np.array([0.0, 1.0, 500.0, 501.0, 1000.0, 1001.0])
    scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    out_centers, out_scores = _break_gaps(centers, scores)
    assert out_centers.size == 8  # two NaNs inserted
    nan_idxs = np.flatnonzero(np.isnan(out_centers))
    assert nan_idxs.size == 2
    assert np.all(np.isnan(out_scores[nan_idxs]))
    non_nan = out_centers[~np.isnan(out_centers)]
    assert non_nan.tolist() == centers.tolist()  # order and values preserved


def test_promoter_xlabel_notes_strand_for_a_true_tss():
    assert _promoter_xlabel("+", "TSS") == "Distance from TSS (bp, +-strand orientation)"
    assert _promoter_xlabel("-", "TSS") == "Distance from TSS (bp, --strand orientation)"


def test_promoter_xlabel_omits_strand_for_a_non_tss_center():
    # Strand is arbitrary for e.g. an island midpoint, so it must not
    # appear in the label -- printing it would misleadingly imply the
    # center has a real transcriptional orientation.
    assert _promoter_xlabel("+", "island midpoint") == "Distance from island midpoint (bp)"


def _png_dimensions(path) -> tuple[int, int]:
    with open(path, "rb") as f:
        data = f.read(24)
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def test_figure_promoter_exports_at_300_dpi(tmp_path):
    out_path = tmp_path / "fig1.png"
    figure_promoter(
        score_starts=np.arange(0, 100, 10),
        scores=np.linspace(-1, 1, 10),
        window_w=10,
        tss=50,
        strand="+",
        truth=[(40, 60)],
        markov_calls=[(42, 58)],
        hmm_raw=[(45, 55)],
        hmm_post=[(45, 55)],
        out_path=out_path,
        tau=0.0,
    )
    width, _ = _png_dimensions(out_path)
    # figsize=(10, 4) at 100 dpi (matplotlib's default) would be ~1000px
    # wide; at 300 dpi it's ~3000px even after bbox_inches="tight" cropping.
    assert width > 2000
