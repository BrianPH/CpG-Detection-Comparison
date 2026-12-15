"""Figures 1-3: promoter score/call tracks, call-length ECDFs, F1 heatmap.

Colors are fixed per method across every figure (never reassigned by rank),
taken from the project's validated categorical palette: UCSC cpgIslandExt =
blue, Markov chain calls = orange, raw HMM calls = aqua, post-processed HMM
calls = yellow. The score line itself uses primary ink, since it is a
magnitude track rather than a categorical series.
"""

from __future__ import annotations

from os import PathLike

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from cpg.regions import Interval

INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#fcfcfb"

COLOR_TRUTH = "#2a78d6"
COLOR_MARKOV = "#eb6834"
COLOR_HMM_RAW = "#1baf7a"
COLOR_HMM_POST = "#eda100"

_BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def _rel(pos: int, tss: int, strand: str) -> int:
    d = pos - tss
    return -d if strand == "-" else d


def _score_range_with_tau(score_lo: float, score_hi: float, tau: float | None) -> tuple[float, float]:
    """Widen (score_lo, score_hi) to include tau, if given, so the
    threshold reference line is always inside the plotted range -- even
    when every score in the window lies above (or below) it."""
    if tau is None:
        return score_lo, score_hi
    return min(score_lo, tau), max(score_hi, tau)


def _promoter_xlabel(strand: str, center_label: str) -> str:
    """Strand is only meaningful relative to a real TSS; a non-TSS center
    (e.g. a cpgIslandExt island midpoint) has no real strand, so it's
    omitted from the label rather than printing an arbitrary one."""
    if center_label == "TSS":
        return f"Distance from TSS (bp, {strand}-strand orientation)"
    return f"Distance from {center_label} (bp)"


def _break_gaps(rel_centers: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Insert a NaN wherever consecutive (sorted) window centers are much
    further apart than the typical step, so plotting the line doesn't
    interpolate a score across a region that cpg.regions.segments() never
    scored (an excluded-base gap on a real chromosome).

    With 2 or fewer points there's no way to tell a real gap from the
    typical spacing (a "typical step" needs at least two diffs to compare
    against), so this is a no-op below that size -- cosmetic-only, and not
    a concern in practice since a real figure has thousands of points."""
    if rel_centers.size <= 2:
        return rel_centers, scores
    step = np.median(np.diff(rel_centers))
    if not step > 0:
        return rel_centers, scores
    gap_after = np.flatnonzero(np.diff(rel_centers) > 3 * step)
    return (
        np.insert(rel_centers, gap_after + 1, np.nan),
        np.insert(scores, gap_after + 1, np.nan),
    )


def figure_promoter(
    score_starts,
    scores,
    window_w: int,
    tss: int,
    strand: str,
    truth: list[Interval],
    markov_calls: list[Interval],
    hmm_raw: list[Interval],
    hmm_post: list[Interval],
    out_path: str | PathLike,
    tau: float | None = None,
    center_label: str = "TSS",
) -> None:
    """Figure 1: raw Markov log-odds score (line), with the calling
    threshold `tau` drawn as a reference line, plus horizontal call bars
    for the reference track and each method, for one promoter. The x-axis
    is distance from `center_label` (the position passed as `tss`).

    `center_label` defaults to "TSS", in which case the strand is noted
    too, since it's meaningful for a real transcription start site. For a
    center that isn't a true TSS (e.g. a cpgIslandExt island midpoint,
    used when no EPDnew data is available), pass e.g.
    center_label="island midpoint" -- strand is arbitrary there, so it's
    omitted from the axis label.

    The score is plotted on its own raw scale (not normalised) so that
    where the line crosses `tau` is visible directly — that crossing is
    what the figure exists to show."""
    centers = score_starts + window_w / 2
    rel_centers = np.array([_rel(c, tss, strand) for c in centers], dtype=float)
    order = np.argsort(rel_centers)
    rel_centers = rel_centers[order]
    ordered_scores = np.asarray(scores)[order]
    rel_centers, ordered_scores = _break_gaps(rel_centers, ordered_scores)

    fig, ax = plt.subplots(figsize=(10, 4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.plot(rel_centers, ordered_scores, color=INK, lw=1.5, label="Markov log-odds score")
    if tau is not None:
        ax.axhline(tau, color=MUTED, lw=1, ls=":", label=f"tau = {tau:g}")

    # Reserve a band below the lowest score for the four call tracks, so
    # they stay on the same single axis as the score line instead of a
    # second y-scale.
    if np.any(np.isfinite(ordered_scores)):
        score_lo, score_hi = float(np.nanmin(ordered_scores)), float(np.nanmax(ordered_scores))
    else:
        score_lo, score_hi = 0.0, 1.0
    score_lo, score_hi = _score_range_with_tau(score_lo, score_hi, tau)
    band = max(score_hi - score_lo, 1e-6) * 0.5
    track_ys = [score_lo - band * frac for frac in (0.2, 0.4, 0.6, 0.8)]

    tracks = [
        ("UCSC cpgIslandExt", truth, track_ys[0], COLOR_TRUTH),
        ("Markov chain calls", markov_calls, track_ys[1], COLOR_MARKOV),
        ("HMM raw calls", hmm_raw, track_ys[2], COLOR_HMM_RAW),
        ("HMM post-processed calls", hmm_post, track_ys[3], COLOR_HMM_POST),
    ]
    for label, intervals, y, color in tracks:
        ax.plot([], [], color=color, lw=6, label=label)
        for s, e in intervals:
            s_rel, e_rel = _rel(s, tss, strand), _rel(e, tss, strand)
            lo, hi = sorted((s_rel, e_rel))
            ax.plot([lo, hi], [y, y], color=color, lw=6, solid_capstyle="butt")

    ax.axvline(0, color=BASELINE, lw=0.75, ls="--")
    ax.set_xlabel(_promoter_xlabel(strand, center_label), color=INK)
    ax.set_ylabel("Markov log-odds score / call tracks", color=INK)
    ax.set_ylim(score_lo - band * 1.05, score_hi + band * 0.1)
    ax.tick_params(colors=MUTED)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(BASELINE)
    ax.grid(axis="y", color=GRID, lw=0.5)
    # Below the plot, not overlapping the score line: the line's peak can
    # land anywhere, including the plot's corners.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE, dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_call_lengths(length_sets: dict[str, "object"], out_path: str | PathLike) -> None:
    """Figure 2: call-length ECDF (log x-axis) for the reference track and
    each method. `length_sets` maps a label already matched to one of
    {"UCSC cpgIslandExt", "Markov chain calls", "HMM raw calls", "HMM
    post-processed calls"} to an array of call lengths."""
    color_by_label = {
        "UCSC cpgIslandExt": COLOR_TRUTH,
        "Markov chain calls": COLOR_MARKOV,
        "HMM raw calls": COLOR_HMM_RAW,
        "HMM post-processed calls": COLOR_HMM_POST,
    }

    fig, ax = plt.subplots(figsize=(6, 4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for label, lengths in length_sets.items():
        lengths = np.asarray(lengths)
        if lengths.size == 0:
            continue
        sorted_lengths = np.sort(lengths)
        ecdf = np.arange(1, sorted_lengths.size + 1) / sorted_lengths.size
        ax.step(
            sorted_lengths,
            ecdf,
            where="post",
            color=color_by_label.get(label, MUTED),
            lw=2,
            label=label,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Call length (bp, log scale)", color=INK)
    ax.set_ylabel("ECDF", color=INK)
    ax.tick_params(colors=MUTED)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(BASELINE)
    ax.grid(color=GRID, lw=0.5)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE, dpi=300)
    plt.close(fig)


def figure_f1_heatmap(ws: list[int], taus: list[float], f1_grid, out_path: str | PathLike) -> None:
    """Optional supplement: F1 heatmap over window width w (rows) and
    threshold tau (columns), using the single-hue sequential blue ramp.
    Color scale is fixed to [0, 1] (F1's own range) so panels from
    different runs stay comparable."""
    cmap = LinearSegmentedColormap.from_list("blue_seq", _BLUE_RAMP)

    fig, ax = plt.subplots(figsize=(6, 5), facecolor=SURFACE)
    im = ax.imshow(f1_grid, aspect="auto", origin="lower", cmap=cmap, vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(taus)))
    ax.set_xticklabels([f"{t:g}" for t in taus], rotation=45, ha="right", color=MUTED)
    ax.set_yticks(range(len(ws)))
    ax.set_yticklabels(ws, color=MUTED)
    ax.set_xlabel("tau", color=INK)
    ax.set_ylabel("window width w", color=INK)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("F1", color=INK)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE, dpi=300)
    plt.close(fig)
