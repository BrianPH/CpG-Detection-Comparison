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
) -> None:
    """Figure 1: normalised Markov log-odds score (line) plus horizontal
    call bars for the reference track and each method, for one promoter.
    The x-axis is distance from the TSS, oriented by `strand`."""
    centers = score_starts + window_w / 2
    rel_centers = [_rel(c, tss, strand) for c in centers]
    order = sorted(range(len(rel_centers)), key=lambda i: rel_centers[i])
    rel_centers = [rel_centers[i] for i in order]
    ordered_scores = scores[order]
    if ordered_scores.size:
        lo, hi = ordered_scores.min(), ordered_scores.max()
        norm_scores = (ordered_scores - lo) / (hi - lo + 1e-12)
    else:
        norm_scores = ordered_scores

    fig, ax = plt.subplots(figsize=(10, 4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.plot(rel_centers, norm_scores, color=INK, lw=1.5, label="Markov log-odds (normalised)")

    tracks = [
        ("UCSC cpgIslandExt", truth, 0.9, COLOR_TRUTH),
        ("Markov chain calls", markov_calls, 0.7, COLOR_MARKOV),
        ("HMM raw calls", hmm_raw, 0.5, COLOR_HMM_RAW),
        ("HMM post-processed calls", hmm_post, 0.3, COLOR_HMM_POST),
    ]
    for label, intervals, y, color in tracks:
        ax.plot([], [], color=color, lw=6, label=label)
        for s, e in intervals:
            s_rel, e_rel = _rel(s, tss, strand), _rel(e, tss, strand)
            lo, hi = sorted((s_rel, e_rel))
            ax.plot([lo, hi], [y, y], color=color, lw=6, solid_capstyle="butt")

    ax.axvline(0, color=BASELINE, lw=0.75, ls="--")
    ax.set_xlabel(f"Distance from TSS (bp, {strand}-strand orientation)", color=INK)
    ax.set_ylabel("Normalised score / call tracks", color=INK)
    ax.set_ylim(-0.05, 1.05)
    ax.tick_params(colors=MUTED)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(BASELINE)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)


def figure_call_lengths(length_sets: dict[str, "object"], out_path: str | PathLike) -> None:
    """Figure 2: call-length ECDF (log x-axis) for the reference track and
    each method. `length_sets` maps a label already matched to one of
    {"UCSC cpgIslandExt", "Markov chain calls", "HMM raw calls", "HMM
    post-processed calls"} to an array of call lengths."""
    import numpy as np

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
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)


def figure_f1_heatmap(ws: list[int], taus: list[float], f1_grid, out_path: str | PathLike) -> None:
    """Optional supplement: F1 heatmap over window width w (rows) and
    threshold tau (columns), using the single-hue sequential blue ramp."""
    cmap = LinearSegmentedColormap.from_list("blue_seq", _BLUE_RAMP)

    fig, ax = plt.subplots(figsize=(6, 5), facecolor=SURFACE)
    im = ax.imshow(f1_grid, aspect="auto", origin="lower", cmap=cmap)
    ax.set_xticks(range(len(taus)))
    ax.set_xticklabels([f"{t:g}" for t in taus], rotation=45, ha="right", color=MUTED)
    ax.set_yticks(range(len(ws)))
    ax.set_yticklabels(ws, color=MUTED)
    ax.set_xlabel("tau", color=INK)
    ax.set_ylabel("window width w", color=INK)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("F1", color=INK)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)
