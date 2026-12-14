#!/usr/bin/env python3
"""Train -> predict -> evaluate -> figures.

Real-chromosome mode (--fold A/B) reads config.yaml's `paths` and `folds`
and needs data/ populated per the README; it is not exercised in this
repository yet. --synthetic runs the same pipeline end to end on a
synth.generate_synthetic() sequence, which needs no downloaded data and is
the fastest way to sanity-check every stage together (unit tests already
cover each function in isolation).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from cpg.evaluate import add_confusions, call_lengths, confusion, metrics, time_call
from cpg.hmm import build_hmm, collapse_to_calls, postprocess, viterbi
from cpg.markov import calls_from_scores, count_transitions, estimate_matrix, log_odds, score_chromosome
from cpg.regions import intervals_to_mask, mask_to_intervals
from cpg.synth import exaggerated_matrices, generate_synthetic


def run_synthetic(results_dir: Path, seed: int = 0) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)

    a_plus_true, a_minus_true = exaggerated_matrices()
    codes, truth = generate_synthetic(a_plus_true, a_minus_true, total_len=50_000, n_islands=5, seed=seed)

    island_runs = mask_to_intervals(truth)
    bg_runs = mask_to_intervals(~truth)

    a_plus = estimate_matrix(count_transitions(codes, island_runs))
    a_minus = estimate_matrix(count_transitions(codes, bg_runs))
    beta = log_odds(a_plus, a_minus)
    mean_len_plus = float(np.mean(call_lengths(island_runs)))
    mean_len_minus = float(np.mean(call_lengths(bg_runs)))

    w, tau = 200, 0.0
    (starts, scores), markov_time = time_call(score_chromosome, codes, beta, w, 1)
    markov_calls = calls_from_scores(starts, scores, w, tau, codes.size)
    markov_metrics = metrics(confusion(intervals_to_mask(markov_calls, codes.size), truth, np.ones(codes.size, bool)))

    log_a, log_pi = build_hmm(a_plus, a_minus, mean_len_plus, mean_len_minus)
    # repeats=1: viterbi is a pure-Python loop over positions: for a real
    # chromosome (~tens of minutes), repeating it 3x for a median is wasteful.
    path, hmm_time = time_call(viterbi, codes, log_a, log_pi, repeats=1)
    hmm_raw_calls = collapse_to_calls(path)
    hmm_post_calls = postprocess(hmm_raw_calls, max_gap=25, min_len=100)
    valid = np.ones(codes.size, dtype=bool)
    hmm_raw_metrics = metrics(confusion(intervals_to_mask(hmm_raw_calls, codes.size), truth, valid))
    hmm_post_metrics = metrics(confusion(intervals_to_mask(hmm_post_calls, codes.size), truth, valid))

    with open(results_dir / "synthetic_metrics.csv", "w") as f:
        f.write("method,sensitivity,specificity,precision,f1,seconds\n")
        for name, m, t in [
            ("markov", markov_metrics, markov_time),
            ("hmm_raw", hmm_raw_metrics, hmm_time),
            ("hmm_post", hmm_post_metrics, hmm_time),
        ]:
            f.write(f"{name},{m['sensitivity']:.4f},{m['specificity']:.4f},{m['precision']:.4f},{m['f1']:.4f},{t:.4f}\n")

    print(f"wrote {results_dir / 'synthetic_metrics.csv'}")
    print("markov:", markov_metrics)
    print("hmm_raw:", hmm_raw_metrics)
    print("hmm_post:", hmm_post_metrics)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=["A", "B"], help="real-chromosome fold (not wired up yet)")
    parser.add_argument("--synthetic", action="store_true", help="run the pipeline on synthetic data")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    if args.fold:
        raise NotImplementedError(
            "real-chromosome mode needs data/ populated per the README; use --synthetic for now"
        )
    run_synthetic(Path(args.results_dir))


if __name__ == "__main__":
    main()
