#!/usr/bin/env python3
"""Train -> predict -> evaluate -> figures.

--tier1 reads config.yaml's `tier1` section (train=[chr19, chr20],
test=[chr21, chr22] by default) and needs data/ populated per the README
(genome FASTAs + cpgIslandExt). --synthetic runs the same stages end to end
on a synth.generate_synthetic() sequence, which needs no downloaded data
and is the fastest way to sanity-check every stage together (unit tests
already cover each function in isolation). --fold A/B (the full odd/even
autosome split) is not wired up yet.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import yaml

from cpg.evaluate import add_confusions, call_lengths, confusion, metrics, time_call
from cpg.hmm import build_hmm, collapse_to_calls, postprocess, viterbi
from cpg.io import read_cpg_island_ext
from cpg.markov import calls_from_scores, count_transitions, estimate_matrix, log_odds, score_chromosome
from cpg.pipeline import evaluate_chromosome, train_markov
from cpg.plots import figure_call_lengths, figure_promoter
from cpg.regions import clip_intervals, intervals_to_mask, mask_to_intervals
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
    (starts, scores), markov_time = time_call(score_chromosome, codes, beta, w, step=1)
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


def run_tier1(config_path: Path, results_dir: Path, max_gap: int, min_len: int) -> None:
    """Tier 1 minimal result: train on config['tier1']['train'] chromosomes,
    evaluate on config['tier1']['test'] chromosomes, write a metrics table
    and figures 1-2. One HMM post-processing setting (max_gap, min_len) is
    used directly -- the g/m and w/tau sweeps are Tier 2 work."""
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(config_path) as f:
        config = yaml.safe_load(f)

    paths = config["paths"]
    mask_lowercase = config["masking"] == "lowercase"
    train_chroms = config["tier1"]["train"]
    test_chroms = config["tier1"]["test"]
    w = config["markov"]["tier1_window"]
    tau = config["markov"]["untuned_threshold"]  # 0.0, untuned baseline
    markov_repeats = config["timing"]["repeats"]

    islands_by_chrom = read_cpg_island_ext(paths["cpg_island_ext"])

    print(f"training on {train_chroms} ...")
    a_plus, a_minus, mean_len_plus, mean_len_minus = train_markov(
        train_chroms, paths["genome_dir"], islands_by_chrom, mask_lowercase, config["markov"]["pseudocount"]
    )
    beta = log_odds(a_plus, a_minus)
    log_a, log_pi = build_hmm(a_plus, a_minus, mean_len_plus, mean_len_minus)
    np.savez(
        results_dir / "model_tier1.npz",
        a_plus=a_plus,
        a_minus=a_minus,
        beta=beta,
        mean_len_plus=mean_len_plus,
        mean_len_minus=mean_len_minus,
    )
    print(f"mean_len_plus={mean_len_plus:.1f}  mean_len_minus={mean_len_minus:.1f}")

    per_chrom = []
    for chrom in test_chroms:
        print(f"evaluating {chrom} ...")
        per_chrom.append(
            evaluate_chromosome(
                chrom,
                paths["genome_dir"],
                islands_by_chrom,
                mask_lowercase,
                beta,
                w,
                tau,
                log_a,
                log_pi,
                max_gap,
                min_len,
                repeats=markov_repeats,
            )
        )

    combined_metrics = {}
    for method in ("markov", "hmm_raw", "hmm_post"):
        combined_metrics[method] = metrics(add_confusions(*(r["confusion"][method] for r in per_chrom)))

    # All three methods are scored over the same eval domain (see
    # pipeline.evaluate_chromosome), so this base count is identical for
    # every row -- reported per-row anyway so the shared denominator
    # behind the table is visible to a reader, not just asserted in a
    # docstring.
    n_eval_valid_bases = sum(r["n_eval_valid_bases"] for r in per_chrom)
    markov_time_total = sum(r["markov_time"] for r in per_chrom)
    hmm_time_total = sum(r["hmm_time"] for r in per_chrom)
    # Throughput (not accuracy) is normalised per method by the bases it
    # actually processed: the HMM decodes segments(min_len=2), a larger
    # domain than the shared eval domain markov is restricted to.
    markov_mb = n_eval_valid_bases / 1e6
    hmm_mb = sum(r["n_hmm_processed_bases"] for r in per_chrom) / 1e6

    with open(results_dir / "tier1_metrics.csv", "w") as f:
        f.write("method,sensitivity,specificity,precision,f1,seconds_per_mb,n_eval_valid_bases,n_processed_bases\n")
        for method, seconds, mb in [
            ("markov", markov_time_total, markov_mb),
            ("hmm_raw", hmm_time_total, hmm_mb),
            ("hmm_post", hmm_time_total, hmm_mb),
        ]:
            m = combined_metrics[method]
            f.write(
                f"{method},{m['sensitivity']:.4f},{m['specificity']:.4f},"
                f"{m['precision']:.4f},{m['f1']:.4f},{seconds / mb:.4f},"
                f"{n_eval_valid_bases},{int(mb * 1e6)}\n"
            )
    print(f"wrote {results_dir / 'tier1_metrics.csv'}")
    for method, m in combined_metrics.items():
        print(method, m)
    print(f"markov: {markov_time_total:.2f}s total ({markov_time_total / markov_mb:.4f} s/Mb)")
    print(f"hmm:    {hmm_time_total:.2f}s total ({hmm_time_total / hmm_mb:.4f} s/Mb)")

    length_sets = {
        label: np.concatenate([r["lengths"][label] for r in per_chrom])
        for label in ("UCSC cpgIslandExt", "Markov chain calls", "HMM raw calls", "HMM post-processed calls")
    }
    figure_call_lengths(length_sets, results_dir / "tier1_fig2_call_lengths.png")

    # Figure 1: a representative island-containing locus on the first test
    # chromosome. No EPDnew TSS data is downloaded yet, so this centers on
    # an island midpoint rather than a true TSS -- captioned accordingly.
    r0 = per_chrom[0]
    if r0["island_intervals"]:
        mid_island = r0["island_intervals"][len(r0["island_intervals"]) // 2]
        center = (mid_island[0] + mid_island[1]) // 2
        lo, hi = max(0, center - 3000), center + 3000
        sel = (r0["markov_starts"] >= lo) & (r0["markov_starts"] < hi)
        figure_promoter(
            r0["markov_starts"][sel],
            r0["markov_scores"][sel],
            w,
            tss=center,
            strand="+",
            truth=clip_intervals(r0["island_intervals"], lo, hi),
            markov_calls=clip_intervals(r0["markov_calls"], lo, hi),
            hmm_raw=clip_intervals(r0["hmm_raw_calls"], lo, hi),
            hmm_post=clip_intervals(r0["hmm_post_calls"], lo, hi),
            out_path=results_dir / "tier1_fig1_locus.png",
            tau=tau,
        )
        print(f"wrote {results_dir / 'tier1_fig1_locus.png'} ({r0['chrom']}:{center}, not a true TSS)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=["A", "B"], help="real-chromosome fold (not wired up yet)")
    parser.add_argument("--tier1", action="store_true", help="run on config.yaml's tier1 train/test chromosomes")
    parser.add_argument("--synthetic", action="store_true", help="run the pipeline on synthetic data")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--max-gap", type=int, default=50, help="HMM postprocess: merge calls separated by < this many bp")
    parser.add_argument("--min-len", type=int, default=200, help="HMM postprocess: drop calls shorter than this")
    args = parser.parse_args()

    if args.fold:
        raise NotImplementedError("the full odd/even fold split is not wired up yet; use --tier1 or --synthetic")
    if args.tier1:
        run_tier1(Path(args.config), Path(args.results_dir), args.max_gap, args.min_len)
    else:
        run_synthetic(Path(args.results_dir))


if __name__ == "__main__":
    main()
