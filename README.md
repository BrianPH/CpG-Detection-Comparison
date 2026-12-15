# CpG-Detection-Comparison

Own NumPy implementation of two CpG island detectors evaluated against the
UCSC `cpgIslandExt` track on hg38:

- a first-order **Markov chain** log-odds sliding-window scorer, and
- an **8-state HMM** ({A,C,G,T} x {island, background}) decoded with Viterbi.

See the implementation plan for full methodology, pitfalls, and schedule.

## Repository layout

```
config.yaml            # chromosomes per fold, window sizes, thresholds, masking, paths
environment.yml         # conda environment (python, numpy, matplotlib, pytest, pyyaml)
data/                   # not committed; see "Data" below
src/cpg/
  io.py                 # FASTA / cpgIslandExt / EPDnew readers, encode()
  regions.py            # interval <-> mask ops, segments()
  markov.py             # transition counts, log-odds, sliding-window scorer
  hmm.py                # 8x8 log-transition matrix, Viterbi, postprocess
  evaluate.py           # confusion counts, metrics, timing
  plots.py              # figures 1-3
  synth.py              # synthetic sequence generator with planted islands
scripts/
  run_all.py            # train -> predict -> evaluate -> figures, per fold
tests/
results/                # tables (CSV) and figures (PNG/PDF)
```

## Setup

```bash
conda env create -f environment.yml
conda activate cpg-hmm
# or: pip install numpy matplotlib pytest pyyaml
```

## Data

Not committed (see `.gitignore`). Download before running `scripts/run_all.py`
against real chromosomes; the test suite does not need any of this, it runs
on synthetic data from `src/cpg/synth.py`.

| File | Source | Notes |
|---|---|---|
| `data/genome/<chrom>.fa.gz` | https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz | Soft-masked (repeats lowercase). Split into per-chromosome files; keep chr1-chr22 only, drop `_alt`, `_random`, `chrUn_*`, `chrM`. |
| `data/cpgIslandExt.txt.gz` | https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/cpgIslandExt.txt.gz | Drop `bin` column; keep main chromosomes. |
| `data/Hs_EPDnew_006_hg38.bed` | EPDnew FTP, human version 006, hg38 | TSS windows; see plan section 1 for the UCSC `epdNew` track offset convention (+strand: `chromStart + 49`; -strand: `chromStart + 10`, i.e. `chromEnd - 50`) if using that track instead. |

`hgdownload.soe.ucsc.edu` currently fails HTTPS certificate validation (a
server-side issue, confirmed independent of any local proxy: other HTTPS
hosts validate fine). Plain HTTP from the same host works and is what we
used; verify the download against UCSC's published `md5sum.txt` in the
same directory before trusting it, since integrity is not otherwise
guaranteed over plain HTTP.

Masking decision (`config.yaml: masking`): `cpgIslandExt` is computed on
repeat-masked sequence. We use `lowercase` (soft-masked bases excluded, code
4) throughout, matched against `cpgIslandExt`. Never mix this with
`masking: none` between training and evaluation.

Evaluation domain: `cpg.markov.score_chromosome` only scans segments of at
least `w` bases (`cpg.regions.segments(min_len=w)`), so a valid-but-shorter
segment is a position the Markov scorer could never call, while the HMM
can still decode it. `cpg.pipeline.evaluate_chromosome` therefore scores
all three methods (markov, HMM raw, HMM post-processed) against that same
`segments(min_len=w)` domain for the headline metrics table, not each
method's own maximal domain -- otherwise the HMM would be compared against
bases the Markov scorer was never in a position to call, which inflates
the Markov numbers without the HMM getting equivalent credit. The HMM's
own larger domain (`segments(min_len=2)`) is still used to normalise its
timing/throughput number, since that reflects the work it actually did.

## Running

```bash
pytest                      # unit tests, synthetic data only
python scripts/run_all.py --synthetic             # synthetic smoke test, no data/ needed
python scripts/run_all.py --tier1                 # train chr19/chr20, test chr21/chr22; needs data/ populated
```

## Status

Tier 1 minimal result is done: trained on chr19/chr20, evaluated on
chr21/chr22 (`results/tier1_metrics.csv`, `results/tier1_fig1_locus.png`,
`results/tier1_fig2_call_lengths.png`). Figure 1 is centered on a
cpgIslandExt island midpoint rather than a true TSS, since no EPDnew data
has been downloaded yet -- that, the fold A/B odd/even split, the w/tau
and g/m sweeps, and the Mayne et al. gene set are Tier 2/3 work.
