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

Masking decision (`config.yaml: masking`): `cpgIslandExt` is computed on
repeat-masked sequence. We use `lowercase` (soft-masked bases excluded, code
4) throughout, matched against `cpgIslandExt`. Never mix this with
`masking: none` between training and evaluation.

## Running

```bash
pytest                    # unit tests, synthetic data only
python scripts/run_all.py --fold A   # requires data/ to be populated
```

## Status

Tier 1 (synthetic-data pipeline, unit tests) in progress. Real genome
download and fold evaluation not yet run in this environment.
