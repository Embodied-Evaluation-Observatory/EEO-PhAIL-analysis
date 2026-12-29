# EEO-PhAIL-analysis

Reproduction package for *From Trial Counts to Evidence: Effective Sample Sizes and a Reporting Standard for Real-Robot VLA Benchmarks* (Zimo Li, Embodied Evaluation Observatory, 2026).

Every table and figure in the paper is rendered by a script here from a CSV in `results/`, and every CSV in `results/` is computed from a fixture in `analysis/` or `data/`. Nothing is transcribed by hand. `bash build.sh` rebuilds the lot.

## Quick start

```bash
python3 -m pip install pandas numpy matplotlib scipy
bash build.sh              # ~4 min, 2000-replicate bootstrap and two 999-permutation passes
bash build.sh --tables     # re-render tables and figures only, from the committed CSVs
```

Then `paper/effective-sample-size.md` holds the eleven tables as Markdown, and `figures/` holds the four PNGs at 300 dpi.

## Tolerance

The build is deterministic: seeds are fixed in the scripts, `PYTHONHASHSEED=0` is exported by `build.sh`, and the resampling counts are the ones printed in the paper (2,000 bootstrap replicates; 200 outer trials for the detection-rate experiment and 100 for the macro-KS rerun; 400 splits per cell for the binary null-calibration rows and 200 for the KS rows; 999 permutations at `p = (1 + #)/(B + 1)`).

* CSVs in `results/` reproduce byte for byte.
* Printed values reproduce **to the last digit shown** in the paper. Where a quantity is quoted to two decimals and the recomputation differs in the third, the paper quotes the recomputation.
* Floating-point summation order is the only source of change across machines; if a value moves, it moves in the last printed digit and the CSV diff will show it. A diff anywhere else is a real discrepancy and should be reported as an issue.

## Inputs

| file | what it is |
|---|---|
| `analysis/phail_episodes.csv` | one row per PhAIL v1.0 episode: cell (model × object), item count, operator success count, per-item placement timestamps, census duration. 594 episodes, 16 cells. |
| `data/robotwin_appendixK.csv`, `data/robotwin_appendixL.csv` | the per-task tables of RoboTwin 2.0 (arXiv:2506.18088), appendices K and L, transcribed at the 1 % resolution they are published at. |
| `data/eeo-2026-11-30/attempts.csv` | the EEO release of 2026-11-30, used only for the cross-benchmark ICC of §4.4; `checksums.txt` beside it is the release's own manifest. |

`phail_episodes.csv` is derived from the PhAIL v1.0 metadata mirror (174 MB of JSON sidecars; no parquet, no video) by `analysis/build_dataset.py`. That mirror is **not** vendored here — it is large and it belongs to the PhAIL authors. The derived per-episode table, which is what every statistic in the paper is computed from, is vendored, so the paper reproduces without the mirror. To rebuild the table from scratch, point `build_dataset.py` at a checkout of `github.com/Positronic-Robotics/phail-paper` plus the metadata mirror.

No robot was run and no policy was retrained for any number in this package.

## What each script produces

| script | output |
|---|---|
| `build_dataset.py` | `analysis/phail_episodes.csv` (needs the external mirror; not part of `build.sh`) |
| `compute_icc.py` | `results/phail_icc.csv`, `phail_icc_manual.csv`, `eeo_icc.csv` — per-cell ICC at τ = 60 s, the manual-coding cross-check, the cross-benchmark comparison |
| `calibration.py` | binary rows of `results/null_calibration.csv`, `variance_decomposition.csv` |
| `calibration_ks.py` | macro-KS rows of `results/null_calibration.csv` (superseded by `ks_resolution.py`, kept because the difference between the two is a result of the paper) |
| `discernibility.py` | `results/discernibility.csv` (200 trials × 6 pairs × 5 budgets, 50 permutations) |
| `clock_estimand.py` | `results/clock_icc.csv`, `pooled_rho.csv`, `discernibility_clock.csv` — the four estimands of §3.3 |
| `ks_resolution.py` | `results/ks_type1_b999.csv`, `discernibility_b999.csv` — the same experiments at B = 999; source of Table 5's KS column and Table 7's second KS row |
| `budget.py` | `results/budget.csv` — the planning rule of §4.6 |
| `robotwin_icc.py` | `results/robotwin_task_icc.csv`, `robotwin_summary.csv` — the trial-in-task ICC of §5.1 |
| `eeo_estimand.py` | `results/eeo_icc.csv` — the cross-benchmark ICC of §4.4. The same script also writes `eeo_overdispersion.csv`, `eeo_session_icc.csv` and `eeo_simulation.csv`, three checks the paper no longer cites (they belong to the errata record of 2026-12-06); they are kept here so the record stays recomputable, not because a section prints them |
| `check_numbers.py` | nothing; exits non-zero if a number printed in `paper/draft.md` does not trace to `results/` (`--strict` for the build) |
| `tables.py` | `paper/effective-sample-size.md` |
| `make_figures.py` | `figures/fig1`–`fig4` at 300 dpi |

## Verifying the paper's numbers

```bash
python3 analysis/check_numbers.py --strict
```

This walks `paper/draft.md`, extracts every number it prints, and matches it against `results/` and `analysis/number_allowlist.txt` (values quoted from PhAIL's own text rather than recomputed, each with the section it comes from). It is the cheap check; `build.sh` is the expensive one.

## Licence

Code: Apache-2.0 (`LICENSE-APACHE-2.0.txt`). Data, tables and figures: CC BY 4.0 (`LICENSE-CC-BY-4.0.txt`). Same split as the EEO-ERS repository.

## Citing

If you use the package, cite the paper; if you use the reporting rules, cite the standard; the archived reproduction snapshot carries its own DOI:

```
Li, Z. From Trial Counts to Evidence: Effective Sample Sizes and a Reporting
Standard for Real-Robot VLA Benchmarks. 2026. arXiv:2612.41997
```

```
EEO-ERS 0.10.0-draft, Embodied Evaluation Observatory Reporting Standard.
DOI 10.5281/zenodo.25322878 (concept DOI 10.5281/zenodo.24982254)
```

```
EEO-PhAIL-analysis reproduction snapshot (arxiv-2612.41997v1), Embodied Evaluation Observatory.
DOI 10.5281/zenodo.25756728 (concept DOI 10.5281/zenodo.25756727), anchored to commit b3922fc4be5d0ce25385a3bb3ee05f796aaf6988; the DOI covers that commit only.
```

Issues and disagreements about a number are welcome as issues; a diff that moves a published digit is the fastest way to be taken seriously.