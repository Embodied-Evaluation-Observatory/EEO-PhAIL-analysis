#!/usr/bin/env bash
# Regenerate every CSV in results/ and every PNG in figures/ from the fixtures
# beside this script. Only phail_episodes.csv and the two RoboTwin tables are
# inputs; everything else is computed.
#
#   bash build.sh            # full rebuild
#   bash build.sh --tables   # re-render tables and figures from existing CSVs
#
# Deterministic: seeds are fixed in the scripts, the bootstrap is 2,000
# replicates, the detection-rate experiment 200 outer trials (100 for the
# macro-KS rerun at B = 999), null calibration 400 splits per cell for the
# binary rows and 200 for the KS rows, macro-KS at 999 permutations with
# p = (1 + #)/(B + 1). Re-running on the same inputs reproduces the committed
# CSVs byte for byte and the printed digits of the paper.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0

py() { python3 "analysis/$1"; }

if [ "${1:-}" != "--tables" ]; then
  py compute_icc.py        # results/phail_icc.csv, phail_icc_manual.csv, eeo_icc.csv
  py calibration.py        # results/null_calibration.csv (binary rows), variance_decomposition.csv
  py calibration_ks.py     # macro-KS rows appended to null_calibration.csv
  py discernibility.py     # results/discernibility.csv
  py clock_estimand.py     # results/clock_icc.csv, pooled_rho.csv, discernibility_clock.csv
  py ks_resolution.py      # results/ks_type1_b999.csv, discernibility_b999.csv
  py budget.py             # results/budget.csv
  py robotwin_icc.py       # results/robotwin_task_icc.csv, robotwin_summary.csv
  py eeo_estimand.py       # results/eeo_icc.csv, eeo_overdispersion.csv, eeo_session_icc.csv, eeo_simulation.csv
fi

py tables.py               # paper/effective-sample-size.md, rendered from results/
py make_figures.py         # figures/fig1..fig4 .png

echo
echo "results/  $(ls results/*.csv | wc -l) CSVs"
echo "figures/  $(ls figures/*.png | wc -l) PNGs"