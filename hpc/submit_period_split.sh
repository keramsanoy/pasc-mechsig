#!/bin/bash
# Launch one LSF job per (window, stratum) for the index-period sensitivity analysis
# (scripts/run_period_split.py). Each job writes to its own
# results/ablation/perc97/period_split/<stratum>/<window>/ directory (LightGBM:
# results/ablation_lgbm/perc97/period_split/...), so the jobs never collide, and
# PASC_SKIP_EXISTING (on by default in the script) lets a re-launch resume.
#
# Prerequisites: the per-window feature matrices and the cohort table in cohort_parquets/.
#
# Usage:
#   hpc/submit_period_split.sh w0_90 early
#   for W in w0_21 w0_30 w0_60 w0_90 w30_60 w60_90; do for S in early late; do
#     hpc/submit_period_split.sh $W $S; done; done
#
# PASC_PERIOD_ESTIMATOR=lgbm runs the LightGBM check instead; it needs the RF output of the same
# window and stratum. PASC_PERIOD_WAIT_RF=1 makes the LightGBM job wait for the RF job of the same
# name (submitted earlier from this account) to finish successfully.
#   PASC_PERIOD_ESTIMATOR=lgbm PASC_PERIOD_WAIT_RF=1 hpc/submit_period_split.sh w0_90 early
# PASC_PERIOD_MAX_ITERS=n fits the first n splits only, into _smoke/ (timing probe).
# LSF_WALL overrides the 24:00 wall time.
# Afterwards, once every job has finished: python scripts/period_split_tables.py

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
[[ -f "$HERE/env.local.sh" ]] && source "$HERE/env.local.sh"

W="${1:?usage: hpc/submit_period_split.sh <window> <stratum>  e.g. w0_90 early}"
S="${2:?usage: hpc/submit_period_split.sh <window> <stratum>  e.g. w0_90 early}"
EST="${PASC_PERIOD_ESTIMATOR:-rf}"
SMOKE="${PASC_PERIOD_MAX_ITERS:+_smoke}"
NAME="period_${EST}_${S}_${W}${SMOKE}"
WAIT=()
if [[ "$EST" == "lgbm" && "${PASC_PERIOD_WAIT_RF:-0}" == "1" ]]; then
    WAIT=(-w "done(period_rf_${S}_${W}${SMOKE})")
fi
mkdir -p "$REPO_DIR/logs"

bsub -P "$LSF_ALLOCATION" \
     -J "$NAME" "${WAIT[@]}" \
     -o "$REPO_DIR/logs/${NAME}_%J.out" \
     -e "$REPO_DIR/logs/${NAME}_%J.err" \
     -W "${LSF_WALL:-24:00}" -M 32000 -n 16 -q "$LSF_QUEUE" \
     -R "span[hosts=1]" -R "rusage[mem=32000]" \
     "source ~/.bashrc; conda activate $CONDA_ENV; \
      export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
             PASC_PERIOD_WORKERS=15 PASC_SKIP_EXISTING=1 PASC_PERIOD_ESTIMATOR=${EST} \
             PASC_PERIOD_WINDOWS=${W} PASC_PERIOD_STRATA=${S} \
             ${PASC_PERIOD_MAX_ITERS:+PASC_PERIOD_MAX_ITERS=$PASC_PERIOD_MAX_ITERS}; \
      cd $REPO_DIR; \
      python scripts/run_period_split.py"
