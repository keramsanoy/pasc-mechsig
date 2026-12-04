#!/bin/bash
# Launch one LSF job per feature window for the paired mechanism ablation
# (scripts/run_mechanism_ablation.py). Each window writes to its own
# results/ablation/perc97/<window>/ directory, so the jobs never collide, and
# PASC_SKIP_EXISTING (on by default in the script) lets a re-launch resume.
#
# Prerequisites: the per-window feature matrices in cohort_parquets/ and the
# main run's outputs in results/main/perc97/<window>/strict/
# (iterations_<config>.csv and features_<config>_RF.json).
#
# Usage:
#   hpc/submit_ablation.sh w0_90                   # one window
#   for W in w0_21 w0_30 w0_60 w0_90 w30_60 w60_90; do hpc/submit_ablation.sh $W; done
#
# PASC_ABLATION_CONFIGS from the environment restricts the configurations.
# PASC_ABLATION_ESTIMATOR=lgbm runs the LightGBM robustness check instead (needs the RF
# ablation of the same window on disk; writes to results/ablation_lgbm/). LSF_WALL overrides 24:00.
#   PASC_ABLATION_ESTIMATOR=lgbm hpc/submit_ablation.sh w0_90
# Afterwards, once every window has finished: python scripts/ablation_tests.py
# (with --estimator lgbm for the LightGBM check)

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
[[ -f "$HERE/env.local.sh" ]] && source "$HERE/env.local.sh"

W="${1:?usage: hpc/submit_ablation.sh <window>  e.g. w0_90}"
EST="${PASC_ABLATION_ESTIMATOR:-rf}"
TAG="ablation${EST/#rf/}"; TAG="${TAG/lgbm/_lgbm}"
mkdir -p "$REPO_DIR/logs"

bsub -P "$LSF_ALLOCATION" \
     -J "${TAG}_${W}${PASC_ABLATION_CONFIGS:+_${PASC_ABLATION_CONFIGS//,/+}}" \
     -o "$REPO_DIR/logs/${TAG}_${W}_%J.out" \
     -e "$REPO_DIR/logs/${TAG}_${W}_%J.err" \
     -W "${LSF_WALL:-24:00}" -M 32000 -n 16 -q "$LSF_QUEUE" \
     -R "span[hosts=1]" -R "rusage[mem=32000]" \
     "source ~/.bashrc; conda activate $CONDA_ENV; \
      export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
             PASC_ABLATION_WORKERS=15 PASC_SKIP_EXISTING=1 PASC_ABLATION_ESTIMATOR=${EST} \
             PASC_ABLATION_WINDOWS=${W} ${PASC_ABLATION_CONFIGS:+PASC_ABLATION_CONFIGS=$PASC_ABLATION_CONFIGS}; \
      cd $REPO_DIR; \
      python scripts/run_mechanism_ablation.py"
