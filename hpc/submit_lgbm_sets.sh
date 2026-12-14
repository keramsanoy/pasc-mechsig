#!/bin/bash
# LightGBM paired ablation of the individual mechanism sets (mechsig_viral, mechsig_immuno,
# mechsig_endo): mechanism arm vs. matched clinical arm, through the same code path, grid, seeds and
# per-pair checks as the mechsig_all LightGBM ablation (scripts/run_mechanism_ablation.py
# --estimator lgbm). Writes only under results/lgbm_robustness_sets/.
#
# Usage:
#   hpc/submit_lgbm_sets.sh regress   # mechsig_all at w0_90 into _regression/, then the exact-match check
#                                     # against results/ablation_lgbm (the job exits 1 on any difference)
#   hpc/submit_lgbm_sets.sh w0_90     # the three sets in one window
#   hpc/submit_lgbm_sets.sh all       # regress, then one job per window, each held until regress succeeded
#                                     # (if regress fails they never start: bkill them)
# Afterwards, once every window has finished: python scripts/lgbm_sets_tables.py
#
# PASC_LGBM_EXPECT (default 168345,2102) refuses a cohort cache of another size. LSF_WALL overrides 08:00.

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
[[ -f "$HERE/env.local.sh" ]] && source "$HERE/env.local.sh"

TARGET="${1:?usage: hpc/submit_lgbm_sets.sh regress|all|<window>  e.g. w0_90}"
SETS="mechsig_viral,mechsig_immuno,mechsig_endo"
WINDOWS="w0_21 w0_30 w0_60 w0_90 w30_60 w60_90"
OUT="$REPO_DIR/results/lgbm_robustness_sets"
EXPECT="${PASC_LGBM_EXPECT:-168345,2102}"
RUN="python scripts/run_mechanism_ablation.py --estimator lgbm"
mkdir -p "$REPO_DIR/logs"

# submit <job name> <dependency or ""> <command>; prints the LSF job id
submit() {
    local name="$1" dep="$2" cmd="$3" dep_args=()
    [[ -n "$dep" ]] && dep_args=(-w "$dep")
    bsub -P "$LSF_ALLOCATION" -J "$name" "${dep_args[@]}" \
         -o "$REPO_DIR/logs/${name}_%J.out" \
         -e "$REPO_DIR/logs/${name}_%J.err" \
         -W "${LSF_WALL:-08:00}" -M 32000 -n 16 -q "$LSF_QUEUE" \
         -R "span[hosts=1]" -R "rusage[mem=32000]" \
         "source ~/.bashrc; conda activate $CONDA_ENV; \
          export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
                 PASC_ABLATION_WORKERS=15 PASC_SKIP_EXISTING=1 \
                 PASC_LGBM_EXPECT=$EXPECT PASC_ABLATION_EXPECT=$EXPECT; \
          cd $REPO_DIR; $cmd" \
      | tee /dev/stderr | sed -n 's/^Job <\([0-9]*\)>.*/\1/p'
}

regress() {
    submit lgbm_sets_regress_w0_90 "" \
        "$RUN --configs mechsig_all --windows w0_90 --out-dir $OUT/_regression && \
         python scripts/lgbm_sets_tables.py --regression-check"
}

window() {
    submit "lgbm_sets_$1" "$2" "$RUN --configs $SETS --windows $1 --out-dir $OUT"
}

case "$TARGET" in
    regress) regress >/dev/null ;;
    all)
        RID="$(regress)"
        [[ -n "$RID" ]] || { echo "could not read the regression job id" >&2; exit 1; }
        for W in $WINDOWS; do window "$W" "done($RID)" >/dev/null; done ;;
    w*) window "$TARGET" "" >/dev/null ;;
    *) echo "unknown target $TARGET" >&2; exit 1 ;;
esac
