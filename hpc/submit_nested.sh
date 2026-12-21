#!/bin/bash
# LSF jobs of the strictly nested incremental analysis (scripts/run_nested.py). Every job writes its own
# files under results/nested/perc97 (random forest) or results/nested_lgbm/perc97 (LightGBM), and
# PASC_SKIP_EXISTING (on by default in the script) lets a re-launch resume.
#
# Prerequisites: the per-window feature matrices and the cohort table in cohort_parquets/, the main run's
# selections in results/main/perc97/ and the LightGBM own-selection baselines in results/ablation_lgbm/perc97/.
#
# Usage:
#   hpc/submit_nested.sh smoke      # 3 splits of every job type at w0_90 into _smoke/, then the tables
#   hpc/submit_nested.sh all        # every job, submitted in the priority order of the analysis:
#                                   #   1 combined set (arms A and B), 2 viral / immuno / endo,
#                                   #   3 _no_td / _no_eng, 4 early / late index periods, 6 arm C (all candidates)
#                                   # each LightGBM job waits for the random-forest job whose selections it uses
#   hpc/submit_nested.sh one <job name> <dependency or -> <run_nested.py arguments...>
# Afterwards, once every job has finished: python scripts/nested_tables.py
#
# PASC_NESTED_EXPECT (default 168345,2102) refuses a cohort cache of another size. LSF_WALL overrides 24:00.

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
[[ -f "$HERE/env.local.sh" ]] && source "$HERE/env.local.sh"

TARGET="${1:?usage: hpc/submit_nested.sh smoke|all|one <name> <dependency|-> <args...>}"
WINDOWS="w0_21 w0_30 w0_60 w0_90 w30_60 w60_90"
EXPECT="${PASC_NESTED_EXPECT:-168345,2102}"
mkdir -p "$REPO_DIR/logs"

# submit <job name> <dependency or -> <command>; prints the LSF job id
submit() {
    local name="$1" dep="$2" cmd="$3" dep_args=()
    [[ "$dep" != "-" && -n "$dep" ]] && dep_args=(-w "$dep")
    bsub -P "$LSF_ALLOCATION" -J "$name" "${dep_args[@]}" \
         -o "$REPO_DIR/logs/${name}_%J.out" \
         -e "$REPO_DIR/logs/${name}_%J.err" \
         -W "${LSF_WALL:-24:00}" -M 32000 -n 16 -q "$LSF_QUEUE" \
         -R "span[hosts=1]" -R "rusage[mem=32000]" \
         "source ~/.bashrc; conda activate $CONDA_ENV; \
          export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
                 PASC_NESTED_WORKERS=15 PASC_SKIP_EXISTING=1 PASC_NESTED_EXPECT=$EXPECT \
                 ${PASC_NESTED_MAX_ITERS:+PASC_NESTED_MAX_ITERS=$PASC_NESTED_MAX_ITERS}; \
          cd $REPO_DIR; $cmd" \
      | tee /dev/stderr | sed -n 's/^Job <\([0-9]*\)>.*/\1/p'
}

RUN="python scripts/run_nested.py"
SETS="mechsig_viral mechsig_immuno mechsig_endo"
SENS="mechsig_all_no_td mechsig_all_no_eng"

all() {
    # 1. combined set: random forest arm A (the three clinical references) and arm B, then LightGBM
    for W in $WINDOWS; do
        submit "nested_rf_A_$W" - "$RUN --windows $W --configs mechsig_all,mechsig_all_no_td,mechsig_all_no_eng --arms A" >/dev/null
        submit "nested_rf_B_mechsig_all_$W" - "$RUN --windows $W --configs mechsig_all --arms B" >/dev/null
        submit "nested_lgbm_A_$W" "done(nested_rf_A_$W)" \
            "$RUN --estimator lgbm --windows $W --configs mechsig_all,mechsig_all_no_td,mechsig_all_no_eng --arms A" >/dev/null
        submit "nested_lgbm_B_mechsig_all_$W" "done(nested_rf_B_mechsig_all_$W)" \
            "$RUN --estimator lgbm --windows $W --configs mechsig_all --arms B" >/dev/null
    done
    # 2. individual sets, 3. sensitivity refits
    for GROUP in "$SETS" "$SENS"; do
        for W in $WINDOWS; do
            for C in $GROUP; do
                submit "nested_rf_B_${C}_$W" - "$RUN --windows $W --configs $C --arms B" >/dev/null
                submit "nested_lgbm_B_${C}_$W" "done(nested_rf_B_${C}_$W)" \
                    "$RUN --estimator lgbm --windows $W --configs $C --arms B" >/dev/null
            done
        done
    done
    # 4. index periods: arm A refitted inside the stratum, then arm B
    for W in $WINDOWS; do
        for S in early late; do
            submit "nested_rf_${S}_$W" - "$RUN --windows $W --configs mechsig_all --arms A,B --stratum $S" >/dev/null
            submit "nested_lgbm_${S}_$W" "done(nested_rf_${S}_$W)" \
                "$RUN --estimator lgbm --windows $W --configs mechsig_all --arms A,B --stratum $S" >/dev/null
        done
    done
    # 6. optional sensitivity: arm A + every mechanism candidate
    for W in $WINDOWS; do
        submit "nested_rf_C_$W" - "$RUN --windows $W --configs mechsig_all --arms C" >/dev/null
        submit "nested_lgbm_C_$W" "done(nested_rf_C_$W)" "$RUN --estimator lgbm --windows $W --configs mechsig_all --arms C" >/dev/null
    done
}

smoke() {
    local R="$RUN --windows w0_90"
    PASC_NESTED_MAX_ITERS="${PASC_NESTED_MAX_ITERS:-3}" submit nested_smoke - \
        "$R --configs mechsig_all,mechsig_all_no_eng --arms A --verify-selection && \
         $R --configs mechsig_all,mechsig_all_no_eng --arms B,C && \
         $R --configs mechsig_all --arms A,B --stratum early && \
         $R --estimator lgbm --configs mechsig_all,mechsig_all_no_eng --arms A,B,C && \
         $R --estimator lgbm --configs mechsig_all --arms A,B --stratum early && \
         python scripts/nested_tables.py --smoke" >/dev/null
}

case "$TARGET" in
    smoke) smoke ;;
    all) all ;;
    one) shift; NAME="${1:?job name}"; DEP="${2:?dependency or -}"; shift 2; submit "$NAME" "$DEP" "$RUN $*" >/dev/null ;;
    *) echo "unknown target $TARGET" >&2; exit 1 ;;
esac
