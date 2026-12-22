#!/usr/bin/env bash
# Copy the small result files of the analyses of the article (tables of the evaluation, tuning choices, evaluation
# portfolios) from the results* directories, which are not under version control, to replication/, which is, together
# with the test origins of every horizon (origins.npy, a few kB; the tables need their number). Only the files listed
# below are copied, so files left by earlier versions of the pipeline do not return. Not copied: the forecasts
# (results*/*/h*/preds, about 16 GB), the training histories (info/), the targets and the per-subset minimum-variance
# records (minvar_h5.csv). replication/ is replaced only when the tables folders of all three result directories exist.
set -eo pipefail
cd "$(dirname "$0")/.."
TABLES="anchor_distance compute_cost conditions_levels cutoff_levels determinism differential_kurtosis economic_tests equivalence
ewc_size global_multiplicity hypotheses hypotheses_checks hypotheses_conditions hypotheses_excl_year hypotheses_linear
hypotheses_cutoff hypotheses_information hypotheses_raw hypotheses_routes hypotheses_sample hypotheses_search losses_h1 losses_h5 losses_h22 perm_h1 perm_h5
perm_h22 precision routes_levels seed_sd spa var_h1 var_t_fhs voltarget_costs voltarget_costs_tests zero_weights"
TUNING="best_hp.json best_hp_wide.json best_hp_wide_h1.json best_hp_wide_h22.json ewma_validation.csv protocol_study.txt
tuning_log.jsonl tuning_log_wide.jsonl tuning_log_wide_h1.jsonl tuning_log_wide_h22.jsonl"
DESCRIPTIVES="data_crosscheck.csv origins_per_year.csv sample.csv"
for R in results results_stocks results_stocks54; do
    [ -d "$R/main/tables" ] || { echo "$R/main/tables not found: replication/ not changed"; exit 1; }
done
TMP=$(mktemp -d replication.tmp.XXXX)
trap 'rm -rf "$TMP"' EXIT
copy() {  # $1 = source directory, $2 = target directory, then the file names
    local src=$1 dst=$2
    shift 2
    for f in "$@"; do
        [ -s "$src/$f" ] || continue
        mkdir -p "$dst"
        cp "$src/$f" "$dst/"
    done
}
for R in results results_stocks results_stocks54; do
    copy "$R/main" "$TMP/$R/main" portfolios.json perm_portfolios.json
    for H in "$R/main"/h*; do
        copy "$H" "$TMP/$H" origins.npy
    done
    # shellcheck disable=SC2086
    copy "$R/main/tables" "$TMP/$R/main/tables" $(for t in $TABLES; do echo "$t.csv"; done)
    # shellcheck disable=SC2086
    copy "$R/tuning" "$TMP/$R/tuning" $TUNING
    # shellcheck disable=SC2086
    copy "$R/descriptives" "$TMP/$R/descriptives" $DESCRIPTIVES
done
[ -f replication/tables.sha256 ] && cp replication/tables.sha256 "$TMP/"  # written by scripts/check_tables.sh --update
rm -rf replication
mv "$TMP" replication
trap - EXIT
du -sh replication
