#!/usr/bin/env bash
# Full pipeline in the order used for the paper. The neural steps need a CUDA GPU and take several days in total;
# the main training scripts skip finished (tag, seed) pairs, so the script can be re-run after an interruption
# (see README.md for the steps that are recomputed in full). Tables and figures are written to paper/tables and paper/figures.
set -eo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$([ -x .venv/Scripts/python ] && echo .venv/Scripts/python || echo .venv/bin/python)}  # Windows or Linux/macOS layout of the venv
mkdir -p logs results/main/tables results_stocks/main/tables results_stocks54/main/tables

universe() {  # $1 = etf | stocks, $2 = parts of 25_linear_seeds.py
    export PVOL_UNIVERSE=$1
    $PY scripts/01_download.py
    $PY scripts/02_build_panel.py
    if [ "$1" = etf ]; then
        $PY scripts/03_tune.py
        $PY scripts/55_protocol_study.py
    else  # the hyper-parameters are tuned on the ETF universe
        mkdir -p results_stocks/tuning
        cp results/tuning/best_hp.json results_stocks/tuning/
    fi
    $PY scripts/04_baselines.py
    $PY scripts/04c_shrinkage.py
    $PY scripts/26_range_benchmarks.py
    $PY scripts/05_train.py --exp main
    $PY scripts/07_descriptives.py  # needs the forecast origins of the main experiment
    $PY scripts/59_symmetry_ablation.py main pool
    $PY scripts/13_minvar.py
    $PY scripts/18_training_conditions.py pool raw
    $PY scripts/23_routes_to_invariance.py shuffle sorted tta pairs
    $PY scripts/25_linear_seeds.py $2
    $PY scripts/06_evaluate.py main
    $PY scripts/15_hypotheses.py
    $PY scripts/17_economic_tests.py
    $PY scripts/19_training_conditions_tests.py
    $PY scripts/24_routes_tests.py
    $PY scripts/29_linear_tests.py
    $PY scripts/28_robustness_analyses.py
    $PY scripts/22_compute_cost.py
}

universe etf linear 2>&1 | tee -a logs/etf.log
# ETF universe only: reproducibility of the training, EWMA loss on the tuning fold
PVOL_UNIVERSE=etf $PY scripts/31_determinism.py
PVOL_UNIVERSE=etf $PY scripts/16_tuning_ewma.py

universe stocks "linear seeds" 2>&1 | tee -a logs/stocks.log

# 54-stock subsample and its seeds 5-9; prices are read from the stock universe
export PVOL_UNIVERSE=stocks54
$PY scripts/02_build_panel.py
mkdir -p results_stocks54/tuning
cp results/tuning/best_hp.json results_stocks54/tuning/
$PY scripts/04_baselines.py
$PY scripts/23_routes_to_invariance.py subsample
$PY scripts/25_linear_seeds.py seeds
$PY scripts/06_evaluate.py main
$PY scripts/24_routes_tests.py
$PY scripts/29_linear_tests.py
unset PVOL_UNIVERSE

# second data source
PVOL_UNIVERSE=etf $PY scripts/33_data_crosscheck.py
PVOL_UNIVERSE=stocks $PY scripts/33_data_crosscheck.py
# sort key and broader search with validation over three years at h = 5 and at h = 1 and 22; equivalence, distance
# from the anchor
for u in etf stocks; do
    PVOL_UNIVERSE=$u $PY scripts/37_search_sort_key.py sortkey
    PVOL_UNIVERSE=$u $PY scripts/36_tune_wide.py
    PVOL_UNIVERSE=$u $PY scripts/37_search_sort_key.py wide
    PVOL_UNIVERSE=$u $PY scripts/36_tune_wide.py 1
    PVOL_UNIVERSE=$u $PY scripts/36_tune_wide.py 22
    PVOL_UNIVERSE=$u $PY scripts/37_search_sort_key.py wideh
    PVOL_UNIVERSE=$u $PY scripts/38_search_sort_key_tests.py
    PVOL_UNIVERSE=$u $PY scripts/39_equivalence.py
    PVOL_UNIVERSE=$u $PY scripts/40_anchor_distance.py
done
# feature ablation of Linear and networks of matched size
for u in etf stocks; do
    PVOL_UNIVERSE=$u $PY scripts/42_ablation_size.py ablation size
    PVOL_UNIVERSE=$u $PY scripts/45_ablation_size_tests.py
done
# Linear with raw inputs, test for superior predictive ability, Newey-West test and size of the tests; every model of
# the main design against its raw-input version
for u in etf stocks; do
    PVOL_UNIVERSE=$u $PY scripts/50_linear_raw.py
    PVOL_UNIVERSE=$u $PY scripts/51_raw_spa_ewc.py
    PVOL_UNIVERSE=$u $PY scripts/65_information_tests.py
done
# equal estimation cutoff: the classical models estimated on the data up to the end of Y-2, against the networks
for u in etf stocks; do
    PVOL_UNIVERSE=$u $PY scripts/04_baselines.py --cutoff-lag 2
    PVOL_UNIVERSE=$u $PY scripts/04c_shrinkage.py --cutoff-lag 2
    PVOL_UNIVERSE=$u $PY scripts/26_range_benchmarks.py --cutoff-lag 2
    PVOL_UNIVERSE=$u $PY scripts/66_equal_cutoff.py
done
# volatility targeting with costs and a leverage limit, samples of assets, positions with zero weight
for u in etf stocks; do
    PVOL_UNIVERSE=$u $PY scripts/58_voltarget_costs.py
    PVOL_UNIVERSE=$u $PY scripts/61_sample_checks.py
    PVOL_UNIVERSE=$u $PY scripts/63_zero_weights.py
done
# Holm correction over each kind of comparison (both universes), then precision of every comparison and global
# multiplicity
$PY scripts/60_holm_families.py
$PY scripts/32_precision_multiplicity.py

# tables and figures for both universes
$PY scripts/10_tables_tex.py
$PY scripts/20_scoreboard.py
$PY scripts/09_figures.py
$PY scripts/53_forest_plot.py
# numbers quoted in the text; their statements describe the results of the paper, not those of the smoke run
[ "$PVOL_SMOKE" = 1 ] || $PY scripts/64_paper_numbers.py
bash scripts/collect_results.sh
