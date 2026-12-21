#!/usr/bin/env bash
# Rebuild every table of the article and of the supplementary material and the numbers quoted in their text
# (paper/numbers.tex) from the result files and compare them with the checksums in replication/tables.sha256. In a
# fresh clone the result files are taken from replication/, so the check needs no forecasts; --update writes the
# checksums after a full run of scripts/run_all.sh.
set -eo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$([ -x .venv/Scripts/python ] && echo .venv/Scripts/python || echo python)}
for R in results results_stocks results_stocks54; do
    [ -d "$R/main/tables" ] || cp -r "replication/$R" "$R"
done
mkdir -p paper/tables paper/supplement/tables paper/figures results/figure_previews
for s in 10_tables_tex 20_scoreboard 21_hypothesis_tables 30_robustness_tables 46_supplement_tables 64_paper_numbers; do
    $PY "scripts/$s.py" > /dev/null
done
sums() {  # checksums without carriage returns, so that Windows and Linux runs agree
    (cd paper && for f in tables/*.tex supplement/tables/*.tex numbers.tex; do
        echo "$(tr -d '\r' < "$f" | sha256sum | cut -d' ' -f1)  $f"
    done)
}
if [ "$1" = --update ]; then
    sums > replication/tables.sha256
    echo "checksums of $(wc -l < replication/tables.sha256) tables written"
else
    diff <(sums) <(tr -d '\r' < replication/tables.sha256) && echo "all tables reproduced"
fi
