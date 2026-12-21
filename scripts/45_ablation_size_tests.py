"""Tests of the feature ablation of Linear and of the networks of matched size (scripts/42_ablation_size.py).

QLIKE, main (fixed-smoothing) Diebold-Mariano test on daily cross-sectional average loss differentials, 5%; in-range
portfolios; seed ensembles (seeds 0-4).
Rows 'K6': each Linear variant vs Linear, Holm over all of them (scripts/60_holm_families.py).
Rows 'K7': Deep Sets vs MLP-small and DeepSets-L vs MLP, Holm over 2 per h; Deep Sets vs MLP repeated for reference.
Writes results*/main/tables/hypotheses_checks.csv for the current universe.

Usage: [PVOL_UNIVERSE=stocks] python scripts/45_ablation_size_tests.py
"""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd  # noqa: E402

from pvol.config import RESULTS  # noqa: E402
from pvol.evaluate import group_index, load_run, qlike  # noqa: E402

_spec = importlib.util.spec_from_file_location("hyp", Path(__file__).with_name("15_hypotheses.py"))
hyp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hyp)
_spec = importlib.util.spec_from_file_location("search", Path(__file__).with_name("38_search_sort_key_tests.py"))
search = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(search)

ABLATION_MODELS = ["Linear-noasset", "Linear-noeuler", "Linear-nopairs", "Linear-noport", "Linear-portonly"]

if __name__ == "__main__":
    rows = []
    for h in (1, 5, 22):
        R = load_run("main", h)
        ci = hyp.cols_of(group_index(R["ports"]), "in-range")
        L = {m: qlike(R["y"], f) for m, f in R["F"].items()}
        rows += search.comparisons(L, ci, h, "K6", "in-range", [(m, "Linear") for m in ABLATION_MODELS])
        rows += search.comparisons(L, ci, h, "K7", "in-range", [("DeepSets", "MLP-small"), ("DeepSets-L", "MLP")])
        rows += search.comparisons(L, ci, h, "H1 (reference)", "in-range", [("DeepSets", "MLP")])
    out = RESULTS / "main" / "tables"
    df = pd.DataFrame(rows)
    df["diff_pp"] = 100 * (df.loss_a - df.loss_b) / df.loss_b
    df.to_csv(out / "hypotheses_checks.csv", index=False)
    pd.set_option("display.width", 250)
    print(df[["hypothesis", "h", "model", "benchmark", "loss_a", "loss_b", "diff_pp", "dm", "p_holm", "verdict"]]
          .round(4).to_string(index=False))
