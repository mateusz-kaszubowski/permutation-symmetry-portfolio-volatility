"""Tests of every model in the main design against the same model with raw inputs (h = 5, in-range portfolios).

The raw-input models are those of scripts/18_training_conditions.py, scripts/23_routes_to_invariance.py and
scripts/50_linear_raw.py (tags ending in -RAW); each is paired with the model of the same name in the main design. The
test is the main Diebold-Mariano test of scripts/15_hypotheses.py on the daily cross-sectional average QLIKE
differential (main minus raw) over the in-range portfolios and the same test origins; 'more accurate' means that the
main design is more accurate. All comparisons of a universe form one family here; scripts/60_holm_families.py then
applies the Holm correction over the comparisons of both universes together.
Writes results*/main/tables/hypotheses_information.csv for the current universe.

Usage: [PVOL_UNIVERSE=stocks] python scripts/65_information_tests.py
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

H = 5
RAW = "-RAW"


def information_pairs(models):
    """(main, raw) for every model whose raw-input version exists, in alphabetical order of the main model."""
    models = set(models)
    return [(m, m + RAW) for m in sorted(models) if not m.endswith(RAW) and m + RAW in models]


def information_tests(L, cols, h):
    """One comparison per pair of information_pairs: main design against raw inputs, as one Holm family."""
    rows = []
    for a, b in information_pairs(L):
        res, _ = hyp.compare(L[a], L[b], cols, h)
        rows.append(dict(hypothesis="information", h=h, block="in-range", model=a, benchmark=b, **res))
    return hyp.family(rows)


if __name__ == "__main__":
    R = load_run("main", H)
    L = {m: qlike(R["y"], f) for m, f in R["F"].items()}
    cols = hyp.cols_of(group_index(R["ports"]), "in-range")
    out = pd.DataFrame(information_tests(L, cols, H))
    out.to_csv(RESULTS / "main" / "tables" / "hypotheses_information.csv", index=False)
    print(out[["model", "benchmark", "loss_a", "loss_b", "mean_diff", "dm", "p", "p_holm", "verdict"]]
          .round(4).to_string(index=False))
