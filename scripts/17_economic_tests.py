"""Economic comparisons: minimum-variance allocation and volatility targeting.

Minimum variance (symmetric network vs counterpart): for every rebalancing origin, average realised variance over the
    100 subsets of scripts/13_minvar.py; Diebold-Mariano test (h = 5) of the difference between two models. Lower
    realised variance = better risk model.
Volatility targeting (symmetric network vs counterpart and vs the best classical model): every in-range portfolio is
    held with exposure min(sigma* / sigma_hat, 2), sigma* = 10% per year, reset at every h-th origin with the h-day
    forecast and held for h days (pvol.evaluate.vol_targeting, the rule of scripts/58_voltarget_costs.py); monthly
    squared log deviation of realised volatility from the target, averaged over the in-range portfolios;
    Diebold-Mariano test (lag 1) on monthly differences. Lower = better.
Holm correction within each family as in scripts/15_hypotheses.py.
"""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pvol.config import RESULTS  # noqa: E402
from pvol.data import load_panel  # noqa: E402
from pvol.evaluate import dm_test, group_index, load_run, targeting_loss, vol_targeting  # noqa: E402

_spec = importlib.util.spec_from_file_location("hyp", Path(__file__).with_name("15_hypotheses.py"))
hyp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hyp)


def minvar_tests(df):
    """Symmetric network vs counterpart on the realised variance of the minimum-variance portfolios."""
    by = df.groupby(["model", "origin"]).realised_var.mean().unstack(0)  # origins x models
    fr = []
    for a in hyp.SYMMETRIC:
        b = hyp.COUNTERPART[a]
        d = (by[a] - by[b]).to_numpy()
        stat, p = dm_test(d, 5)
        fr.append(dict(hypothesis="H1-minvar", model=a, benchmark=b, loss_a=np.sqrt(by[a].mean() * 252),
                       loss_b=np.sqrt(by[b].mean() * 252), mean_diff=d.mean(), dm=stat, p=p))
    return hyp.family(fr)


def voltarget_family(r, F, origins, h):
    """r: (T_all, P) daily returns of the in-range portfolios; F: {model: (T, P) annualized variance forecasts at
    `origins`}. Tests of the symmetric networks against the best classical model and against their counterparts."""
    sq = {m: targeting_loss(vol_targeting(r, f, origins, h)[0]) for m, f in F.items() if np.isfinite(f).all()}
    classical = [m for m in hyp.CLASSICAL if m in sq]
    bench = min(classical, key=lambda m: sq[m].mean())
    rows = []
    for fam, pairs in (("H2-voltarget", [(a, bench) for a in hyp.SYMMETRIC]),
                       ("H1-voltarget", [(a, hyp.COUNTERPART[a]) for a in hyp.SYMMETRIC])):
        fr = []
        for a, b in pairs:
            d = sq[a] - sq[b]
            stat, pv = dm_test(d, 1)
            fr.append(dict(hypothesis=fam, h=h, model=a, benchmark=b, loss_a=np.sqrt(sq[a].mean()),
                           loss_b=np.sqrt(sq[b].mean()), mean_diff=d.mean(), dm=stat, p=pv))
        rows += hyp.family(fr)
    return rows


def voltarget_tests(h):
    R = load_panel()["R"].astype(np.float64)
    run = load_run("main", h)
    cols = hyp.cols_of(group_index(run["ports"]), "in-range")
    r = np.column_stack([R[:, q["ids"]] @ np.asarray(q["weights"]) for q in (run["ports"][j] for j in cols)])
    return voltarget_family(r, {m: f[:, cols] * 252 for m, f in run["F"].items()}, run["origins"], h)


if __name__ == "__main__":
    rows = minvar_tests(pd.read_csv(RESULTS / "main" / "tables" / "minvar_h5.csv"))
    for h in (1, 5, 22):
        rows += voltarget_tests(h)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "main" / "tables" / "economic_tests.csv", index=False)
    pd.set_option("display.width", 220)
    print(df[["hypothesis", "h", "model", "benchmark", "loss_a", "loss_b", "dm", "p", "p_holm", "verdict"]].round(4).to_string(index=False))
