"""Volatility targeting with a limit on leverage and transaction costs (uses saved forecasts only).

Every in-range portfolio is held with exposure e_t = min(sigma* / sigma_hat_t, 2), sigma* = 10% per year, reset every
h days (pvol.evaluate.vol_targeting, as in scripts/17_economic_tests.py). Trading the exposure costs c = 10 basis points per unit of |e_t - e_{t-1}|
(the constituents are traded in proportion to the weights, so the turnover of the portfolio equals that of the
exposure).
Metrics (averaged over the portfolios): rmse of the monthly log deviation of realized volatility from the target, share
of capped resets, annual turnover, annual cost, Sharpe ratio before and after costs, and the break-even cost: the cost
per unit traded at which the net Sharpe ratio of the model equals that of EWMA (empty if the model is below EWMA already
before costs, infinite if it stays above).
Tests (rows 'K16-H1', 'K16-H2'): the symmetric networks against their counterparts and against the best classical
model on the monthly squared log deviation with the cap (as scripts/17_economic_tests.py); turnover, costs and Sharpe
ratios are descriptive (the mean return depends mainly on the level of the exposure).
Writes results*/main/tables/voltarget_costs.csv and voltarget_costs_tests.csv.

Usage: [PVOL_UNIVERSE=stocks] python scripts/58_voltarget_costs.py
"""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pvol.config import HORIZONS, RESULTS  # noqa: E402
from pvol.data import load_panel  # noqa: E402
from pvol.evaluate import (CLASSICAL, NEURAL, dm_test, group_index, load_run, targeting_loss,  # noqa: E402
                           vol_targeting)

_spec = importlib.util.spec_from_file_location("hyp", Path(__file__).with_name("15_hypotheses.py"))
hyp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hyp)

COST = 0.001  # 10 basis points per unit of exposure traded


def sharpe(x):
    return x.mean(0) / x.std(0) * np.sqrt(252)


def break_even(g, u, g0, u0):
    """Cost per unit traded at which the mean net Sharpe ratio of (g, u) equals that of the benchmark (g0, u0)."""
    gap = lambda c: sharpe(g - c * u).mean() - sharpe(g0 - c * u0).mean()  # noqa: E731
    if gap(0.0) <= 0:
        return np.nan
    lo, hi = 0.0, 0.05
    if gap(hi) > 0:
        return np.inf
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gap(mid) > 0 else (lo, mid)
    return (lo + hi) / 2


if __name__ == "__main__":
    R = load_panel()["R"].astype(np.float64)
    rows, tests = [], []
    for h in HORIZONS:
        run = load_run("main", h)
        cols = hyp.cols_of(group_index(run["ports"]), "in-range")
        r = np.column_stack([R[:, q["ids"]] @ np.asarray(q["weights"]) for q in (run["ports"][j] for j in cols)])
        sq = {}
        models = [x for x in CLASSICAL + NEURAL + ["Linear"] if x in run["F"] and np.isfinite(run["F"][x][:, cols]).all()]
        sim = {m: vol_targeting(r, run["F"][m][:, cols] * 252, run["origins"], h) for m in models}
        for m, (g, u, capped) in sim.items():
            years = len(g) / 252
            sq[m] = targeting_loss(g)  # monthly, averaged over the portfolios
            be = 1e4 * break_even(g, u, *sim["EWMA"][:2]) if m != "EWMA" else np.nan
            rows.append(dict(h=h, model=m, band=0.0, cost_bp=1e4 * COST,
                             rmse_log_monthly=np.sqrt(sq[m].mean()),
                             capped_share=capped.mean(), turnover_per_year=(u.sum(0) / years).mean(),
                             cost_per_year=(COST * u.sum(0) / years).mean(), sharpe_gross=sharpe(g).mean(),
                             sharpe_net=sharpe(g - COST * u).mean(), break_even_bp=be))
        bench = min((m for m in CLASSICAL if m in sq), key=lambda m: sq[m].mean())
        for fam, pairs in (("H2", [(a, bench) for a in hyp.SYMMETRIC]),
                           ("H1", [(a, hyp.COUNTERPART[a]) for a in hyp.SYMMETRIC])):
            fr = []
            for a, b in pairs:
                d = sq[a] - sq[b]
                stat, p = dm_test(d, 1)
                fr.append(dict(hypothesis=f"K16-{fam}", h=h, model=a, benchmark=b, loss_a=np.sqrt(sq[a].mean()),
                               loss_b=np.sqrt(sq[b].mean()), mean_diff=d.mean(), dm=stat, p=p))
            tests += hyp.family(fr)
    out = RESULTS / "main" / "tables"
    C = pd.DataFrame(rows)
    C.to_csv(out / "voltarget_costs.csv", index=False)
    T = pd.DataFrame(tests)
    T.to_csv(out / "voltarget_costs_tests.csv", index=False)
    pd.set_option("display.width", 220)
    print(C.round(4).to_string(index=False))
    print(T[["hypothesis", "h", "model", "benchmark", "loss_a", "loss_b", "p_holm", "verdict"]]
          .round(5).to_string(index=False))
