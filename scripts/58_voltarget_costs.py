"""Volatility targeting with a limit on leverage and transaction costs (K16; uses saved forecasts only).

Every in-range portfolio is held with exposure e_t = min(sigma* / sigma_hat_t, L_MAX), sigma* = 10% per year, reset every
h days as in scripts/12_vol_targeting.py. Trading the exposure costs c per unit of |e_t - e_{t-1}| (the constituents
are traded in proportion to the weights, so the turnover of the portfolio equals that of the exposure), c = 2, 5, 10
and 25 basis points. With a no-trade band b (0, 10% or 20%) the exposure is changed only when the new target differs
from the current exposure by more than b of it.
Metrics (averaged over the portfolios): rmse of the monthly log deviation of realized volatility from the target, share
of capped resets, annual turnover, annual cost, Sharpe ratio before and after costs, and the break-even cost: the cost
per unit traded at which the net Sharpe ratio of the model equals that of EWMA with the same band (empty if the model
is below EWMA already before costs, infinite if it stays above).
Tests: H1 and H2 families on the monthly squared log deviation with the cap (as scripts/17_economic_tests.py); turnover,
costs and Sharpe ratios are descriptive (the mean return depends mainly on the level of the exposure).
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
from pvol.evaluate import CLASSICAL, NEURAL, dm_test, group_index, load_run  # noqa: E402

_spec = importlib.util.spec_from_file_location("hyp", Path(__file__).with_name("15_hypotheses.py"))
hyp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hyp)

TARGET = 0.10
L_MAX = 2.0
COST = 0.001  # 10 basis points per unit of exposure traded: the tests and the main rows
COSTS = (0.0002, 0.0005, 0.001, 0.0025)
BANDS = (0.0, 0.10, 0.20)
MONTH = 21


def managed(r, f, origins, h, band=0.0):
    """r: (T_all, P) daily returns; f: (T, P) annualized variance forecasts at `origins`. Returns the daily managed
    returns before costs, the units of exposure traded per day (on the first day after a reset) and the share of capped
    resets. With band > 0 the exposure keeps its value while the target stays within band of it."""
    reb = np.arange(0, len(origins), h)
    target = np.minimum(TARGET / np.sqrt(f[reb]), L_MAX)  # (resets, P)
    e = target.copy()
    for k in range(1, len(e)):
        hold = np.abs(target[k] - e[k - 1]) <= band * e[k - 1]
        e[k] = np.where(hold, e[k - 1], target[k])
    trade = np.abs(np.diff(e, axis=0, prepend=e[:1]))  # no cost for the first position
    ret, units = [], []
    for k, t in enumerate(origins[reb]):
        block = r[t + 1 : t + 1 + h] * e[k]
        u = np.zeros_like(block)
        u[0] = trade[k]
        ret.append(block)
        units.append(u)
    return np.concatenate(ret), np.concatenate(units), (target >= L_MAX).mean(0)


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


def monthly(x, fn):
    n = (len(x) // MONTH) * MONTH
    return fn(x[:n].reshape(-1, MONTH, x.shape[1]))


if __name__ == "__main__":
    R = load_panel()["R"].astype(np.float64)
    rows, tests = [], []
    for h in HORIZONS:
        run = load_run("main", h)
        cols = hyp.cols_of(group_index(run["ports"]), "in-range")
        r = np.column_stack([R[:, q["ids"]] @ np.asarray(q["weights"]) for q in (run["ports"][j] for j in cols)])
        sq = {}
        models = [x for x in CLASSICAL + NEURAL + ["Linear"] if x in run["F"] and np.isfinite(run["F"][x][:, cols]).all()]
        for band in BANDS:
            sim = {m: managed(r, run["F"][m][:, cols] * 252, run["origins"], h, band) for m in models}
            for m, (g, u, capped) in sim.items():
                years = len(g) / 252
                if band == 0:
                    mv = monthly(g, lambda x: np.sqrt((x**2).mean(1) * 252))
                    sq[m] = (np.log(mv / TARGET) ** 2).mean(1)  # monthly, averaged over the portfolios
                be = 1e4 * break_even(g, u, *sim["EWMA"][:2]) if m != "EWMA" else np.nan
                for cost in COSTS:
                    rows.append(dict(h=h, model=m, band=band, cost_bp=1e4 * cost,
                                     rmse_log_monthly=np.sqrt(monthly(g, lambda x: np.log(np.sqrt((x**2).mean(1) * 252)
                                                                                         / TARGET) ** 2).mean()),
                                     capped_share=capped.mean(), turnover_per_year=(u.sum(0) / years).mean(),
                                     cost_per_year=(cost * u.sum(0) / years).mean(), sharpe_gross=sharpe(g).mean(),
                                     sharpe_net=sharpe(g - cost * u).mean(),
                                     break_even_bp=be))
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
    print(C[(C.band == 0) & (C.cost_bp == 1e4 * COST)].round(4).to_string(index=False))
    print(T[["hypothesis", "h", "model", "benchmark", "loss_a", "loss_b", "p_holm", "verdict"]]
          .round(5).to_string(index=False))
