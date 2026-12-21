"""Checks of the sample of assets, from stored forecasts: the symmetric networks against their counterparts and against
Linear at h = 1 and 5 on a subset of the in-range portfolios.

Stock universe: the portfolios that hold none of the stocks with the highest total return over the whole sample (top
     decile, 12 of 122), which are the most likely beneficiaries of the selection of today's large capitalizations.
ETF universe: the portfolios that hold neither USO nor UNG, the two commodity funds whose structure changed in 2020.
Main Diebold-Mariano test; the Holm correction over each check is applied by scripts/60_holm_families.py.
Writes results*/main/tables/hypotheses_sample.csv for the current universe.

Usage: PVOL_UNIVERSE=etf|stocks python scripts/61_sample_checks.py
"""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pvol.config import RESULTS, UNIVERSE_NAME  # noqa: E402
from pvol.data import load_panel  # noqa: E402
from pvol.evaluate import daily_loss, dm_test, group_index, load_run, qlike  # noqa: E402

_spec = importlib.util.spec_from_file_location("hyp", Path(__file__).with_name("15_hypotheses.py"))
hyp = importlib.util.module_from_spec(_spec)
sys.argv = sys.argv[:1]
_spec.loader.exec_module(hyp)

if __name__ == "__main__":
    panel = load_panel()
    tickers = [str(t) for t in panel["tickers"]]
    if UNIVERSE_NAME == "stocks":
        label = "K17"
        total = np.nansum(np.log1p(panel["R"].astype(np.float64)), 0)  # log total return over the sample
        excluded = set(np.argsort(total)[::-1][: int(round(0.1 * len(tickers)))])
        block = "in-range, without the top decile of total return"
    elif UNIVERSE_NAME == "etf":
        label = "K18"
        excluded = {tickers.index(t) for t in ("USO", "UNG")}
        block = "in-range, without USO and UNG"
    else:
        raise SystemExit("K17 runs on the stock universe, K18 on the ETF universe")
    rows = []
    for h in (1, 5):
        R = load_run("main", h)
        ci = hyp.cols_of(group_index(R["ports"]), "in-range")
        keep = np.array([j for j in ci if not set(R["ports"][j]["ids"]) & excluded])
        L = {m: qlike(R["y"], f) for m, f in R["F"].items()}
        for fam, pairs in (("H1", [(a, hyp.COUNTERPART[a]) for a in hyp.SYMMETRIC]),
                           ("C1", [(a, "Linear") for a in hyp.SYMMETRIC])):
            for a, b in pairs:
                d = daily_loss(L[a], keep) - daily_loss(L[b], keep)
                stat, p = dm_test(d, h)
                rows.append(dict(hypothesis=f"{label}-{fam}", h=h, block=block, model=a, benchmark=b,
                                 loss_a=daily_loss(L[a], keep).mean(), loss_b=daily_loss(L[b], keep).mean(),
                                 mean_diff=d.mean(), dm=stat, p=p, p_holm=np.nan, verdict="", n_portfolios=len(keep),
                                 n_in_range=len(ci), excluded=" ".join(tickers[i] for i in sorted(excluded))))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "main" / "tables" / "hypotheses_sample.csv", index=False)
    print(out[["hypothesis", "h", "model", "benchmark", "mean_diff", "p", "n_portfolios"]].round(4).to_string(index=False))
    print("excluded:", out.excluded.iloc[0])
