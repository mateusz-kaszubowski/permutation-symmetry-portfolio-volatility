"""Robustness analyses from saved forecasts.

- hypotheses_excl_year.csv: the symmetric networks against their counterparts and against the best classical model
  (decision rule of the article) on the test origins outside 2020 and outside 2026;
- seed_sd.csv: standard deviation over the seeds of the in-range mean QLIKE of every network (seeds 0-4);
- var_t_fhs.csv: one-day value-at-risk at the 1% level with Student-t quantiles (degrees of freedom from the kurtosis of
  the last 250 standardised returns) and filtered historical simulation (empirical quantile of the last 250
  standardised returns), evaluated from the 251st test origin on: hit rate and share of portfolios rejected by the
  Kupiec test.

Usage: [PVOL_UNIVERSE=stocks] python scripts/28_robustness_analyses.py
"""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from pvol.config import HORIZONS, RESULTS, SEEDS  # noqa: E402
from pvol.data import load_panel  # noqa: E402
from pvol.evaluate import CLASSICAL, daily_loss, dm_test, group_index, load_run, qlike  # noqa: E402

_spec = importlib.util.spec_from_file_location("hyp", Path(__file__).with_name("15_hypotheses.py"))
hyp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hyp)
SYM, CP = hyp.SYMMETRIC, hyp.COUNTERPART
RANGE_BASED = ["LogHAR-X", "HEAVY"]
NETS = ["MLP", "GRU"] + SYM
OUT = RESULTS / "main" / "tables"


def ensemble(F_seed, tags, seeds=None):
    runs = [f for t in tags for s, f in F_seed.get(t, {}).items() if seeds is None or s in seeds]
    return np.mean(np.stack(runs), 0) if runs else None


if __name__ == "__main__":
    dates = pd.to_datetime(load_panel()["dates"])
    h12, sds, var = [], [], []
    for h in HORIZONS:
        R = load_run("main", h, seeds=None)
        y, Fs = R["y"], R["F_seed"]
        # the main analysis uses seeds 0-4; seeds 5-9 enter only the repetition with ten seeds
        F = R["F"]
        for m in NETS:
            if m in Fs:
                F[m] = ensemble(Fs, [m], seeds=SEEDS)
        ci = hyp.cols_of(group_index(R["ports"]), "in-range")
        models = [m for m in dict.fromkeys(CLASSICAL + ["Linear"] + NETS) if m in F]
        L = {m: qlike(y, F[m]) for m in models}
        # symmetric vs counterpart and vs the best classical model outside 2020 (the crisis year) and outside 2026 (the
        # incomplete year); best classical chosen ex post on that sample
        for yr in (2020, 2026):
            keep = ~(dates[R["origins"]].year == yr)
            for fam, pairs in (("H1", [(a, CP[a]) for a in SYM]),
                               ("H2", [(a, min([m for m in CLASSICAL if m in L],
                                               key=lambda m: np.nanmean(L[m][keep][:, ci]))) for a in SYM])):
                rows = []
                for a, b in pairs:
                    d = daily_loss(L[a], ci)[keep] - daily_loss(L[b], ci)[keep]
                    st, p = dm_test(d, h)
                    rows.append(dict(hypothesis=fam, h=h, block=f"in-range, excl. {yr}", model=a, benchmark=b,
                                     mean_diff=d.mean(), dm=st, p=p))
                h12 += hyp.family(rows)
        # spread of the mean loss over the seeds
        dl = {(m, s): daily_loss(qlike(y, f), ci) for m in NETS + ["Linear"] for s, f in Fs.get(m, {}).items()}
        for m in NETS + ["Linear"]:
            ls = [dl[(m, s)].mean() for s in SEEDS if (m, s) in dl]
            if len(ls) > 1:
                sds.append(dict(h=h, model=m, seeds=len(ls), mean_loss=np.mean(ls), sd_loss=np.std(ls, ddof=1)))
        # value-at-risk at h = 1 and the 1% level with t and filtered historical simulation quantiles
        if h == 1:
            Rr = load_panel()["R"].astype(np.float64)
            rn = np.column_stack([Rr[R["origins"] + 1][:, q["ids"]] @ np.asarray(q["weights"]) for q in R["ports"]])[:, ci]
            for m in ["EWMA", "HAR", "GARCH", "GJR", "DCC"] + [x for x in RANGE_BASED if x in F] + ["Linear"] + NETS:
                if m not in F:
                    continue
                sd = np.sqrt(F[m][:, ci])
                z = rn / sd
                W, alpha = 250, 0.01
                hit = {"t": [], "FHS": []}
                for t in range(W, len(z)):
                    past = z[t - W : t]
                    k = np.clip(stats.kurtosis(past, axis=0), 0.2, None)
                    nu = np.clip(4 + 6 / k, 4.1, 30)
                    q_t = stats.t.ppf(alpha, nu) * np.sqrt((nu - 2) / nu)
                    hit["t"].append(z[t] < q_t)
                    hit["FHS"].append(z[t] < np.quantile(past, alpha, axis=0))
                for kind in ("t", "FHS"):
                    hits = np.array(hit[kind])
                    n, x = hits.shape[0], hits.sum(0)
                    pi = np.clip(x / n, 1e-9, 1 - 1e-9)
                    lr = -2 * (x * np.log(alpha) + (n - x) * np.log(1 - alpha) - x * np.log(pi) - (n - x) * np.log(1 - pi))
                    var.append(dict(model=m, alpha=alpha, kind=kind, hit_rate=hits.mean(),
                                    kupiec_reject_share=np.mean(stats.chi2.sf(lr, 1) < 0.05)))
        print(f"h={h} done", flush=True)
    for name, rows in (("hypotheses_excl_year", h12), ("seed_sd", sds), ("var_t_fhs", var)):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    print("done")
