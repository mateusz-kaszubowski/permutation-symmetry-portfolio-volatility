"""Robustness analyses from saved forecasts (descriptive, no decision rules).

- losses_variants.csv: in-range loss relative to EWMA under Patton's b = -1 loss and under QLIKE excluding 2020 (MSE:
  scripts/06_evaluate.py);
- hypotheses_excl_year.csv: H1 and H2 (decision rule of the paper) on the test origins outside 2020 and outside 2026;
- seed_signs.csv: share of (seed of the symmetric network, seed of the counterpart) pairs in which the symmetric network
  has the lower in-range mean QLIKE, and share of the pairs in which the main Diebold-Mariano test decides for it at 5%
  (stock universe at h = 1: seeds 0-9, seeds 5-9 from K1);
- seed_sd.csv: standard deviation over the seeds of the in-range mean QLIKE of every network (seeds 0-4);
- var_t_fhs.csv: one-day value-at-risk at the 1% level and expected shortfall at the 2.5% level with Student-t quantiles
  (degrees of freedom from the kurtosis of the last 250 standardised returns) and filtered historical simulation
  (empirical quantile and tail mean of the last 250 standardised returns), evaluated from the 251st test origin on:
  hit rate, share of portfolios rejected by the Kupiec test, Basel traffic-light zones of the 1% VaR (exceptions in
  consecutive 250-day windows: green 0-4, yellow 5-9, red 10 or more; share of portfolio-windows), and the Z2 statistic
  of Acerbi and Szekely (2014) for the expected shortfall (mean over portfolios, share below -0.70, about its 5%
  critical value).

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
from pvol.evaluate import CLASSICAL, daily_loss, dm_test, group_index, load_run, patton_bm1, qlike  # noqa: E402

_spec = importlib.util.spec_from_file_location("hyp", Path(__file__).with_name("15_hypotheses.py"))
hyp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hyp)
SYM, CP = hyp.SYMMETRIC, hyp.COUNTERPART
RANGE_FACTOR = ["HAR-WLS", "LogHAR-X", "HEAVY", "PCA-F"]
NETS = ["MLP", "GRU"] + SYM
OUT = RESULTS / "main" / "tables"


def ensemble(F_seed, tags, seeds=None):
    runs = [f for t in tags for s, f in F_seed.get(t, {}).items() if seeds is None or s in seeds]
    return np.mean(np.stack(runs), 0) if runs else None


if __name__ == "__main__":
    dates = pd.to_datetime(load_panel()["dates"])
    lv, h12, signs, sds, var = [], [], [], [], []
    for h in HORIZONS:
        R = load_run("main", h, seeds=None)
        y, Fs = R["y"], R["F_seed"]
        # the main analysis uses seeds 0-4; seeds 5-9 (K1) only enter seed_signs
        F = R["F"]
        for m in NETS:
            if m in Fs:
                F[m] = ensemble(Fs, [m], seeds=SEEDS)
        ci = hyp.cols_of(group_index(R["ports"]), "in-range")
        ex = ~(dates[R["origins"]].year == 2020)
        models = [m for m in dict.fromkeys(CLASSICAL + RANGE_FACTOR + ["Linear", "GBM"] + NETS) if m in F]
        for name, fn, rows in (("Patton b=-1", patton_bm1, slice(None)), ("QLIKE excl. 2020", qlike, ex)):
            e = np.nanmean(fn(y[rows], F["EWMA"][rows])[:, ci])
            for m in models:
                lv.append(dict(loss=name, h=h, model=m, rel_ewma=np.nanmean(fn(y[rows], F[m][rows])[:, ci]) / e))
        L = {m: qlike(y, F[m]) for m in models}
        # H1 / H2 outside 2020 (the crisis year) and outside 2026 (the incomplete year); best classical chosen ex post
        # on that sample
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
        # seed pairs: sign agreement and tests between single seeds; spread of the mean loss over the seeds
        dl = {(m, s): daily_loss(qlike(y, f), ci) for m in NETS + ["Linear"] for s, f in Fs.get(m, {}).items()}
        for a in SYM:
            b = CP[a]
            sa = [s for (m, s) in dl if m == a]
            sb = [s for (m, s) in dl if m == b]
            pairs = [(i, j) for i in sa for j in sb]
            if pairs:
                tests = [dm_test(dl[(a, i)] - dl[(b, j)], h) for i, j in pairs]
                signs.append(dict(h=h, model=a, counterpart=b, seeds_a=len(sa), seeds_b=len(sb),
                                  share_lower=np.mean([dl[(a, i)].mean() < dl[(b, j)].mean() for i, j in pairs]),
                                  share_decided=np.mean([st < 0 and p < 0.05 for st, p in tests])))
        for m in NETS + ["Linear"]:
            ls = [dl[(m, s)].mean() for s in SEEDS if (m, s) in dl]
            if len(ls) > 1:
                sds.append(dict(h=h, model=m, seeds=len(ls), mean_loss=np.mean(ls), sd_loss=np.std(ls, ddof=1)))
        # value-at-risk at h = 1 and the 1% level with t and filtered historical simulation quantiles
        if h == 1:
            Rr = load_panel()["R"].astype(np.float64)
            rn = np.column_stack([Rr[R["origins"] + 1][:, q["ids"]] @ np.asarray(q["weights"]) for q in R["ports"]])[:, ci]
            for m in ["EWMA", "HAR", "GARCH", "GJR", "DCC"] + [x for x in RANGE_FACTOR if x in F] + ["Linear"] + NETS:
                if m not in F:
                    continue
                sd = np.sqrt(F[m][:, ci])
                z = rn / sd
                W, alpha, a_es = 250, 0.01, 0.025
                hit = {"t": [], "FHS": []}
                es_hit = {"t": [], "FHS": []}
                es_val = {"t": [], "FHS": []}
                for t in range(W, len(z)):
                    past = z[t - W : t]
                    k = np.clip(stats.kurtosis(past, axis=0), 0.2, None)
                    nu = np.clip(4 + 6 / k, 4.1, 30)
                    sc = np.sqrt((nu - 2) / nu)
                    q_t, q_te = stats.t.ppf(alpha, nu) * sc, stats.t.ppf(a_es, nu)
                    es_t = (nu + q_te ** 2) / (nu - 1) * stats.t.pdf(q_te, nu) / a_es * sc  # -E[z | z < q], positive
                    q_f, q_fe = np.quantile(past, alpha, axis=0), np.quantile(past, a_es, axis=0)
                    es_f = -np.array([past[past[:, j] <= q_fe[j], j].mean() for j in range(past.shape[1])])
                    hit["t"].append(z[t] < q_t)
                    hit["FHS"].append(z[t] < q_f)
                    es_hit["t"].append(z[t] < q_te * sc)
                    es_hit["FHS"].append(z[t] < q_fe)
                    es_val["t"].append(es_t)
                    es_val["FHS"].append(es_f)
                zt = z[W:]
                for kind in ("t", "FHS"):
                    hits = np.array(hit[kind])
                    n, x = hits.shape[0], hits.sum(0)
                    pi = np.clip(x / n, 1e-9, 1 - 1e-9)
                    lr = -2 * (x * np.log(alpha) + (n - x) * np.log(1 - alpha) - x * np.log(pi) - (n - x) * np.log(1 - pi))
                    nw = n // 250
                    exc = hits[: nw * 250].reshape(nw, 250, -1).sum(1)  # exceptions per 250-day window and portfolio
                    ih, ev = np.array(es_hit[kind]), np.array(es_val[kind])
                    z2 = (zt * ih / ev).sum(0) / (n * a_es) + 1
                    var.append(dict(model=m, alpha=alpha, kind=kind, hit_rate=hits.mean(),
                                    kupiec_reject_share=np.mean(stats.chi2.sf(lr, 1) < 0.05),
                                    green=np.mean(exc <= 4), yellow=np.mean((exc >= 5) & (exc <= 9)), red=np.mean(exc >= 10),
                                    es_alpha=a_es, z2_mean=z2.mean(), z2_reject_share=np.mean(z2 < -0.70)))
        print(f"h={h} done", flush=True)
    for name, rows in (("losses_variants", lv), ("hypotheses_excl_year", h12), ("seed_signs", signs), ("seed_sd", sds),
                       ("var_t_fhs", var)):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    print("done")
