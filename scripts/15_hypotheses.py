"""Tests of the symmetric networks against their counterparts (in-range and long-short portfolios; rows labelled 'H1'
and 'G1b') and against the best classical model of the in-range block (rows labelled 'H2'), with the decision rule of
the article.

Rule: model a is MORE ACCURATE than b in (block, h) iff mean QLIKE of a < mean QLIKE of b AND the fixed-smoothing
Diebold-Mariano test on the daily cross-sectional average loss differential rejects at 5% after the Holm correction
over all comparisons of the same kind (both universes; applied by scripts/60_holm_families.py, the p_holm written here
is within (label, h, block)). If the test does not reject: 'indistinguishable'; if it rejects with the opposite
sign: 'less accurate'. The module also provides the decision rule and the Holm correction to the other test scripts.

Usage: python scripts/15_hypotheses.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pvol.config import HORIZONS, RESULTS  # noqa: E402
from pvol.evaluate import CLASSICAL, daily_loss, dm_test, group_index, load_run, qlike  # noqa: E402

ALPHA = 0.05
SYMMETRIC = ["DeepSets", "PENet", "SetTransformer", "SetGRU", "EQCov"]
COUNTERPART = {"DeepSets": "MLP", "PENet": "MLP", "SetTransformer": "MLP", "EQCov": "MLP", "SetGRU": "GRU"}
BLOCKS = {"in-range": ["N5", "N10", "N20", "N10-conc", "N10-EW"], "long-short": ["N10-LS"]}


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def verdict(mean_diff, p_adj):
    if p_adj < ALPHA:
        return "more accurate" if mean_diff < 0 else "less accurate"
    return "indistinguishable"


def family(rows):
    """Add Holm-adjusted p-values and verdicts to a list of comparisons that form one family."""
    if not rows:
        return rows
    adj = holm([r["p"] for r in rows])
    for r, pa in zip(rows, adj):
        r["p_holm"] = pa
        r["verdict"] = verdict(r["mean_diff"], pa)
    return rows


def compare(La, Lb, cols, h):
    da, db = daily_loss(La, cols), daily_loss(Lb, cols)
    d = da - db
    stat, p = dm_test(d, h)
    return dict(loss_a=da.mean(), loss_b=db.mean(), mean_diff=d.mean(), dm=stat, p=p), d


def cols_of(gidx, block):
    return np.concatenate([gidx[g] for g in BLOCKS[block] if g in gidx])


def run(lossfn):
    out = []
    for h in HORIZONS:
        f = RESULTS / "main" / f"h{h}" / "targets.npy"
        if not f.exists():
            continue
        R = load_run("main", h)
        y, F = R["y"], R["F"]
        gidx = group_index(R["ports"])
        L = {m: lossfn(y, F[m]) for m in F}
        for b in BLOCKS:
            cols = cols_of(gidx, b)
            ok = {m for m in L if np.isfinite(L[m][:, cols]).all()}
            # symmetric vs counterpart (same information)
            rows = []
            for a in SYMMETRIC:
                c = COUNTERPART[a]
                if a in ok and c in ok:
                    res, _ = compare(L[a], L[c], cols, h)
                    rows.append(dict(hypothesis={"in-range": "H1", "long-short": "G1b"}[b], h=h, block=b, model=a,
                                     benchmark=c, **res))
            out += family(rows)
            if b != "in-range":
                continue
            # symmetric vs best classical model of the block (chosen ex post, conservative)
            bench = min((m for m in CLASSICAL if m in ok), key=lambda m: np.nanmean(L[m][:, cols]))
            rows = []
            for a in SYMMETRIC:
                if a in ok:
                    res, _ = compare(L[a], L[bench], cols, h)
                    rows.append(dict(hypothesis="H2", h=h, block=b, model=a, benchmark=bench, **res))
            out += family(rows)
    return pd.DataFrame(out)


if __name__ == "__main__":
    df = run(qlike)
    (RESULTS / "main" / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / "main" / "tables" / "hypotheses.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    cols = ["hypothesis", "h", "block", "model", "benchmark", "mean_diff", "dm", "p", "p_holm", "verdict"]
    print(df[cols].round(4).to_string(index=False))
