"""Tests of the symmetric networks against their counterparts under the training conditions of
scripts/18_training_conditions.py, with the decision rule of scripts/15_hypotheses.py (in-range portfolios, h = 5).

Raw inputs (rows 'A1'): symmetric-RAW vs counterpart-RAW; 'A1d' (descriptive): the same differential minus that of the
    main design.
Fixed pools (rows 'A2'): symmetric-PP vs counterpart-PP for P = 50 and 500; 'A2d' (descriptive): the differential with
    the pool of 50 minus that with the pool of 500.
The Holm correction over each kind of comparison is applied by scripts/60_holm_families.py. Also writes the in-range
QLIKE relative to EWMA of every network under each condition (conditions_levels.csv).
Usage: python scripts/19_training_conditions_tests.py            (PVOL_UNIVERSE=stocks for the stock universe)
"""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pvol.config import RESULTS  # noqa: E402
from pvol.evaluate import daily_loss, dm_test, group_index, load_run, qlike  # noqa: E402

_spec = importlib.util.spec_from_file_location("hyp", Path(__file__).with_name("15_hypotheses.py"))
hyp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hyp)

H = 5
PAIRS_RAW = [("DeepSets", "MLP"), ("PENet", "MLP"), ("SetTransformer", "MLP"), ("SetGRU", "GRU")]
PAIRS_POOL = PAIRS_RAW + [("EQCov", "MLP")]


def diff(L, a, b, cols):
    return daily_loss(L[a], cols) - daily_loss(L[b], cols)


def test(d):
    stat, p = dm_test(d, H)
    return dict(mean_diff=np.mean(d), dm=stat, p=p)


if __name__ == "__main__":
    R = load_run("main", H)
    y, F = R["y"], R["F"]
    gidx = group_index(R["ports"])
    L = {m: qlike(y, f) for m, f in F.items()}
    ci = hyp.cols_of(gidx, "in-range")
    e = np.nanmean(L["EWMA"][:, ci])
    rows, levels = [], []
    for m in sorted(L):
        if any(m.endswith(s) for s in ("-RAW", "-P50", "-P500")) or m in {a for p in PAIRS_POOL for a in p}:
            levels.append(dict(model=m, qlike_rel_ewma_in_range=np.nanmean(L[m][:, ci]) / e))

    def have(*ms):
        return all(m in L for m in ms)

    # raw inputs
    fam, famd = [], []
    for a, b in PAIRS_RAW:
        if have(a + "-RAW", b + "-RAW"):
            d_raw = diff(L, a + "-RAW", b + "-RAW", ci)
            fam.append(dict(hypothesis="A1", block="in-range", model=a + "-RAW", benchmark=b + "-RAW", **test(d_raw)))
            if have(a, b):
                famd.append(dict(hypothesis="A1d", block="in-range, RAW minus main", model=a, benchmark=b,
                                 **test(d_raw - diff(L, a, b, ci))))
    rows += hyp.family(fam) + hyp.family(famd)
    # fixed pools
    for P in (50, 500):
        fam = []
        for a, b in PAIRS_POOL:
            if have(f"{a}-P{P}", f"{b}-P{P}"):
                fam.append(dict(hypothesis="A2", block=f"in-range, pool {P}", model=f"{a}-P{P}", benchmark=f"{b}-P{P}",
                                **test(diff(L, f"{a}-P{P}", f"{b}-P{P}", ci))))
        rows += hyp.family(fam)
    fam = []
    for a, b in PAIRS_POOL:
        if have(f"{a}-P50", f"{b}-P50", f"{a}-P500", f"{b}-P500"):
            D = diff(L, f"{a}-P50", f"{b}-P50", ci) - diff(L, f"{a}-P500", f"{b}-P500", ci)
            fam.append(dict(hypothesis="A2d", block="in-range, pool 50 minus pool 500", model=a, benchmark=b, **test(D)))
    rows += hyp.family(fam)
    out = RESULTS / "main" / "tables"
    pd.DataFrame(rows).to_csv(out / "hypotheses_conditions.csv", index=False)
    pd.DataFrame(levels).to_csv(out / "conditions_levels.csv", index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(levels).round(3).to_string(index=False))
    if rows:
        print(pd.DataFrame(rows)[["hypothesis", "block", "model", "benchmark", "mean_diff", "dm", "p", "p_holm", "verdict"]]
              .round(4).to_string(index=False))
