"""Equal estimation cutoff: the networks of the main design against the best classical model when the classical
parameters are estimated on the data up to the end of Y-2, the cutoff of the networks' training data, instead of Y-1.

The classical forecasts come from results*/main/cutoff2/ (scripts 04_baselines.py, 04c_shrinkage.py and
26_range_benchmarks.py with --cutoff-lag 2); the targets, portfolios and network forecasts are those of the main
design. Comparisons on the in-range portfolios with the main Diebold-Mariano test: 'D3' for the symmetric networks
(the same family as the main comparison with the best classical model) and 'D3b' for the MLP, the GRU and Linear.
The Holm correction over the families of both universes is applied by scripts/60_holm_families.py.

Writes results*/main/tables/hypotheses_cutoff.csv and cutoff_levels.csv (QLIKE relative to EWMA of the best classical
model under both cutoffs).

Usage: [PVOL_UNIVERSE=stocks] python scripts/66_equal_cutoff.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("hyp", Path(__file__).with_name("15_hypotheses.py"))
hyp = importlib.util.module_from_spec(_spec)
_argv, sys.argv = sys.argv, sys.argv[:1]
_spec.loader.exec_module(hyp)
sys.argv = _argv

from pvol.config import HORIZONS, RESULTS  # noqa: E402
from pvol.evaluate import CLASSICAL, group_index, load_run, qlike  # noqa: E402
from pvol.experiment import classical_preds_dir  # noqa: E402

SYMMETRIC = hyp.SYMMETRIC
OTHER = ["MLP", "GRU", "Linear"]
LAG = 2


def in_range(ports):
    return hyp.cols_of(group_index(ports), "in-range")


def best_levels(y, ports, classical, h):
    """The classical model with the lowest average in-range QLIKE and that loss relative to EWMA."""
    cols = in_range(ports)
    loss = {m: np.nanmean(qlike(y, f)[:, cols]) for m, f in classical.items()}
    best = min((m for m in loss if m != "EWMA"), key=loss.get)
    return dict(h=h, model=best, qlike_rel_ewma=loss[best] / loss["EWMA"])


def compare_h(y, ports, nets, classical, h):
    """Every network against the best classical model of one horizon; one Holm family per label within the horizon."""
    cols = in_range(ports)
    bench = best_levels(y, ports, classical, h)["model"]
    Lb = qlike(y, classical[bench])
    rows = []
    for label, models in (("D3", SYMMETRIC), ("D3b", OTHER)):
        fam = []
        for m in models:
            if m in nets:
                res, _ = hyp.compare(qlike(y, nets[m]), Lb, cols, h)
                fam.append(dict(hypothesis=label, h=h, block="in-range", model=m, benchmark=bench, **res))
        rows += hyp.family(fam)
    return rows


if __name__ == "__main__":
    rows, levels = [], []
    for h in HORIZONS:
        if not (RESULTS / "main" / f"h{h}" / "targets.npy").exists():
            continue
        run = load_run("main", h)
        y, ports, F = run["y"], run["ports"], run["F"]
        d = classical_preds_dir(h, LAG)
        classical = {m: np.exp(np.load(d / f"{m}.npy").astype(np.float64)) for m in CLASSICAL}
        rows += compare_h(y, ports, {m: F[m] for m in SYMMETRIC + OTHER if m in F}, classical, h)
        levels += [dict(cutoff="Y-1", **best_levels(y, ports, {m: F[m] for m in CLASSICAL}, h)),
                   dict(cutoff="Y-2", **best_levels(y, ports, classical, h))]
    out = RESULTS / "main" / "tables"
    pd.DataFrame(rows).to_csv(out / "hypotheses_cutoff.csv", index=False)
    pd.DataFrame(levels).to_csv(out / "cutoff_levels.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(pd.DataFrame(levels).round(4).to_string(index=False))
