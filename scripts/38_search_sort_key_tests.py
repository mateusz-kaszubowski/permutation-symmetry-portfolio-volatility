"""Tests of the broader search and of the sort key.

QLIKE, main (fixed-smoothing) Diebold-Mariano test on daily cross-sectional average loss differentials, 5%, Holm within
family (over each kind of comparison by scripts/60_holm_families.py); in-range portfolios; seed ensembles (seeds 0-4).
Broader search with the settings selected at h = 5 (tags -wide): rows 'K3a' symmetric network vs counterpart, 'K3b'
    each network vs Linear, 'K3c' symmetric network vs the best classical model (ex post), 'K3d' (auxiliary) each model
    vs the same model in the main protocol.
Broader search with the settings selected at the horizon of evaluation (tags -wideh, h = 1 and 22): rows 'K14a'-'K14c'
    as 'K3a'-'K3c'.
Sort key (h = 5, main design, raw inputs, pool of 50 portfolios): rows 'K4a' MLP-idsort vs MLP and 'K4b' MLP-sorted vs
    MLP-idsort, Holm over the three conditions.
Writes results*/main/tables/hypotheses_search.csv for the current universe.

Usage: [PVOL_UNIVERSE=stocks] python scripts/38_search_sort_key_tests.py
"""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pvol.config import RESULTS  # noqa: E402
from pvol.evaluate import CLASSICAL, daily_loss, dm_test, group_index, load_run, qlike  # noqa: E402

_spec = importlib.util.spec_from_file_location("hyp", Path(__file__).with_name("15_hypotheses.py"))
hyp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hyp)
SYM, CP = hyp.SYMMETRIC, hyp.COUNTERPART
NETS = ["MLP", "GRU"] + SYM
WIDE_MODELS = NETS + ["Linear"]


def comparisons(L, ci, h, fam, block, pairs):
    rows = []
    for a, b in pairs:
        if a in L and b in L:
            d = daily_loss(L[a], ci) - daily_loss(L[b], ci)
            stat, p = dm_test(d, h)
            rows.append(dict(hypothesis=fam, h=h, block=block, model=a, benchmark=b, loss_a=np.nanmean(L[a][:, ci]),
                             loss_b=np.nanmean(L[b][:, ci]), mean_diff=np.mean(d), dm=stat, p=p))
    return hyp.family(rows)


if __name__ == "__main__":
    rows = []
    for h in (1, 5, 22):
        if not (RESULTS / "main" / f"h{h}" / "targets.npy").exists():
            continue
        R = load_run("main", h)
        ci = hyp.cols_of(group_index(R["ports"]), "in-range")
        L = {m: qlike(R["y"], f) for m, f in R["F"].items()}
        if all(m + "-wide" in L for m in WIDE_MODELS):
            rows += comparisons(L, ci, h, "K3a", "in-range", [(a + "-wide", CP[a] + "-wide") for a in SYM])
            rows += comparisons(L, ci, h, "K3b", "in-range", [(a + "-wide", "Linear-wide") for a in NETS])
            bench = min((m for m in CLASSICAL if m in L), key=lambda m: np.nanmean(L[m][:, ci]))
            rows += comparisons(L, ci, h, "K3c", "in-range", [(a + "-wide", bench) for a in SYM])
            rows += comparisons(L, ci, h, "K3d (aux: broader search vs main protocol)", "in-range",
                                [(m + "-wide", m) for m in WIDE_MODELS])
        if h != 5 and all(m + "-wideh" in L for m in WIDE_MODELS):
            bench = min((m for m in CLASSICAL if m in L), key=lambda m: np.nanmean(L[m][:, ci]))
            rows += comparisons(L, ci, h, "K14a", "in-range", [(a + "-wideh", CP[a] + "-wideh") for a in SYM])
            rows += comparisons(L, ci, h, "K14b", "in-range", [(a + "-wideh", "Linear-wideh") for a in NETS])
            rows += comparisons(L, ci, h, "K14c", "in-range", [(a + "-wideh", bench) for a in SYM])
        if h == 5:
            conds = [("", "main design", None), ("-RAW", "raw inputs", None), ("-P50", "pool 50", None)]
            pairs1, pairs2 = [], []
            for sfx, block, seeds in conds:
                Ls = L if seeds is None else {m: qlike(R["y"], f) for m, f in load_run("main", h, seeds=seeds)["F"].items()}
                pairs1 += comparisons(Ls, ci, h, "K4a", block, [(f"MLP-idsort{sfx}", f"MLP{sfx}")])
                pairs2 += comparisons(Ls, ci, h, "K4b", block, [(f"MLP-sorted{sfx}", f"MLP-idsort{sfx}")])
            for fam in (pairs1, pairs2):  # Holm over the three conditions
                for r in fam:
                    r.pop("p_holm", None)
                rows += hyp.family(fam)
    out = RESULTS / "main" / "tables"
    df = pd.DataFrame(rows)
    df.to_csv(out / "hypotheses_search.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    if len(df):
        print(df[["hypothesis", "h", "block", "model", "benchmark", "loss_a", "loss_b", "mean_diff", "dm", "p_holm",
                  "verdict"]].round(4).to_string(index=False))
