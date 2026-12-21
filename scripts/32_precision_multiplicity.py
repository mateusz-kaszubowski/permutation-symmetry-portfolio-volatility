"""Precision of the comparisons and multiplicity across all families (from the hypothesis tables, no new forecasts).

1. Precision: for every comparison of the scoreboard families, the 95% confidence interval of the mean daily QLIKE
   differential (standard error of the fixed-smoothing Diebold-Mariano test, SE = mean / DM statistic, Student t with
   floor(0.4 T^(2/3)) degrees of freedom) and the smallest difference the test detects with 80% power at the 5% level without the Holm correction,
   (t_0.975 + z_0.8) SE; both in percentage points of the in-range EWMA loss, as the effects of the scoreboard.
2. Multiplicity: the Holm correction over all comparisons of all hypotheses of both universes at once (instead of within
   each hypothesis), including the robustness checks with tests of the networks against other models (K3-K7, K10,
   K14, K15, K17, K18; not the auxiliary, reference or descriptive rows, and not the checks of the test (K12), the
   protocol (K2), the test years (K8) or the optimizer (K9, K11)), and the Benjamini-Hochberg false discovery rate over
   the same set; which significant verdicts survive.

Output: results/main/tables/precision.csv, results/main/tables/global_multiplicity.csv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pvol.evaluate import ewc_df  # noqa: E402

_spec = importlib.util.spec_from_file_location("sb", Path(__file__).with_name("20_scoreboard.py"))
sb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sb)
_spec = importlib.util.spec_from_file_location("hyp", Path(__file__).with_name("15_hypotheses.py"))
hyp = importlib.util.module_from_spec(_spec)
sys.argv = sys.argv[:1]
_spec.loader.exec_module(hyp)

ECONOMIC = sb.E
CHECKS = (("hypotheses_search.csv", ("K3a", "K3b", "K3c", "K14a", "K14b", "K14c", "K4a", "K4b")), ("hypotheses_checks.csv", ("K5a", "K5b", "K6", "K7")),
         ("hypotheses_dropout.csv", ("K10a", "K10b (aux: sorted d0.3 vs MLP)")),
         ("hypotheses_volcorr.csv", ("K15a", "K15b", "K15c")),
         ("hypotheses_sample.csv", ("K17-H1", "K17-C1", "K18-H1", "K18-C1")))
# sections of the scoreboard that repeat a comparison under other settings, and the family suffix of their rows
SENSITIVITY = {"Repetitions with ten seeds (same test days), $h=1$": "repetition with ten seeds, $h=1$"}


def family_label(part, section, label):
    """Part and family of a scoreboard row; the rows of a sensitivity section get the part 'sensitivity' and the
    setting in the family name, so that they cannot be mistaken for the main family of the same comparison."""
    if section in SENSITIVITY:
        return "sensitivity", f"{label}: {SENSITIVITY[section]}"
    return part, label


def family_rows(root, fname, flt):
    f = root / "main" / "tables" / fname
    if not f.exists():
        return None
    d = pd.read_csv(f)
    for k, v in flt.items():
        if k not in d.columns:
            return None
        d = d[d[k].isin(v)] if isinstance(v, (list, tuple)) else d[d[k] == v]
    return d if len(d) else None


def n_days(root, h):
    return len(np.load(root / "main" / f"h{h}" / "origins.npy"))


def bh(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        running = min(running, p[i] * m / (rank + 1))
        adj[i] = running
    return adj


if __name__ == "__main__":
    prec, allrows = [], []
    for scoreboard_part, rows in (("main", sb.ROWS), ("secondary", sb.ROWS_SUPP)):
        section = None
        for lbl, fname, flt, *alt in rows:
            if fname is None:
                section = lbl
                continue
            part, family = family_label(scoreboard_part, section, lbl)
            roots = [(u, r) for u, r in sb.UNIVERSES]
            if alt:
                roots = [("Stocks", Path(str(sb.BASE) + alt[0]))]
            for u, root in roots:
                d = family_rows(root, fname, flt)
                if d is None:
                    continue
                for r in d.itertuples():
                    allrows.append(dict(part=part, family=family, universe=u, model=r.model, benchmark=r.benchmark,
                                        mean_diff=getattr(r, "mean_diff", np.nan), p=r.p, p_holm=r.p_holm,
                                        verdict=r.verdict))
                if fname == ECONOMIC or "dm" not in d.columns:
                    continue
                for r in d.itertuples():
                    h = int(r.h) if "h" in d.columns and pd.notna(r.h) else 5
                    e = sb.ewma_loss(root, h)
                    tq = stats.t.ppf(0.975, ewc_df(n_days(root, h)))
                    ef, s = 100 * r.mean_diff / e, 100 * abs(r.mean_diff / r.dm) / e
                    prec.append(dict(part=part, family=family, universe=u, h=h, model=r.model, benchmark=r.benchmark,
                                     effect=ef, ci_lo=ef - tq * s, ci_hi=ef + tq * s, halfwidth=tq * s,
                                     mde80=(tq + stats.norm.ppf(0.8)) * s))
    for u, root in sb.UNIVERSES:
        for fname, keep in CHECKS:
            f = root / "main" / "tables" / fname
            if not f.exists():
                continue
            d = pd.read_csv(f)
            for r in d[d.hypothesis.isin(keep)].itertuples():
                allrows.append(dict(part="robustness checks", family=f"{r.hypothesis}, $h={r.h}$, {r.block}", universe=u,
                                    model=r.model, benchmark=r.benchmark, mean_diff=r.mean_diff, p=r.p,
                                    p_holm=r.p_holm, verdict=r.verdict))
    P = pd.DataFrame(prec)
    out = sb.BASE / "main" / "tables"
    P.to_csv(out / "precision.csv", index=False)
    # a comparison listed in two families (H2 has the same benchmark with and without the range-based models) counts once
    A = pd.DataFrame(allrows).drop_duplicates(["universe", "model", "benchmark", "mean_diff", "p"], ignore_index=True)
    A["p_global_holm"] = hyp.holm(A.p.to_numpy())
    A["p_global_bh"] = bh(A.p.to_numpy())
    A.to_csv(out / "global_multiplicity.csv", index=False)

    pd.set_option("display.width", 250)
    print(P.groupby(["part", "family", "universe"], sort=False)
          .agg(effect_lo=("effect", "min"), effect_hi=("effect", "max"), halfwidth=("halfwidth", "max"),
               mde80=("mde80", "max")).round(2).to_string())
    sig = A[A.verdict != "indistinguishable"]
    print(f"\n{len(A)} comparisons in {A.groupby(['family', 'universe']).ngroups} families; "
          f"{len(sig)} significant within families")
    print(sig.assign(global_holm=sig.p_global_holm < 0.05, global_bh=sig.p_global_bh < 0.05)
          [["part", "family", "universe", "model", "benchmark", "verdict", "p", "p_holm", "p_global_holm",
            "p_global_bh", "global_holm", "global_bh"]].round(4).to_string())
