"""Confidence intervals and equivalence tests of the symmetric networks against Linear and against their counterparts.

The standard error of every mean daily loss differential is recovered from the fixed-smoothing Diebold-Mariano statistic
already stored with it (se = mean / DM), so the intervals use exactly the variance of the tests, with the t distribution
of that test (floor(0.4 T^(2/3)) degrees of freedom). Differentials and interval bounds are expressed in percentage
points of the in-range EWMA loss. TOST: the two models are equivalent within a margin m if the 90% interval lies inside
(-m, m), i.e. both one-sided tests reject at 5%; the margin is 2 points for both universes, 1 point as a sensitivity. The
claim that all five networks of a family are equivalent is an intersection-union test and needs no correction; for
the five individual claims jointly, Bonferroni: both one-sided tests at 5%/5, i.e. the 98% interval inside (-m, m).
Writes results*/main/tables/equivalence.csv for the current universe.

Usage: [PVOL_UNIVERSE=stocks] python scripts/39_equivalence.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import t as student  # noqa: E402

from pvol.config import RESULTS  # noqa: E402
from pvol.evaluate import ewc_df  # noqa: E402

T = RESULTS / "main" / "tables"
MARGINS = (2.0, 1.0)  # the margin of the paper, then the sensitivity
FAMILY = 5  # symmetric networks per family

linear_tests = pd.read_csv(T / "hypotheses_linear.csv")
c1 = linear_tests[(linear_tests.hypothesis == "C1") & (linear_tests.benchmark == "Linear") & (linear_tests.block == "in-range")]
h1 = pd.read_csv(T / "hypotheses.csv")
h1 = h1[(h1.hypothesis == "H1") & (h1.block == "in-range")]
rows = []
for fam, d in (("C1", c1), ("H1", h1)):
    for _, r in d.iterrows():
        ewma = pd.read_csv(T / f"losses_h{r.h}.csv").query("block == 'in-range' and model == 'EWMA'").qlike.iloc[0]
        md, se = 100 * r.mean_diff / ewma, 100 * abs(r.mean_diff / r.dm) / ewma
        q = lambda a: student.ppf(a, ewc_df(len(np.load(RESULTS / "main" / f"h{r.h}" / "origins.npy"))))  # noqa: E731
        rec = dict(family=fam, h=r.h, model=r.model, mean_diff_pp=md, se_pp=se,
                   lo95=md - q(0.975) * se, hi95=md + q(0.975) * se,
                   lo90=md - q(0.95) * se, hi90=md + q(0.95) * se,
                   lo98=md - q(1 - 0.05 / FAMILY) * se, hi98=md + q(1 - 0.05 / FAMILY) * se)
        for m in MARGINS:
            rec[f"equivalent_{m:g}pp"] = bool(-m < rec["lo90"] and rec["hi90"] < m)
            rec[f"equivalent_{m:g}pp_bonf"] = bool(-m < rec["lo98"] and rec["hi98"] < m)
        rows.append(rec)
out = pd.DataFrame(rows)
out.to_csv(T / "equivalence.csv", index=False)
print(out.groupby(["family", "h"]).agg(max_abs95=("hi95", lambda s: max(s.abs().max(), out.loc[s.index, "lo95"].abs().max())),
                                       eq1=("equivalent_1pp", "sum"), eq2=("equivalent_2pp", "sum"),
                                       eq2_bonf=("equivalent_2pp_bonf", "sum"), n=("model", "size")).round(1))
