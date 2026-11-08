"""Scoreboard of all hypotheses for both universes, built from results*/main/tables/hypotheses*.csv.

Each cell counts the pairs (or comparisons) of the family whose verdict is 'more accurate', out of the pairs tested;
a trailing '-k' marks k comparisons with the opposite significant verdict ('less accurate').
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402


OUT = Path(__file__).resolve().parents[1] / "paper" / "tables"
ROOT_DIR = Path(__file__).resolve().parents[1]
BASE = ROOT_DIR / "results"
UNIVERSES = [("ETF", BASE), ("Stocks", ROOT_DIR / "results_stocks")]
E, R = "economic_tests.csv", "hypotheses_routes.csv"

LINEAR_TESTS = "hypotheses_linear.csv"
# (label, file, filter[, suffix of the results directory that replaces the stock universe]); file None = section title
# main text: the families of the three research questions
ROWS = [
    ("Primary hypotheses and the comparison with Linear", None, None),
    *[(f"H1: symmetric vs counterpart, $h={h}$", "hypotheses.csv", dict(hypothesis="H1", h=h, block="in-range"))
      for h in (1, 5, 22)],
    *[(f"H2: symmetric vs best classical, $h={h}$", "hypotheses.csv", dict(hypothesis="H2", h=h, block="in-range"))
      for h in (1, 5, 22)],
    *[(f"C1: symmetric vs Linear, $h={h}$", LINEAR_TESTS, dict(hypothesis="C1", h=h, benchmark="Linear"))
      for h in (1, 5, 22)],
    ("RQ1: architecture against learned symmetry", None, None),
    ("A1: raw inputs", "hypotheses_conditions.csv", dict(hypothesis="A1")),
    ("A2: pool of 50 portfolios", "hypotheses_conditions.csv", dict(hypothesis="A2", block="in-range, pool 50")),
    ("A2: pool of 500 portfolios", "hypotheses_conditions.csv", dict(hypothesis="A2", block="in-range, pool 500")),
    ("A4: Set Transformer vs + positions, main design", R, dict(hypothesis="A4", block="in-range, main design")),
    ("A4: Set Transformer vs + positions, pools", R,
     dict(hypothesis="A4", block=["in-range, pool 50", "in-range, pool 500"])),
    ("RQ2: simpler routes to invariance", None, None),
    ("B1: pool of 50 vs shuffled counterpart", R, dict(hypothesis="B1a", block="in-range, pool 50, shuffled counterpart")),
    ("B1: pool of 500 vs shuffled counterpart", R,
     dict(hypothesis="B1a", block="in-range, pool 500, shuffled counterpart")),
    ("B2: vs MLP-sorted, main design", R, dict(hypothesis="B2", block="in-range, main design")),
    ("B2: vs MLP-sorted, raw inputs", R, dict(hypothesis="B2", block="in-range, raw inputs")),
    ("B2: vs MLP-sorted, pool of 50", R, dict(hypothesis="B2", block="in-range, pool 50")),
    ("B2: vs MLP-sorted, pool of 500", R, dict(hypothesis="B2", block="in-range, pool 500")),
    ("B3: vs counterpart averaged over orderings", R, dict(hypothesis="B3")),
    ("B4: H1 on 54 stocks", R, dict(hypothesis="B4"), "_stocks54"),
    ("RQ3: flexibility without the engineered features", None, None),
    ("C2: vs invariant linear, raw inputs", "hypotheses_raw.csv", dict(hypothesis="C2")),
    ("Repetitions with ten seeds (same test days), $h=1$", None, None),
    ("H1", LINEAR_TESTS, dict(hypothesis="K1-H1", h=1), "_stocks"),
    ("B3", LINEAR_TESTS, dict(hypothesis="K1-B3", h=1), "_stocks"),
    ("B4", LINEAR_TESTS, dict(hypothesis="K1-B4", h=1), "_stocks54"),
]
# robustness of the comparisons one day ahead and the role of the features (main text)
ROBUST_ROWS = [
    ("H1 one day ahead", None, None),
    ("Main design", "hypotheses.csv", dict(hypothesis="H1", h=1, block="in-range")),
    ("Broader search, selected at $h=5$", "hypotheses_search.csv", dict(hypothesis="K3a", h=1)),
    ("Broader search, selected at $h=1$", "hypotheses_search.csv", dict(hypothesis="K14a", h=1)),
    ("Ten seeds (same test days)", LINEAR_TESTS, dict(hypothesis="K1-H1", h=1), "_stocks"),
    ("Newey--West test", "hypotheses_raw.csv", dict(hypothesis="K12-H1", h=1)),
    ("Without 2020", "hypotheses_excl_year.csv", dict(hypothesis="H1", h=1, block="in-range, excl. 2020")),
    ("Without 2026", "hypotheses_excl_year.csv", dict(hypothesis="H1", h=1, block="in-range, excl. 2026")),
    ("Without USO and UNG / the top-decile stocks", "hypotheses_sample.csv", dict(hypothesis=["K18-H1", "K17-H1"], h=1)),
    ("Deep Sets vs networks of matched size", "hypotheses_checks.csv", dict(hypothesis="K7", h=1)),
    ("Networks vs per-asset volatility model", "hypotheses_volcorr.csv", dict(hypothesis="K15a", h=1)),
    ("C1 one day ahead", None, None),
    ("Main design", LINEAR_TESTS, dict(hypothesis="C1", h=1, benchmark="Linear")),
    ("Broader search, selected at $h=5$", "hypotheses_search.csv", dict(hypothesis="K3b", h=1)),
    ("Broader search, selected at $h=1$", "hypotheses_search.csv", dict(hypothesis="K14b", h=1)),
    ("Newey--West test", "hypotheses_raw.csv", dict(hypothesis="K12-C1", h=1)),
    ("Without USO and UNG / the top-decile stocks", "hypotheses_sample.csv", dict(hypothesis=["K18-C1", "K17-C1"], h=1)),
    ("Linear without a feature group vs Linear, $h=1,5,22$", None, None),
    ("Without the element features", "hypotheses_checks.csv", dict(hypothesis="K6", model="Linear-noasset")),
    ("Without the Euler contributions", "hypotheses_checks.csv", dict(hypothesis="K6", model="Linear-noeuler")),
    ("Without the correlation features", "hypotheses_checks.csv", dict(hypothesis="K6", model="Linear-nopairs")),
    ("Without the portfolio-level features", "hypotheses_checks.csv", dict(hypothesis="K6", model="Linear-noport")),
    ("Portfolio-level features only", "hypotheses_checks.csv", dict(hypothesis="K6", model="Linear-portonly")),
]
# the main comparisons, shown in the main text as a forest plot (scripts/53_forest_plot.py)
ROWS_MAIN = [r for r in ROWS[1:10]]
# secondary families (supplementary material, written by scripts/46_supplement_tables.py)
ROWS_SUPP = [
    *ROWS_MAIN,
    *[(f"H2 (classical models without range-based variances), $h={h}$", "hypotheses_h2norange.csv",
       dict(hypothesis="H2", h=h, block="in-range")) for h in (1, 5, 22)],
    ("H1: minimum-variance portfolios", E, dict(hypothesis="H1-minvar")),
    *[(f"H1: volatility targeting, $h={h}$", E, dict(hypothesis="H1-voltarget", h=h)) for h in (1, 5, 22)],
    ("H2: minimum-variance portfolios", E, dict(hypothesis="H2-minvar")),
    *[(f"H2: volatility targeting, $h={h}$", E, dict(hypothesis="H2-voltarget", h=h)) for h in (1, 5, 22)],
    ("G1: advantage grows with $N$", "hypotheses.csv", dict(hypothesis="G1a", h=5)),
    ("G1: long--short weights, $h=5$", "hypotheses.csv", dict(hypothesis="G1b", h=5)),
    ("G1: unseen assets, $h=5$", "hypotheses.csv", dict(hypothesis="G1c", h=5)),
    ("G2: short training history", "hypotheses.csv", dict(hypothesis="G2")),
    ("A3: portfolios with $N>20$", "hypotheses_conditions.csv", dict(hypothesis="A3")),
    ("Deep Sets + pairs vs MLP, raw inputs", R, dict(hypothesis="A1-pairs")),
    *[(f"C3: symmetric vs GBM, $h={h}$", LINEAR_TESTS, dict(hypothesis="C3", h=h, benchmark="GBM")) for h in (1, 5, 22)],
]


IN_RANGE = ["N5", "N10", "N20", "N10-conc", "N10-EW"]


def ewma_loss(root, h, _cache={}):
    """Mean in-range QLIKE of EWMA (the unit of the effect sizes: one percentage point of the EWMA loss = 0.01 of it),
    from the loss table of scripts/06_evaluate.py."""
    key = (str(root), h)
    if key not in _cache:
        f = root / "main" / "tables" / f"losses_h{h}.csv"
        if not f.exists():
            raise FileNotFoundError(f"{f} is needed for the effect sizes")
        _cache[key] = float(pd.read_csv(f).query("block == 'in-range' and model == 'EWMA'").qlike.iloc[0])
    return _cache[key]


def cell(root, fname, flt):
    """(verdict count, effect range, range of Holm-adjusted p-values): effect = mean daily loss differential (first model
    minus second) in percentage points of the in-range EWMA loss; negative favors the symmetric network. Economic
    comparisons: no effect size."""
    f = root / "main" / "tables" / fname
    if not f.exists():
        return "--", "", ""
    d = pd.read_csv(f)
    for k, v in flt.items():
        if k not in d.columns:
            return "--", "", ""
        d = d[d[k].isin(v)] if isinstance(v, (list, tuple)) else d[d[k] == v]
    if not len(d):
        return "--", "", ""
    good = (d.verdict == "more accurate").sum()
    bad = (d.verdict == "less accurate").sum()
    count = f"{good}/{len(d)}" + (f" ($-${bad})" if bad else "")
    eff = ""
    if fname != E and "mean_diff" in d.columns:
        hs = d.h.astype(int) if "h" in d.columns and d.h.notna().all() else pd.Series(5, index=d.index)
        v = (100 * d.mean_diff / hs.map(lambda h: ewma_loss(root, h))).to_numpy()  # each row in its own EWMA unit
        if len(v):
            lo, hi = v.min(), v.max()
            fmt = lambda x: f"${x:.1f}$".replace("$-", "$-")
            eff = fmt(lo) if abs(hi - lo) < 0.05 else f"{fmt(lo)} to {fmt(hi)}"
    pv = ""
    if "p_holm" in d.columns:
        fp = lambda x: "$<$0.001" if x < 0.001 else f"{x:.3f}"
        lo, hi = d.p_holm.min(), d.p_holm.max()
        pv = fp(lo) if fp(lo) == fp(hi) else f"{fp(lo)}--{fp(hi)}"
    return count, eff, pv


def write(rows, name, label, caption):
    L = ["\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}",
         "\\caption{" + caption + " Verdict: comparisons decided in favor of the symmetric network out of those tested; "
         "($-k$): $k$ against it; `--': not run. Effect: range of the mean QLIKE differential in pp, "
         "negative favors the symmetric network" + ("" if name == "scoreboard" else " (growth with $N$, G2: the stated condition); no effect size for the economic "
                      "comparisons") + ". $p_{\\text{Holm}}$: range of the Holm-adjusted $p$-values (Holm over all "
         "comparisons of the hypothesis)."
         + "}\\label{" + label + "}",
         "\\begin{tabular}{lcrrcrr}\\toprule",
         " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{u}}}" for u, _ in UNIVERSES) + "\\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
         "Hypothesis & " + " & ".join("verdict & effect (pp) & $p_{\\text{Holm}}$" for _ in UNIVERSES)
         + "\\\\ \\midrule"]
    for i, (lbl, fname, flt, *alt) in enumerate(rows):
        if fname is None:
            L += ([] if i == 0 else ["\\midrule"]) + [f"\\multicolumn{{7}}{{l}}{{\\emph{{{lbl}}}}}\\\\"]
            continue
        roots = [root for _, root in UNIVERSES]
        if alt:  # run on a sub-universe only (B4): no ETF cell, stock cell from that directory
            roots = [None, Path(str(BASE) + alt[0])]
        cells = [cell(r, fname, flt) if r else ("--", "", "") for r in roots]
        L.append(f"{lbl} & " + " & ".join(f"{c} & {e} & {p}" for c, e, p in cells) + "\\\\")
    L += ["\\bottomrule\\end{tabular}", "\\end{table}"]
    (OUT / f"{name}.tex").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[4:-2]))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    write(ROWS, "scoreboard", "tab:scoreboard",
          "Verdicts of the hypotheses, $h=5$ unless stated otherwise (A4, B2 in the main design and B3: all horizons "
          "of the design). B4 and its repetition with ten seeds use 54 stocks.")
    write(ROBUST_ROWS, "robust_main", "tab:robust",
          "Robustness of H1 and C1 one day ahead and the role of the features. Broader search: 21 configurations per "
          "model, three validation years, per universe; ten seeds: the main runs with five more seeds; Newey--West: the "
          "test with that long-run variance and the HLN correction; without USO and UNG (funds) or the twelve stocks "
          "with the highest total return (stocks): in-range portfolios that hold none of them; matched size: Deep Sets "
          "against an MLP of its size and a Deep Set of the size of the MLP; per-asset model: a network of the volatility "
          "of each asset combined with the EWMA correlation. Feature groups: Linear without the group against Linear; "
          "($-k$): removing the group makes Linear less accurate in $k$ comparisons.")
