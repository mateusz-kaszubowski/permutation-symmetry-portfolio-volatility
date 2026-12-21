"""Numbers quoted in the prose of the article and of the supplementary material, computed from the result tables of
results*/ and written as LaTeX macros to paper/numbers.tex.

The text writes \\pv{key}; an undefined key stops the compilation. Loss ratios are printed with three decimals; a
difference in percentage points (pp) is taken either between the printed ratios (ppd) or from the unrounded ratios,
following the text for each number. Other quantities use the precision of the text, and bounds stated as 'at most' or
'below' are rounded up. Usage: python scripts/64_paper_numbers.py [--out paper/numbers.tex]
"""
import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))
from pvol.dataset import effective_pool_size, pool_sizes  # noqa: E402
from pvol.train import TrainCfg  # noqa: E402
OUT = ROOT_DIR / "paper" / "numbers.tex"

SYM = ["DeepSets", "PENet", "SetTransformer", "SetGRU", "EQCov"]
COUNTERPART = {"DeepSets": "MLP", "PENet": "MLP", "SetTransformer": "MLP", "SetGRU": "GRU", "EQCov": "MLP"}
CLASSICAL = ["HIST", "EWMA", "EWMA-opt", "HAR", "HAR-WLS", "HARX", "LogHAR-X", "HEAVY", "GARCH", "GJR", "DCC", "LW",
             "EWMANLS", "DCCNL", "PCA-F"]
# names of the models in the text where they differ from the names in the result tables
DISPLAY = {"GJR": "GJR-GARCH", "HARX": "HAR-X", "EWMANLS": "EWMA-NLS", "DCCNL": "DCC-NL"}
UNIV = ("etf", "stocks")
MORE = "more accurate"

WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen twenty twenty-one twenty-two twenty-three twenty-four twenty-five twenty-six "
         "twenty-seven twenty-eight twenty-nine thirty").split()


# formatting -----------------------------------------------------------------------------------------------------------
def fmt(x, d):
    """x with d decimals (round half to even on the binary value, as Python's format); no negative zero."""
    s = f"{float(x):.{d}f}"
    return s[1:] if re.fullmatch(r"-0\.?0*", s) else s


def r3(x):
    """A loss ratio as printed (three decimals)."""
    return float(fmt(x, 3))


def ppd(a, b, absolute=False):
    """Difference a - b of two loss ratios in pp, from the ratios as printed with three decimals."""
    v = (r3(a) - r3(b)) * 100
    return fmt(abs(v) if absolute else v, 1)


def pp(x, d=1):
    """A difference of loss ratios (or a share) in pp or per cent, from the unrounded value."""
    return fmt(100 * x, d)


def ceil_fmt(x, d):
    """The smallest number with d decimals that is not below x, for bounds such as 'at most' and 'below'."""
    return fmt(math.ceil(round(x * 10 ** d, 9)) / 10 ** d, d)


def signed(x, d):
    s = fmt(x, d)
    return s if s.startswith("-") or float(s) == 0 else "+" + s


def fmt_range(values, d, d_hi=None):
    """'lo--hi' of the values with d decimals (d_hi for the upper end), or one value when both ends print alike."""
    v = [float(x) for x in values]
    lo, hi = fmt(min(v), d), fmt(max(v), d if d_hi is None else d_hi)
    return lo if lo == hi else f"{lo}--{hi}"


def display(model):
    return DISPLAY.get(model, model)


def same(values):
    """The common value of a statement that holds for several cases (e.g. 'in each universe')."""
    v = set(values)
    if len(v) != 1:
        raise ValueError(f"the text states one value for all cases, the results differ: {values}")
    return v.pop()


def fmt_p(p, d=3):
    return f"<{10 ** -d:.{d}f}" if p < 10 ** -d else fmt(p, d)


def thousands(n):
    return f"{int(n):,}"


def word(n, capital=False):
    n = int(n)
    if not 0 <= n < len(WORDS):
        raise ValueError(f"no word for {n}")
    w = WORDS[n]
    return w.capitalize() if capital else w


# store and output -----------------------------------------------------------------------------------------------------
class Numbers(dict):
    """Formatted values by key; a key is set once."""

    def __setitem__(self, key, value):
        if not re.fullmatch(r"[A-Za-z0-9.\-]+", key):
            raise ValueError(f"bad key {key!r}")
        if re.search(r"[{}\\%#]", str(value)):
            raise ValueError(f"bad value {value!r} for {key}")
        if key in self:
            raise KeyError(f"{key} set twice")
        super().__setitem__(key, str(value))

    def count(self, key, n, *forms):
        """A count in the given forms: 'num' (key), 'word' (key.word), 'Word' (key.Word, capitalized) and 'none'
        (key.none, the word with 'none' for zero)."""
        for f in forms or ("num",):
            if f == "num":
                self[key] = str(int(n))
            elif f == "none":
                self[f"{key}.none"] = "none" if n == 0 else word(n)
            else:
                self[f"{key}.{f}"] = word(n, capital=f == "Word")


HEADER = r"""% Numbers quoted in the text of the article and of the supplementary material.
% Generated by scripts/64_paper_numbers.py from the result tables; do not edit by hand.
% \pv{key} prints the value of key; an unknown key stops the compilation.
\providecommand{\pv}[1]{\ifcsname pv:#1\endcsname\csname pv:#1\endcsname\else
  \PackageError{numbers}{Unknown number key '#1'}{Run scripts/64_paper_numbers.py or correct the key.}\fi}
"""


def render(values):
    lines = [HEADER.rstrip("\n")]
    lines += [f"\\expandafter\\def\\csname pv:{k}\\endcsname{{{values[k]}}}" for k in sorted(values)]
    return "\n".join(lines) + "\n"


# result tables --------------------------------------------------------------------------------------------------------
@dataclass
class Ctx:
    etf: Path = ROOT_DIR / "results"
    stocks: Path = ROOT_DIR / "results_stocks"
    stocks54: Path = ROOT_DIR / "results_stocks54"
    _cache: dict = field(default_factory=dict, repr=False)

    def root(self, u):
        return getattr(self, u)

    def t(self, u, name, exp="main"):
        """A result table of universe u (etf, stocks, stocks54)."""
        key = (u, exp, name)
        if key not in self._cache:
            self._cache[key] = pd.read_csv(self.root(u) / exp / "tables" / name)
        return self._cache[key]

    def lev(self, u, h, model):
        """QLIKE relative to EWMA on the in-range portfolios of the main experiment, for every trained variant."""
        d = self.t(u, "routes_levels.csv")
        return d[(d.h == h) & (d.model == model)].qlike_rel_ewma.item()

    def rel(self, u, h, model, block="in-range", exp="main"):
        """QLIKE relative to EWMA of a model on a block."""
        d = self.t(u, f"losses_h{h}.csv", exp)
        return d[(d.block == block) & (d.model == model)].qlike_rel_ewma.item()


def sel(d, **kw):
    """Rows of d whose columns equal the given values (a list means any of them)."""
    m = pd.Series(True, index=d.index)
    for c, v in kw.items():
        m &= d[c].isin(v) if isinstance(v, (list, tuple, set)) else d[c] == v
    if not m.any():
        raise LookupError(f"no rows for {kw}")
    return d[m]


def best_classical(ctx, u, h):
    """The classical model with the lowest mean in-range loss (the best classical model in hindsight)."""
    return min(CLASSICAL, key=lambda m: ctx.rel(u, h, m))


def n_more(d):
    return int((d.verdict == MORE).sum())


# groups: each adds the numbers of one part of the text ----------------------------------------------------------------
def group_h1(ctx, N):
    """H1: decided pairs and the differences of the symmetric networks from their counterparts."""
    d = ctx.t("stocks", "hypotheses.csv")
    N.count("H1.stocks.h1.decided", n_more(sel(d, hypothesis="H1", h=1, block="in-range")), "word")
    N["H1.stocks.h1.gap"] = fmt_range([float(ppd(ctx.rel("stocks", 1, COUNTERPART[m]), ctx.rel("stocks", 1, m)))
                                       for m in SYM], 1)


def group_overall(ctx, N):
    """Overall accuracy: loss ratios of the main table and the gap of the networks to the best classical model."""
    quoted = {"etf": {1: ["GJR", "LogHAR-X"], 5: ["HEAVY", "EQCov", "MLP"], 22: ["Linear"]},
              "stocks": {1: ["GJR", "LogHAR-X"], 5: ["SetTransformerPos", "Linear"], 22: ["Linear"]}}
    N["best.h1"] = display(same(best_classical(ctx, u, 1) for u in UNIV))
    for u in UNIV:
        N[f"best.{u}.h22"] = display(best_classical(ctx, u, 22))
        for h in (1, 22):
            N[f"best.{u}.h{h}.loss"] = fmt(ctx.rel(u, h, best_classical(ctx, u, h)), 3)
        for h, models in quoted[u].items():
            for m in models:
                N[f"loss.{u}.h{h}.{m}"] = fmt(ctx.rel(u, h, m), 3)
        N[f"overall.{u}.h1.sym"] = fmt_range([ctx.rel(u, 1, m) for m in SYM], 3)
        best = min(ctx.rel(u, 22, m) for m in CLASSICAL)
        N[f"overall.{u}.h22.gap"] = fmt_range([100 * (ctx.rel(u, 22, m) - best) for m in SYM], 1)
    N["overall.stocks.h5.sym"] = fmt_range([ctx.rel("stocks", 5, m) for m in SYM], 3)
    N["overall.ewmaopt.long"] = fmt_range([ctx.rel(u, h, "EWMA-opt") for u in UNIV for h in (5, 22)], 3)
    n = {f: sum(len(sel(ctx.t(u, "hypotheses.csv"), hypothesis=f, block="in-range")) for u in UNIV)
         for f in ("H1", "H2")}
    N.count("H2.n", n["H2"], "word")
    N.count("H1H2.n", same(n.values()), "word")
    N.count("H2norange.h1.decided", same(n_more(sel(ctx.t(u, "hypotheses_h2norange.csv"), hypothesis="H2", h=1,
                                                    block="in-range")) for u in UNIV), "word")


def perm_pct(ctx, u, h, model, col):
    """Range of the log-variance forecasts over orderings as the excess of the largest forecast over the smallest, %."""
    d = ctx.t(u, f"perm_h{h}.csv")
    return 100 * math.expm1(d[d.model == model][col].item())


def group_rq1(ctx, N):
    """RQ1: permutation consistency, parameters, removing the aids (A1-A3), the Set Transformer with positions (A4)."""
    N["perm.h5.median"] = fmt_range([perm_pct(ctx, u, 5, m, "median_range_logvar") for u in UNIV
                                     for m in ("MLP", "GRU")], 0)
    N["perm.h5.p99"] = fmt_range([perm_pct(ctx, u, 5, m, "p99_range_logvar") for u in UNIV for m in ("MLP", "GRU")], 0)
    N["perm.h5.stpos.median"] = ceil_fmt(max(perm_pct(ctx, u, 5, "SetTransformerPos", "median_range_logvar")
                                             for u in UNIV), 1)
    N["perm.h5.stpos.p99"] = ceil_fmt(max(perm_pct(ctx, u, 5, "SetTransformerPos", "p99_range_logvar")
                                          for u in UNIV), 0)
    for u in UNIV:
        c = ctx.t(u, "compute_cost.csv").set_index("model").params
        if u == "etf":
            N["params.etf.sym"] = fmt_range(c[SYM] / 1000, 0)
        for m in ("MLP", "GRU"):
            N[f"params.{u}.{m}"] = fmt(c[m] / 1000, 0)
        N[f"pairs.{u}.h5.main"] = fmt(ctx.lev(u, 5, "DeepSetsP"), 3)
    cond = {u: ctx.t(u, "conditions_levels.csv").set_index("model").qlike_rel_ewma_in_range for u in UNIV}
    # A1: raw inputs
    for u in UNIV:
        N[f"A1.{u}.MLP.loss"] = ppd(cond[u]["MLP-RAW"], cond[u]["MLP"])
        N[f"A1.{u}.GRU.loss"] = ppd(cond[u]["GRU-RAW"], cond[u]["GRU"])
        N.count(f"A1.{u}.decided", n_more(sel(ctx.t(u, "hypotheses_conditions.csv"), hypothesis="A1")), "word")
        N[f"A1pairs.{u}.loss"] = fmt(cond[u]["DeepSetsP-RAW"], 3)
    N["A1.MLP.share"] = fmt_range([float(ppd(cond[u]["MLP-RAW"], cond[u]["MLP"])) / (100 - 100 * r3(cond[u]["MLP"]))
                                   * 100 for u in UNIV], 0)
    N["A1.PENet.loss.max"] = fmt(max(float(ppd(cond[u]["PENet-RAW"], cond[u]["PENet"])) for u in UNIV), 1)
    # A2: fixed pools
    N["A2.MLP.loss"] = fmt_range([float(ppd(cond[u]["MLP-P50"], cond[u]["MLP"])) for u in UNIV], 1)
    for u in UNIV:
        d = ctx.t(u, "hypotheses_conditions.csv")
        for pool in (50, 500):
            N.count(f"A2.{u}.p{pool}.decided", n_more(sel(d, hypothesis="A2", block=f"in-range, pool {pool}")),
                    "none" if u == "etf" else "word")
    N["A2.etf.MLP.p500"] = fmt(cond["etf"]["MLP-P500"], 3)
    # A4: the Set Transformer with positions
    diffs = [100 * (r3(ctx.lev(u, h, "SetTransformer")) - r3(ctx.lev(u, h, "SetTransformerPos")))
             for u in UNIV for h in (1, 5, 22)]
    N["A4.main.gap.min"], N["A4.main.gap.max"] = fmt(min(diffs), 1), fmt(max(diffs), 1)
    for u in UNIV:
        N[f"A4.{u}.p50.pos"] = fmt(ctx.lev(u, 5, "SetTransformerPos-P50"), 3)
        N[f"A4.{u}.p50.sym"] = fmt(ctx.lev(u, 5, "SetTransformer-P50"), 3)


def group_rq2(ctx, N):
    """RQ2: shuffling (B1), sorting (B2), averaging over orderings (B3), the one-day advantage for the stocks (B4)."""
    for u in UNIV:
        N[f"B1.{u}.MLP.fixed"] = fmt(ctx.lev(u, 5, "MLP-P50"), 3)
        N[f"B1.{u}.MLP.shuffled"] = fmt(ctx.lev(u, 5, "MLP-P50s"), 3)
    b1 = sel(ctx.t("stocks", "hypotheses_routes.csv"), hypothesis="B1a")
    N["B1.stocks.gap"] = fmt_range([100 * (ctx.lev("stocks", 5, b) - ctx.lev("stocks", 5, m))
                                    for m, b in zip(b1.model, b1.benchmark)], 1)
    main = {u: sel(ctx.t(u, "hypotheses_routes.csv"), hypothesis="B2", block="in-range, main design") for u in UNIV}
    N.count("B2.main.decided", same(n_more(main[u]) for u in UNIV), "none")
    N.count("B2.main.n", same(len(main[u]) for u in UNIV), "word")
    for u in UNIV:
        for m in ("MLP-sorted-RAW", "MLP-RAW", "MLP-sorted-P50", "MLP-P50"):
            N[f"B2.{u}.{m}"] = fmt(ctx.lev(u, 5, m), 3)
    b2 = sel(ctx.t("stocks", "hypotheses_routes.csv"), hypothesis="B2", block="in-range, pool 50")
    N["B2.stocks.p50.gap"] = fmt_range([100 * (ctx.lev("stocks", 5, b) - ctx.lev("stocks", 5, m))
                                        for m, b in zip(b2.model, b2.benchmark)], 1)
    tta = [100 * abs(ctx.lev(u, h, m + "-TTA") - ctx.lev(u, h, m))
           for u in UNIV for h in (1, 5) for m in ("MLP", "GRU")]
    N["B3.change.max"] = fmt(max(tta), 1)
    b3 = {u: sel(ctx.t(u, "hypotheses_routes.csv"), hypothesis="B3") for u in UNIV}
    N.count("B3.stocks.decided", n_more(b3["stocks"]), "word")
    N.count("B3.stocks.n", len(b3["stocks"]), "word")
    N.count("B3.etf.decided", n_more(b3["etf"]), "none")
    b4 = sel(ctx.t("stocks54", "hypotheses_routes.csv"), hypothesis="B4")
    N.count("B4.decided", n_more(b4), "word")
    N.count("B4.n", len(b4), "word")
    k1 = sel(ctx.t("stocks", "hypotheses_linear.csv"), hypothesis="K1-H1", h=1)
    N.count("K1.H1.decided", n_more(k1), "word")
    N.count("K12.H1.stocks.h1.decided", n_more(sel(ctx.t("stocks", "hypotheses_raw.csv"), hypothesis="K12-H1", h=1)),
            "word")
    search = ctx.t("stocks", "hypotheses_search.csv")
    N.count("K3a.stocks.h1.decided", n_more(sel(search, hypothesis="K3a", h=1)), "none")
    N.count("K14a.stocks.h1.decided", n_more(sel(search, hypothesis="K14a", h=1)), "word")
    N.count("K17.H1.h1.decided", n_more(sel(ctx.t("stocks", "hypotheses_sample.csv"), hypothesis="K17-H1", h=1)),
            "word")
    gaps = [100 * (ctx.rel("stocks", 1, COUNTERPART[m]) - ctx.rel("stocks", 1, m)) for m in SYM]
    N["H1.stocks.h1.gap.bound"] = ceil_fmt(max(gaps) + 1e-9, 0)
    N["H1.stocks.h1.gap.bound.word"] = word(int(N["H1.stocks.h1.gap.bound"]))


def group_rq3(ctx, N):
    """RQ3: Linear (C1, equivalence), GBM (C3), raw inputs (C2), the feature ablation (K6) and VolCorr (K15)."""
    eq = {u: ctx.t(u, "equivalence.csv") for u in UNIV}
    N.count("equiv.h1.2pp", same(int(sel(eq[u], family="C1", h=1).equivalent_2pp.sum()) for u in UNIV), "word")
    for u in UNIV:
        N.count(f"equiv.{u}.h1.1pp", int(sel(eq[u], family="C1", h=1).equivalent_1pp.sum()), "word")
    N["C1.etf.h1.gap"] = fmt_range(-sel(eq["etf"], family="C1", h=1).mean_diff_pp, 1)
    for h in (5, 22):
        bounds = pd.concat([sel(eq[u], family="C1", h=h)[["lo95", "hi95"]].abs().max(axis=1) for u in UNIV])
        N[f"C1.h{h}.ci.reach"] = fmt(bounds.max(), 0)
    for u in UNIV:
        N[f"C1.{u}.h22.sym"] = fmt_range([ctx.rel(u, 22, m) for m in SYM], 3)
        c3 = sel(ctx.t(u, "hypotheses_linear.csv"), hypothesis="C3")
        if u == "stocks":
            N.count("C3.stocks.decided", n_more(c3), "word")
            N.count("C3.stocks.n", len(c3), "word")
        N[f"C2.{u}.Linear.loss"] = pp(ctx.lev(u, 5, "Linear-RAW") - ctx.lev(u, 5, "Linear"))
        N.count(f"C2.{u}.decided", n_more(sel(ctx.t(u, "hypotheses_raw.csv"), hypothesis="C2")), "word")
    c2 = sel(ctx.t("etf", "hypotheses_raw.csv"), hypothesis="C2")
    N["C2.etf.gap"] = fmt_range([100 * (ctx.lev("etf", 5, b) - ctx.lev("etf", 5, m))
                                 for m, b in zip(c2.model, c2.benchmark)], 1)
    k6 = {g: [100 * (ctx.lev(u, h, f"Linear-{g}") - ctx.lev(u, h, "Linear")) for u in UNIV for h in (1, 5, 22)]
          for g in ("noasset", "noeuler", "nopairs", "noport", "portonly")}
    N["K6.noasset"] = fmt_range(k6["noasset"], 1)
    N["K6.portonly"] = fmt_range(k6["portonly"], 1)
    other = k6["nopairs"] + k6["noport"] + k6["noeuler"][:2] + k6["noeuler"][3:]  # without Euler, funds, h=22
    N["K6.other.max"] = fmt(max(other), 1)
    N["K6.noeuler.etf.h22"] = fmt(k6["noeuler"][2], 1)
    N.count("K6.n", sum(len(sel(ctx.t(u, "hypotheses_checks.csv"), hypothesis="K6")) for u in UNIV), "word")
    for u in UNIV:
        N[f"K15.{u}.h1.asset"] = fmt(ctx.lev(u, 1, "VolCorr-asset"), 3)
    N["K15.h1.gap"] = fmt_range([float(ppd(ctx.lev(u, 1, "VolCorr-asset"), ctx.lev(u, 1, m))) for u in UNIV
                                 for m in SYM], 1)


def group_tests(ctx, N):
    """Multiplicity over all comparisons, size of the tests, precision, SPA, training protocol and seeds."""
    g = ctx.t("etf", "global_multiplicity.csv")
    N["global.n"] = str(len(g))
    N["global.holm"] = str(int((g.p_global_holm < 0.05).sum()))
    N["global.bh"] = str(int((g.p_global_bh < 0.05).sum()))
    k10 = g[g.family.str.startswith("K10b") & (g.p_global_holm < 0.05)]
    N.count("global.holm.K10", len(k10), "word")
    s = ctx.t("etf", "ewc_size.csv")
    sim = s[~s.process.str.startswith("bootstrap")]
    boot = s[s.process.str.startswith("bootstrap")].set_index("h")
    N["size.h1.ewc"] = fmt_range(100 * s[s.h == 1].size_main, 0)
    N["size.h5.ewc.max"] = fmt(100 * sim[sim.h == 5].size_main.max(), 0)
    N["size.h5.nw"] = fmt(100 * sim[sim.h == 5].size_nw.max(), 0)
    N["size.h22.ewc"] = fmt(100 * sim[sim.h == 22].size_main.mean(), 0)
    N["size.h22.nw"] = fmt(100 * sim[sim.h == 22].size_nw.mean(), 0)
    N["size.boot.h5.ewc"] = fmt(100 * boot.size_main[5], 0)
    N["size.boot.h5.nw"] = fmt(100 * boot.size_nw[5], 0)
    N["size.boot.h22"] = fmt(100 * boot.size_main[22], 0)
    T = s.groupby("h")["T"].first()
    N["targets.h22"] = thousands(T[22])
    N["targets.h22.months"] = fmt(T[22] / 22, 0)
    pr = ctx.t("etf", "precision.csv")
    pr = pr[(pr.part == "main") & pr.family.str[:2].isin(["H1", "H2", "C1"])]
    hw = pr.groupby([pr.family.str[:2], "h"]).halfwidth.max()
    N["precision.h1.hw"] = fmt(hw.xs(1, level="h").max(), 1)
    N["precision.h5.hw"] = fmt(hw.xs(5, level="h").max(), 1)
    for f in ("H1", "C1", "H2"):
        N[f"precision.h22.{f}.hw"] = fmt(hw[(f, 22)], 1)
    N["precision.h22.mde"] = fmt(pr[pr.h == 22].mde80.max(), 0)
    spa = {u: ctx.t(u, "spa.csv") for u in UNIV}
    fwd = {u: spa[u][spa[u].direction.str.startswith("networks")] for u in UNIV}
    rej = {(u, h): int((sel(fwd[u], h=h).p_consistent < 0.05).sum()) for u in UNIV for h in (1, 5, 22)}
    N["spa.stocks.h1.HEAVY"] = fmt_p(sel(fwd["stocks"], h=1, benchmark="HEAVY").p_consistent.item())
    N["spa.etf.h5"], N["spa.stocks.h5"] = str(rej["etf", 5]), str(rej["stocks", 5])
    N.count("spa.h22", same(rej[u, 22] for u in UNIV), "word")
    rev = pd.concat([spa[u][spa[u].direction.str.startswith("classical")] for u in UNIV])
    N["spa.reverse.min"] = fmt(rev.p_consistent.min(), 2)
    ke = pd.concat([ctx.t(u, "kept_epochs.csv") for u in UNIV])
    N["epochs.short"] = fmt_range(100 * ke[ke.h < 22].share_epoch_1_2, 0)
    N["epochs.h22"] = fmt_range(100 * ke[ke.h == 22].share_epoch_1_2, 0)
    sd = pd.concat([ctx.t(u, "seed_sd.csv") for u in UNIV])
    sd = sd.assign(r=100 * sd.sd_loss / sd.mean_loss)
    N["seeds.h1.max"] = ceil_fmt(sd[sd.h == 1].r.max(), 1)
    N["seeds.h5.max"] = ceil_fmt(sd[sd.h == 5].r.max() + 1e-9, 0)


def group_other(ctx, N):
    """Positions with zero weight (one and five added assets)."""
    z = pd.concat([ctx.t(u, "zero_weights.csv") for u in UNIV])
    z = z.assign(median=100 * z["median"], p99=100 * z.p99)
    one, five = z[z.k == 1], z[z.k == 5]
    N["zero.Linear.median"] = fmt_range(one[one.model == "Linear"]["median"], 1)
    s = one[one.model.isin(SYM)]
    N["zero.sym.median"] = fmt_range(s["median"], 1, 0)
    N["zero.sym.p99"] = fmt_range(s.p99, 0)
    N["zero.MLP.median"] = fmt_range(one[one.model == "MLP"]["median"], 0)
    N["zero.MLP.p99"] = fmt_range(one[one.model == "MLP"].p99, 0)
    N["zero.five.median"] = fmt_range(five["median"], 0)


def group_econ(ctx, N):
    """Minimum variance, volatility targeting with costs, value-at-risk and the time to forecast new portfolios."""
    e = sel(ctx.t("stocks", "economic_tests.csv"), hypothesis="H1-minvar")
    won = e[e.verdict == MORE]
    N.count("minvar.stocks.decided", len(won), "word")
    N["minvar.stocks.sym"] = fmt_range(100 * won.loss_a, 1)
    N["minvar.stocks.counterpart"] = fmt_range(100 * won.loss_b, 1)
    v = {u: ctx.t(u, "voltarget_costs.csv") for u in UNIV}
    base = {u: v[u][(v[u].h == 1) & (v[u].cost_bp == 10)].set_index(["model", "band"]) for u in UNIV}
    for u in UNIV:
        b = base[u].xs(0.0, level="band")
        N[f"turnover.{u}.sym"] = fmt_range(b.turnover_per_year[SYM], 0)
        N[f"sharpe.{u}.sym"] = fmt_range(b.sharpe_net[SYM], 2)
        N[f"sharpe.{u}.EWMA"] = fmt(b.sharpe_net["EWMA"], 2)
    for m in ("EWMA", "HEAVY"):
        N[f"turnover.{m}"] = fmt_range([base[u].turnover_per_year[(m, 0.0)] for u in UNIV], 0)
    be = base["etf"].xs(0.0, level="band").break_even_bp[SYM]
    N["breakeven.etf.max"] = fmt(be.max(), 1)
    gap = [base[u].sharpe_net[("EWMA", 0.2)] - base[u].sharpe_net[(m, 0.2)] for u in UNIV for m in SYM]
    N["band.gap"] = fmt_range(gap, 2)
    for u in UNIV:
        N[f"capped.{u}.max"] = fmt(100 * v[u].capped_share.max(), 1)
    longer = pd.concat([v[u][(v[u].h > 1) & (v[u].cost_bp == 10) & (v[u].band == 0)] for u in UNIV])
    N["costs.long.max"] = ceil_fmt(100 * longer.cost_per_year.max(), 1)
    var = {u: ctx.t(u, "var_t_fhs.csv") for u in UNIV}
    fhs = var["etf"][var["etf"].kind == "FHS"]
    N["var.fhs.etf.hit"] = fmt_range(100 * fhs.hit_rate, 1)
    N["var.fhs.etf.green"] = fmt_range(100 * fhs.green, 0)
    c = {u: ctx.t(u, "compute_cost.csv").set_index("model").ms_10_cpu for u in UNIV}
    N["time.GJR"] = fmt_range([c[u]["GJR"] / 1000 for u in UNIV], 0)


def group_discussion(ctx, N):
    """Discussion: losses when an aid is removed, distance from the anchor, gap one month ahead, parameter ratios."""
    cond = {u: ctx.t(u, "conditions_levels.csv").set_index("model").qlike_rel_ewma_in_range for u in UNIV}
    mlp = [float(ppd(cond[u][f"MLP-{c}"], cond[u]["MLP"])) for u in UNIV for c in ("RAW", "P50")]
    N["aids.MLP.min"], N["aids.MLP.max"] = fmt(min(mlp), 1), fmt(max(mlp), 1)
    N["aids.GRU.max"] = fmt(max(float(ppd(cond[u][f"GRU-{c}"], cond[u]["GRU"])) for u in UNIV
                                for c in ("RAW", "P50")), 0)
    N["aids.PENet.max"] = fmt(max(float(ppd(cond[u][f"PENet-{c}"], cond[u]["PENet"])) for u in UNIV
                                  for c in ("RAW", "P50")), 1)
    N["A1.MLP.loss"] = fmt_range([float(ppd(cond[u]["MLP-RAW"], cond[u]["MLP"])) for u in UNIV], 1)
    a = pd.concat([ctx.t(u, "anchor_distance.csv") for u in UNIV])
    nets, lin = a[a.model != "Linear"], a[a.model == "Linear"]
    N["anchor.sd.nets"] = fmt_range(nets.sd_ensemble, 2)
    N["anchor.sd.Linear"] = fmt_range(lin.sd_ensemble, 2)
    N["anchor.corr"] = fmt_range(nets.corr_linear, 2)
    N["anchor.sd.diff"] = fmt_range(nets.sd_minus_linear, 2)
    gap = []
    for u in UNIV:
        best = min(ctx.rel(u, 22, m) for m in CLASSICAL)
        gap += [100 * (ctx.rel(u, 22, m) - best) for m in SYM]
    N["overall.h22.gap"] = fmt_range(gap, 0)
    ratio = []
    for u in UNIV:
        c = ctx.t(u, "compute_cost.csv").set_index("model").params
        ratio += [c[COUNTERPART[m]] / c[m] for m in SYM]
    N["params.ratio"] = fmt(min(ratio), 0)
    N["params.ratio.max"] = fmt(max(ratio), 0)


def tuning(ctx, name, u="etf"):
    """A tuning log: one record per model and configuration."""
    lines = (ctx.root(u) / "tuning" / name).read_text(encoding="utf-8").splitlines()
    return pd.DataFrame([json.loads(x) for x in lines if x.strip()])


def group_models(ctx, N):
    """Data cross-check, effective sizes of the fixed pools, the selected hyper-parameters and their validation losses
    on the tuning fold."""
    cfg = TrainCfg()
    for n in (50, 500):
        N[f"pool.effective.{n}"] = fmt(effective_pool_size(pool_sizes(n, cfg.n_min, cfg.n_max, cfg.pool_seed)), 0)
    big = pd.concat([pd.read_csv(ctx.root(u) / "descriptives" / "data_crosscheck.csv") for u in UNIV]).big_ret_diff
    N["crosscheck.big.max"] = ceil_fmt(100 * big.max(), 1)
    best = json.loads((ctx.root("etf") / "tuning" / "best_hp.json").read_text())
    N["hp.MLP.hidden"] = " and ".join(str(x) for x in best["MLP"]["hidden"])
    N["hp.MLP.dropout"] = fmt(best["MLP"]["dropout"], 1)
    N["hp.MLP-sorted.dropout"] = fmt(best["MLP-sorted"]["dropout"], 1)
    N["hp.GRU.width"] = str(best["GRU"]["d_hidden"])
    N["hp.DeepSets.width"] = str(best["DeepSets"]["d"])
    N["hp.PENet.width"] = str(best["PENet"]["d"])
    N.count("hp.PENet.layers", best["PENet"]["n_layers"], "word")
    N["hp.SetTransformer.width"] = str(best["SetTransformer"]["d"])
    N.count("hp.SetTransformer.layers", best["SetTransformer"]["n_layers"], "word")
    N["hp.SetGRU.width"] = str(best["SetGRU"]["d"])
    N["hp.EQCov.width"] = str(best["EQCov"]["d"])
    N.count("hp.EQCov.layers", best["EQCov"]["n_layers"], "word")
    N["hp.EQCov.emb"] = str(best["EQCov"]["k_emb"])
    log = tuning(ctx, "tuning_log.jsonl")
    chosen = log[[hp == best[m] for m, hp in zip(log.model, log.hp)]].set_index("model").best_val
    nets = chosen[["MLP", "GRU"] + SYM]
    N["tuning.val.min"], N["tuning.val.max"] = fmt(nets.min(), 3), fmt(nets.max(), 3)
    srt = log[log.model == "MLP-sorted"]
    alt = srt[[hp == {**best["MLP-sorted"], "dropout": best["MLP"]["dropout"]} for hp in srt.hp]].best_val.item()
    N["tuning.MLP-sorted.gap"] = fmt(alt - chosen["MLP-sorted"], 4)
    ew = pd.read_csv(ctx.root("etf") / "tuning" / "ewma_validation.csv").iloc[0]
    N["tuning.val.EWMA"] = fmt(ew.qlike, 3)
    N["tuning.val.pairs"] = thousands(round(ew.pairs, -2))


def score(d):
    """'k/n': comparisons decided in favor of the first model out of those tested."""
    return f"{n_more(d)}/{len(d)}"


def group_outcomes(ctx, N):
    """Outcomes of every hypothesis and check (Table S1 of the supplement)."""
    def t(u, name):
        return ctx.t(u, name)

    for u in UNIV:
        hyp = t(u, "hypotheses.csv")
        N[f"S1.H1.{u}.h1"] = score(sel(hyp, hypothesis="H1", h=1, block="in-range"))
        N[f"S1.H1.{u}.long"] = same(score(sel(hyp, hypothesis="H1", h=h, block="in-range")) for h in (5, 22))
        N[f"S1.H2.{u}"] = score(sel(hyp, hypothesis="H2", block="in-range"))
        N[f"S1.H2norange.{u}"] = score(sel(t(u, "hypotheses_h2norange.csv"), hypothesis="H2", h=1, block="in-range"))
        cond = t(u, "hypotheses_conditions.csv")
        N[f"S1.A1.{u}"] = score(sel(cond, hypothesis="A1"))
        for pool in (50, 500):
            N[f"S1.A2.{u}.p{pool}"] = score(sel(cond, hypothesis="A2", block=f"in-range, pool {pool}"))
        N[f"S1.A3.{u}"] = score(sel(cond, hypothesis="A3"))
        r = t(u, "hypotheses_routes.csv")
        N[f"S1.A4.{u}.main"] = score(sel(r, hypothesis="A4", block="in-range, main design"))
        N[f"S1.A4.{u}.pools"] = score(sel(r, hypothesis="A4", block=["in-range, pool 50", "in-range, pool 500"]))
        N[f"S1.B1.{u}"] = score(sel(r, hypothesis="B1a"))
        N[f"S1.B2.{u}.main"] = score(sel(r, hypothesis="B2", block="in-range, main design"))
        N[f"S1.B2.{u}.raw"] = score(sel(r, hypothesis="B2", block="in-range, raw inputs"))
        N[f"S1.B2.{u}.pools"] = score(sel(r, hypothesis="B2", block=["in-range, pool 50", "in-range, pool 500"]))
        for h in (1, 5):
            N[f"S1.B3.{u}.h{h}"] = score(sel(r, hypothesis="B3", h=h))
        N[f"S1.A1pairs.{u}"] = score(sel(r, hypothesis="A1-pairs"))
        lin = t(u, "hypotheses_linear.csv")
        N[f"S1.C1.{u}"] = score(sel(lin, hypothesis="C1"))
        N[f"S1.C3.{u}.h1"] = score(sel(lin, hypothesis="C3", h=1))
        N[f"S1.C3.{u}.long"] = same(score(sel(lin, hypothesis="C3", h=h)) for h in (5, 22))
        N[f"S1.C2.{u}"] = score(sel(t(u, "hypotheses_raw.csv"), hypothesis="C2"))
        for g, name in (("G1a", "N"), ("G1b", "ls"), ("G1c", "unseen")):
            N[f"S1.G1.{u}.{name}"] = score(sel(hyp, hypothesis=g))
        N[f"S1.G2.{u}"] = score(sel(hyp, hypothesis="G2"))
        N[f"S1.RF.{u}.h1"] = score(sel(t(u, "hypotheses_RF.csv"), hypothesis="H1", h=1))
        search = t(u, "hypotheses_search.csv")
        N[f"S1.K4a.{u}"] = score(sel(search, hypothesis="K4a"))
        N[f"S1.K4b.{u}"] = score(sel(search, hypothesis="K4b"))
        N[f"S1.K14.{u}.h1"] = score(sel(search, hypothesis="K14a", h=1))
        N[f"S1.K7.{u}"] = same(score(sel(t(u, "hypotheses_checks.csv"), hypothesis="K7", h=h)) for h in (1, 5, 22))
        N[f"S1.K10.{u}"] = score(sel(t(u, "hypotheses_dropout.csv"), hypothesis="K10a"))
        N[f"S1.K12.{u}.h1"] = score(sel(t(u, "hypotheses_raw.csv"), hypothesis="K12-H1", h=1))
    for h in (1, 5):
        N[f"S1.B4.h{h}"] = score(sel(ctx.t("stocks54", "hypotheses_routes.csv"), hypothesis="B4", h=h))
    lin = ctx.t("stocks", "hypotheses_linear.csv")
    N["S1.K1.H1"] = score(sel(lin, hypothesis="K1-H1"))
    N["S1.K1.B3"] = score(sel(lin, hypothesis="K1-B3"))
    N["S1.K1.B4"] = score(sel(ctx.t("stocks54", "hypotheses_linear.csv"), hypothesis="K1-B4"))
    N["S1.P2.etf.h5"] = score(sel(ctx.t("etf", "hypotheses_P2.csv"), hypothesis="H1", h=5))
    N["S1.P2.stocks.h1"] = score(sel(ctx.t("stocks", "hypotheses_P2.csv"), hypothesis="H1", h=1))
    N["S1.K2.H2"] = str(sum(n_more(sel(ctx.t(u, f), hypothesis="H2", block="in-range")) for u in UNIV
                            for f in ("hypotheses_P2.csv", "hypotheses_RF.csv")))
    N["S1.K3"] = str(sum(n_more(sel(ctx.t(u, "hypotheses_search.csv"), hypothesis=["K3a", "K3b", "K3c"]))
                         for u in UNIV))
    N["S1.K14.rest"] = str(sum(n_more(sel(ctx.t(u, "hypotheses_search.csv"), hypothesis=["K14b", "K14c"]))
                               for u in UNIV))
    N["S1.K17.h1"] = score(sel(ctx.t("stocks", "hypotheses_sample.csv"), hypothesis="K17-H1", h=1))
    noasset = [100 * (ctx.lev(u, h, "Linear-noasset") - ctx.lev(u, h, "Linear")) for u in UNIV for h in (1, 5, 22)]
    N["S1.K6.max"] = fmt(max(noasset), 0)
    # protocols change H1 by at most this many pairs (main text)
    change = []
    for f in ("hypotheses_P2.csv", "hypotheses_RF.csv"):
        for u in UNIV:
            alt = sel(ctx.t(u, f), hypothesis="H1")
            for h in sorted(set(alt.h)):
                main = sel(ctx.t(u, "hypotheses.csv"), hypothesis="H1", h=h, block="in-range")
                change.append(abs(n_more(sel(alt, h=h)) - n_more(main)))
    N.count("protocols.H1.change", max(change), "word")


def wide_logs(ctx, u):
    return {h: tuning(ctx, name, u) for h, name in ((5, "tuning_log_wide.jsonl"), (1, "tuning_log_wide_h1.jsonl"),
                                                     (22, "tuning_log_wide_h22.jsonl"))}


def group_supplement(ctx, N):
    """Numbers quoted in the prose of the supplement."""
    s = ctx.t("etf", "ewc_size.csv")
    T = s.groupby("h")["T"].first()
    N["targets.h1"] = thousands(T[1])
    N["targets.h5.weeks"] = fmt(T[5] / 5, 0)
    boot = s[s.process.str.startswith("bootstrap")].set_index("h")
    N["size.boot.h5"] = fmt_range(100 * boot.loc[5, ["size_main", "size_nw"]], 0)
    g = ctx.t("etf", "global_multiplicity.csv")
    bh = g[(g.part == "main") & (g.family == "H1: symmetric vs counterpart, $h=1$") & (g.universe == "Stocks")]
    N.count("global.bh.H1.stocks.h1", int((bh.p_global_bh < 0.05).sum()), "word")
    ex = sel(ctx.t("stocks", "hypotheses_excl_year.csv"), hypothesis="H1", h=1)
    N.count("excl.H1.stocks.h1", same(n_more(b) for _, b in ex.groupby("block")), "word")
    spa = ctx.t("etf", "spa.csv")
    fwd = spa[spa.direction.str.startswith("networks") & (spa.h == 1)]
    N.count("spa.etf.h1", int((fwd.p_consistent < 0.05).sum()), "word")
    N.count("spa.etf.h5", int(N["spa.etf.h5"]), "word")
    N.count("spa.stocks.h5", int(N["spa.stocks.h5"]), "word")
    sg = sel(ctx.t("stocks", "seed_signs.csv"), h=1)
    N["seeds.stocks.h1.decided"] = fmt_range(100 * sg.share_decided, 0)
    pr = {u: ctx.t(u, "protocols.csv") for u in UNIV}
    pB = pd.concat([pr[u].B - pr[u]["main"] for u in UNIV]).abs()
    N["protocol.B.max"] = fmt(100 * pB.max(), 1)
    for h in (1, 22):
        rf = pd.concat([(pr[u].refit - pr[u]["main"])[pr[u].h == h] for u in UNIV]).abs()
        N[f"protocol.RF.h{h}.max"] = fmt(100 * rf.max(), 1)
    N.count("protocol.B.etf.h5", n_more(sel(ctx.t("etf", "hypotheses_P2.csv"), hypothesis="H1", h=5)), "none")
    N.count("protocol.B.stocks.h1", n_more(sel(ctx.t("stocks", "hypotheses_P2.csv"), hypothesis="H1", h=1)), "word")
    for u in UNIV:
        N.count(f"protocol.RF.{u}.h1", n_more(sel(ctx.t(u, "hypotheses_RF.csv"), hypothesis="H1", h=1)), "word")
    ys = {u: ctx.t(u, "yearly_summary.csv") for u in UNIV}
    pairs = [sel(ys[u], h=h, model=m).years_model_better.item() for u in UNIV for h in (1, 5)
             for m in ("PENet", "SetGRU") if (u, h, m) != ("etf", 5, "PENet")]
    N.count("yearly.pairs.min", min(pairs), "word")
    N.count("yearly.pairs.max", max(pairs), "word")
    N.count("yearly.PENet.etf.h5", sel(ys["etf"], h=5, model="PENet").years_model_better.item(), "word")
    N.count("yearly.Linear.HEAVY.h22", same(sel(ys[u], h=22, model="Linear", benchmark="HEAVY")
                                            .years_model_better.item()
                                            for u in UNIV), "word")
    for u in UNIV:
        best = ys[u][(ys[u].h == 22) & (ys[u].model == "Linear") & (ys[u].benchmark != "HEAVY")]
        N.count(f"yearly.Linear.best.{u}", best.years_model_better.item(), "word")
    # K3 and K14: the broader search
    imp, changed, gap1, gap22 = [], 0, [], []
    for u in UNIV:
        w = wide_logs(ctx, u)
        for m, x in w[5].groupby("model"):
            v0 = x[x.config == 0].val.item()
            imp.append(100 * (v0 - x.val.min()) / v0)
        sel5 = w[5].loc[w[5].groupby("model").val.idxmin()].set_index("model").config
        for h, gap in ((1, gap1), (22, gap22)):
            for m, x in w[h].groupby("model"):
                best = x.loc[x.val.idxmin()]
                if best.config != sel5[m]:
                    changed += 1
                    gap.append(100 * (x[x.config == sel5[m]].val.item() / best.val - 1))
    N["K3.val.gain"] = fmt_range(imp, 1)
    N["K14.changed"] = str(changed)
    N["K14.n"] = str(sum(len(set(wide_logs(ctx, u)[h].model)) for u in UNIV for h in (1, 22)))
    N["K14.h1.gap.max"] = fmt(max(gap1), 1)
    N["K14.h22.gap"] = fmt_range(gap22, 1)
    N["K14.h22.gap.max"] = fmt(max(gap22), 1)
    tc = pd.read_csv(ctx.root("etf") / "tuning" / "tuning_check.csv")
    N["tuning.same"], N["tuning.n"] = str(int(tc.same.sum())), str(len(tc))
    gaps = tc.gap_pct.sort_values()
    N["tuning.gap.rest"], N["tuning.gap.max"] = fmt(gaps.iloc[-2], 2), fmt(gaps.iloc[-1], 1)
    for u in UNIV:
        N[f"K4.{u}.idsort"] = fmt(ctx.lev(u, 5, "MLP-idsort-RAW"), 3)
        st = ctx.t(u, "sorted_ties.csv")
        st = st.set_index(st.columns[0])
        N[f"K5.{u}.median"] = fmt(100 * math.expm1(st.loc["mean", "median"]), 0)
    k7 = {u: sel(ctx.t(u, "hypotheses_checks.csv"), hypothesis="K7", h=1).diff_pp for u in UNIV}
    N["K7.etf.h1"] = fmt_range(-k7["etf"], 1)
    N["K7.stocks.h1"] = fmt_range(-k7["stocks"], 1)
    mv = pd.concat([ctx.t(u, "minvar_check_summary.csv") for u in UNIV])
    N["K9.change.max"] = ceil_fmt(mv.change_pp.abs().max(), 2)
    etf = ctx.t("etf", "minvar_check_summary.csv").set_index("model").vol_best.drop("LW")
    N["K9.etf.spread"] = ceil_fmt(etf.max() - etf.min(), 2)
    for u in UNIV:
        eq = ctx.t(u, "minvar_check_summary.csv").set_index("model").change_pp["EQCov"]
        N[f"K11.{u}"] = signed(eq, 3) if u == "stocks" else fmt(eq, 3)
    d = ctx.t("stocks", "hypotheses_dropout.csv")
    N.count("K10.stocks.decided", n_more(sel(d, hypothesis="K10a")), "word")
    N.count("K10.stocks.n", len(sel(d, hypothesis="K10a")), "word")
    for u, k in (("stocks", "K17"), ("etf", "K18")):
        x = sel(ctx.t(u, "hypotheses_sample.csv"), hypothesis=f"{k}-H1")
        N[f"{k}.n"] = thousands(same(x.n_portfolios))
        if u == "stocks":
            N[f"{k}.n.in"] = thousands(same(x.n_in_range))
    cond = {u: ctx.t(u, "conditions_levels.csv").set_index("model").qlike_rel_ewma_in_range for u in UNIV}
    raw = {u: [100 * (cond[u][f"{m}-RAW"] - cond[u][m]) for m in ("DeepSets", "PENet", "SetTransformer", "SetGRU")]
           + [100 * (ctx.lev(u, 5, "DeepSetsP-RAW") - ctx.lev(u, 5, "DeepSetsP"))] for u in UNIV}
    N["C2.etf.sym.loss.max"] = fmt(max(raw["etf"]), 1)
    N["C2.stocks.sym.loss"] = fmt_range([x for x in raw["stocks"] if x > 0], 1)
    N.count("C2.etf.decided", n_more(sel(ctx.t("etf", "hypotheses_raw.csv"), hypothesis="C2")), "Word")
    # early stops one week ahead in the ETF universe: the test years in which EQ-Cov keeps epoch 1 or 2 (seed 0)
    lc = ctx.t("etf", "learning_curves.csv")
    lc = lc[lc.model == "EQCov"]
    kept = lc.loc[lc.groupby("year").rel_val.idxmin()]
    years = sorted(int(y) for y in kept[kept.epoch <= 2].year)
    N["early.years"] = " and ".join(str(y) for y in years)
    N["early.val.years"] = " and ".join(str(y - 1) for y in years)
    diag = ctx.t("etf", "eqcov_diagnostics_h5.csv")
    diag = diag[diag.date.str[:4].astype(int).isin(years)]
    N["early.EQCov.pi"] = fmt(100 * diag.pi_ewma.mean(), 0)
    yl = ctx.t("etf", "yearly_levels.csv")
    yl = yl[(yl.h == 5) & (yl.model == "EQCov") & yl.year.isin(years)]
    N["early.EQCov.loss"] = fmt(100 * (1 - yl.qlike_rel_ewma.mean()), 0)
    # volatility targeting with costs
    v = {u: ctx.t(u, "voltarget_costs.csv") for u in UNIV}
    base = {u: v[u][(v[u].h == 1) & (v[u].cost_bp == 10) & (v[u].band == 0)].set_index("model") for u in UNIV}
    for u in UNIV:
        lo, hi = fmt_range(base[u].turnover_per_year[SYM], 0).split("--")
        N[f"turnover.{u}.sym.lo"], N[f"turnover.{u}.sym.hi"] = lo, hi
    for m in ("EWMA", "HEAVY"):
        lo, hi = N[f"turnover.{m}"].split("--")
        N[f"turnover.{m}.lo"], N[f"turnover.{m}.hi"] = lo, hi
    # value-at-risk
    g = pd.concat([ctx.t(u, "var_h1.csv") for u in UNIV])
    g = g[g.alpha == 0.01]
    N["var.gauss.hit.lo"], N["var.gauss.hit.hi"] = fmt(100 * g.hit_rate.min(), 1), fmt(100 * g.hit_rate.max(), 1)
    N["var.gauss.uc"] = fmt_range(100 * g.rej_uc, 0)
    f = pd.concat([ctx.t(u, "var_t_fhs.csv") for u in UNIV])
    for kind in ("t", "FHS"):
        x = f[f.kind == kind].hit_rate
        N[f"var.{kind}.hit.lo"], N[f"var.{kind}.hit.hi"] = fmt(100 * x.min(), 1), fmt(100 * x.max(), 1)
    fhs = f[f.kind == "FHS"]
    N["var.fhs.green"] = fmt_range(100 * fhs.green, 0)
    N["var.fhs.red.max"] = fmt(100 * fhs.red.max(), 1)
    N["var.es.max"] = fmt(100 * f.z2_reject_share.max(), 1)


GROUPS = [group_h1, group_overall, group_rq1, group_rq2, group_rq3, group_tests, group_other, group_econ,
          group_discussion, group_models, group_outcomes, group_supplement]


def build(ctx=None, groups=None):
    N = Numbers()
    for g in groups or GROUPS:
        g(ctx or Ctx(), N)
    return N


def main(argv=None, ctx=None, groups=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    values = build(ctx, groups)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(values), encoding="utf-8", newline="\n")
    print(f"{out}: {len(values)} numbers")


if __name__ == "__main__":
    main()
