"""Numbers quoted in the prose of the article, computed from the result tables of results*/ and written as LaTeX macros
to paper/numbers.tex.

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
# the classical models of the article; RANGE_BASED use the range-based variances
CLASSICAL = ["EWMA", "HAR", "LogHAR-X", "HEAVY", "GARCH", "GJR", "DCC", "DCCNL"]
RANGE_BASED = ["LogHAR-X", "HEAVY"]
# names of the models in the text where they differ from the names in the result tables
DISPLAY = {"GJR": "GJR-GARCH", "DCCNL": "DCC-NL", "DeepSets": "Deep Sets", "PENet": "PE-Net",
           "SetTransformer": "the Set Transformer", "SetGRU": "Set-GRU", "EQCov": "EQ-Cov"}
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


def fmt_sig(x, k):
    """x rounded to k significant digits, with thousands separators (163.4 -> "160" for k = 2)."""
    v = float(f"{float(x):.{k}g}")
    d = max(0, k - 1 - math.floor(math.log10(abs(v)))) if v else 0
    return f"{v:,.{d}f}"


def r3(x):
    """A loss ratio as printed (three decimals)."""
    return float(fmt(x, 3))


def ppd(a, b, absolute=False):
    """Difference a - b of two loss ratios in pp, from the ratios as printed with three decimals."""
    v = (r3(a) - r3(b)) * 100
    return fmt(abs(v) if absolute else v, 1)


def raw_loss(ctx, u, model, variant):
    """Loss of a variant against the model of the main design (h=5) in pp, from the loss ratios as printed."""
    return float(ppd(ctx.lev(u, 5, variant), ctx.lev(u, 5, model)))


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


def model_list(models, conj="and"):
    """The distinct models in order of first appearance, by their names in the text: 'A', 'A and B', 'A, B and C'."""
    names = [display(m) for m in dict.fromkeys(models)]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + f" {conj} " + names[-1]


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

    def share(self, key, n, total):
        """A count out of a total in words (key.of): 'all eight' when every case counts, else 'seven of the eight'."""
        if not 0 <= n <= total:
            raise ValueError(f"{key}: {n} out of {total}")
        self[f"{key}.of"] = f"all {word(total)}" if n == total else f"{'none' if n == 0 else word(n)} of the {word(total)}"


HEADER = r"""% Numbers quoted in the text of the article.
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


def holm_rejections(p, alpha=0.05):
    """Number of hypotheses rejected at level alpha by the Holm step-down procedure over the p-values p."""
    n = 0
    for rank, x in enumerate(sorted(p)):
        if x * (len(p) - rank) >= alpha:
            break
        n += 1
    return n


def n_more(d):
    return int((d.verdict == MORE).sum())


# groups: each adds the numbers of one part of the text ----------------------------------------------------------------
def group_sample(ctx, N):
    """Length of the common sample and forecast origins per test year (2026 incomplete), the same in both universes."""
    N["sample.days"] = thousands(same(pd.read_csv(ctx.root(u) / "descriptives" / "sample.csv").n_days.item()
                                      for u in UNIV))
    o = {u: pd.read_csv(ctx.root(u) / "descriptives" / "origins_per_year.csv") for u in UNIV}
    last = o["etf"].year.max()
    N["origins.year"] = same(fmt_range(o[u][o[u].year < last].n, 0) for u in UNIV)
    for h in (1, 5, 22):
        N[f"origins.last.h{h}"] = same(str(sel(o[u], h=h, year=last).n.item()) for u in UNIV)


def group_counterpart(ctx, N):
    """Symmetric networks against their counterparts in the main design: decided pairs and differences, stocks, h=1."""
    d = sel(ctx.t("stocks", "hypotheses.csv"), hypothesis="H1", h=1, block="in-range")
    N.count("cp.stocks.h1.decided", n_more(d), "word")
    N["cp.stocks.h1.models"] = model_list(d[d.verdict == MORE].model)
    N["cp.stocks.h1.gap"] = fmt_range([float(ppd(ctx.rel("stocks", 1, COUNTERPART[m]), ctx.rel("stocks", 1, m)))
                                       for m in SYM], 1)
    gaps = [100 * (ctx.rel("stocks", 1, COUNTERPART[m]) - ctx.rel("stocks", 1, m)) for m in SYM]
    N["cp.stocks.h1.gap.bound"] = ceil_fmt(max(gaps) + 1e-9, 0)


def group_overall(ctx, N):
    """Overall accuracy: loss ratios of the main table, the best classical models and the comparisons with them."""
    quoted = {"etf": {1: ["LogHAR-X"], 5: ["HEAVY", "EQCov", "MLP"], 22: ["Linear"]},
              "stocks": {1: ["LogHAR-X"], 5: ["SetTransformerPos", "Linear"], 22: ["Linear"]}}
    N.count("classical.n", len(CLASSICAL), "word")
    N["best.h1"] = display(same(best_classical(ctx, u, 1) for u in UNIV))
    norange = [m for m in CLASSICAL if m not in RANGE_BASED]
    N["best.norange.h1"] = display(same(min(norange, key=lambda m: ctx.rel(u, 1, m)) for u in UNIV))
    for u in UNIV:
        N[f"best.{u}.h22"] = display(best_classical(ctx, u, 22))
        for h in (1, 22):
            N[f"best.{u}.h{h}.loss"] = fmt(ctx.rel(u, h, best_classical(ctx, u, h)), 3)
        N[f"best.norange.{u}.h1.loss"] = fmt(min(ctx.rel(u, 1, m) for m in norange), 3)
        for h, models in quoted[u].items():
            for m in models:
                N[f"loss.{u}.h{h}.{m}"] = fmt(ctx.rel(u, h, m), 3)
        N[f"overall.{u}.h1.sym"] = fmt_range([ctx.rel(u, 1, m) for m in SYM], 3)
        best = min(ctx.rel(u, 22, m) for m in CLASSICAL)
        N[f"overall.{u}.h22.gap"] = fmt_range([100 * (ctx.rel(u, 22, m) - best) for m in SYM], 1)
    best1 = {u: ctx.rel(u, 1, best_classical(ctx, u, 1)) for u in UNIV}
    N["margin.gain.h1"] = fmt_range([float(ppd(1.0, best1[u])) for u in UNIV], 1)
    N["margin.gap.h1"] = fmt_range([float(ppd(min(ctx.rel(u, 1, m) for m in norange), best1[u])) for u in UNIV], 1)
    gain = [float(ppd(1.0, best1[u])) for u in UNIV]
    if min(gain) <= 4:
        raise ValueError("the text states that the 2 pp margin is less than half of the gain of the best classical model")
    N["overall.stocks.h5.sym"] = fmt_range([ctx.rel("stocks", 5, m) for m in SYM], 3)
    fam = {f: [sel(ctx.t(u, "hypotheses.csv"), hypothesis=f, block="in-range") for u in UNIV] for f in ("H1", "H2")}
    best_tests = pd.concat(fam["H2"])
    if n_more(best_tests):
        raise ValueError("the text states that no comparison with the best classical model is decided")
    N.count("best.n", len(best_tests), "word")
    N.count("family.main.n", same(sum(len(d) for d in fam[f]) for f in fam), "word")
    # squared error: Linear against every network, by horizon and universe
    nets = SYM + ["MLP", "MLP-sorted", "GRU", "SetTransformerPos"]
    wins = 0
    for u in UNIV:
        for h in (1, 5, 22):
            d = ctx.t(u, f"losses_h{h}.csv")
            mse = d[d.block == "in-range"].set_index("model").mse
            wins += int(all(mse["Linear"] < mse[m] for m in nets))
    N.share("mse.Linear.cases", wins, 2 * 3)


def perm_pct(ctx, u, h, model, col):
    """Range of the log-variance forecasts over orderings as the excess of the largest forecast over the smallest, %."""
    d = ctx.t(u, f"perm_h{h}.csv")
    return 100 * math.expm1(d[d.model == model][col].item())


def group_rq1(ctx, N):
    """Architecture against learned symmetry: permutation consistency, parameters, long-short portfolios, raw inputs,
    fixed pools and the Set Transformer with positions."""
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
        N[f"rawpairs.{u}.main.loss"] = fmt(ctx.lev(u, 5, "DeepSetsP"), 3)
    ls = {u: sel(ctx.t(u, "hypotheses.csv"), hypothesis="G1b") for u in UNIV}
    N.count("longshort.n", same(len(ls[u]) for u in UNIV), "word")
    N.count("longshort.etf.decided", n_more(ls["etf"]), "none")
    N.count("longshort.stocks.decided", n_more(ls["stocks"]), "word")
    N["longshort.stocks.models"] = model_list(ls["stocks"][ls["stocks"].verdict == MORE].model)
    cond = {u: ctx.t(u, "conditions_levels.csv").set_index("model").qlike_rel_ewma_in_range for u in UNIV}
    # raw inputs
    for u in UNIV:
        N[f"raw.{u}.MLP.loss"] = ppd(cond[u]["MLP-RAW"], cond[u]["MLP"])
        N[f"raw.{u}.GRU.loss"] = ppd(cond[u]["GRU-RAW"], cond[u]["GRU"])
        a1 = sel(ctx.t(u, "hypotheses_conditions.csv"), hypothesis="A1")
        N.share(f"raw.{u}.decided", n_more(a1), len(a1))
        N[f"rawpairs.{u}.loss"] = fmt(cond[u]["DeepSetsP-RAW"], 3)
    if not cond["etf"]["DeepSetsP-RAW"] < ctx.lev("etf", 5, "DeepSetsP"):
        raise ValueError("the text states that for the funds Deep Sets with the weight-averaged correlations has a lower "
                         "loss with raw inputs than in the main design")
    N["raw.MLP.share"] = fmt_range([float(ppd(cond[u]["MLP-RAW"], cond[u]["MLP"])) / (100 - 100 * r3(cond[u]["MLP"]))
                                    * 100 for u in UNIV], 0)
    N["raw.PENet.loss.max"] = fmt(max(float(ppd(cond[u]["PENet-RAW"], cond[u]["PENet"])) for u in UNIV), 1)
    # fixed pools
    N["pool.MLP.loss"] = fmt_range([float(ppd(cond[u]["MLP-P50"], cond[u]["MLP"])) for u in UNIV], 1)
    for u in UNIV:
        d = ctx.t(u, "hypotheses_conditions.csv")
        for pool in (50, 500):
            N.count(f"pool.{u}.p{pool}.decided", n_more(sel(d, hypothesis="A2", block=f"in-range, pool {pool}")),
                    "none" if u == "etf" else "word")
    N["pool.etf.MLP.p500"] = fmt(cond["etf"]["MLP-P500"], 3)
    # the Set Transformer with positions
    diffs = [100 * (r3(ctx.lev(u, h, "SetTransformer")) - r3(ctx.lev(u, h, "SetTransformerPos")))
             for u in UNIV for h in (1, 5, 22)]
    N["pos.main.gap.min"], N["pos.main.gap.max"] = fmt(min(diffs), 1), fmt(max(diffs), 1)
    for u in UNIV:
        N[f"pos.{u}.p50.pos"] = fmt(ctx.lev(u, 5, "SetTransformerPos-P50"), 3)
        N[f"pos.{u}.p50.sym"] = fmt(ctx.lev(u, 5, "SetTransformer-P50"), 3)


def group_rq2(ctx, N):
    """Simpler routes to invariance: shuffling the pool, sorting by weight or by asset index, averaging over
    orderings."""
    for u in UNIV:
        N[f"shuffle.{u}.MLP.fixed"] = fmt(ctx.lev(u, 5, "MLP-P50"), 3)
        N[f"shuffle.{u}.MLP.shuffled"] = fmt(ctx.lev(u, 5, "MLP-P50s"), 3)
    b1 = sel(ctx.t("stocks", "hypotheses_routes.csv"), hypothesis="B1a")
    N["shuffle.stocks.gap"] = fmt_range([100 * (ctx.lev("stocks", 5, b) - ctx.lev("stocks", 5, m))
                                         for m, b in zip(b1.model, b1.benchmark)], 1)
    main = {u: sel(ctx.t(u, "hypotheses_routes.csv"), hypothesis="B2", block="in-range, main design") for u in UNIV}
    N.count("sort.main.decided", same(n_more(main[u]) for u in UNIV), "none")
    N.count("sort.main.n", same(len(main[u]) for u in UNIV), "word")
    for u in UNIV:
        for m in ("MLP-sorted-RAW", "MLP-RAW", "MLP-sorted-P50", "MLP-P50"):
            N[f"sort.{u}.{m}"] = fmt(ctx.lev(u, 5, m), 3)
        N[f"sort.{u}.idsort"] = fmt(ctx.lev(u, 5, "MLP-idsort-RAW"), 3)
    b2 = sel(ctx.t("stocks", "hypotheses_routes.csv"), hypothesis="B2", block="in-range, pool 50")
    N["sort.stocks.p50.gap"] = fmt_range([100 * (ctx.lev("stocks", 5, b) - ctx.lev("stocks", 5, m))
                                          for m, b in zip(b2.model, b2.benchmark)], 1)
    tta = [100 * abs(ctx.lev(u, h, m + "-TTA") - ctx.lev(u, h, m))
           for u in UNIV for h in (1, 5) for m in ("MLP", "GRU")]
    N["avg.change.max"] = fmt(max(tta), 1)
    b3 = {u: sel(ctx.t(u, "hypotheses_routes.csv"), hypothesis="B3") for u in UNIV}
    N.count("avg.stocks.decided", n_more(b3["stocks"]), "word")
    N.count("avg.stocks.n", len(b3["stocks"]), "word")
    N.count("avg.etf.decided", n_more(b3["etf"]), "none")


def group_information(ctx, N):
    """Every model of the main design against its raw-input version (h=5): comparisons decided in favor of the main
    design, overall and for the MLP, the GRU and Linear, and the losses with raw inputs (raw minus main, from the loss
    ratios as printed) in pp, over the decided comparisons of those models and over PE-Net, the Set Transformer and
    Set-GRU; XX until the tests exist."""
    keys = ["info.decided.of", "info.unc.decided.of", "info.unc.gap", "info.sym.max"]
    if not all((ctx.root(u) / "main" / "tables" / "hypotheses_information.csv").exists() for u in UNIV):
        print("hypotheses_information.csv missing: run scripts/65_information_tests.py", file=sys.stderr)
        for k in keys:
            N[k] = "XX"
        return
    unconstrained, symmetric = ("MLP", "GRU", "Linear"), ("PENet", "SetTransformer", "SetGRU")
    rows = []
    for u in UNIV:
        d = sel(ctx.t(u, "hypotheses_information.csv"), hypothesis="information")
        rows.append(d.assign(loss_pp=[raw_loss(ctx, u, m, b) for m, b in zip(d.model, d.benchmark)]))
    d = pd.concat(rows)
    unc, sym = d[d.model.isin(unconstrained)], d[d.model.isin(symmetric)]
    if len(unc) != len(unconstrained) * len(UNIV):
        raise ValueError("the text counts the comparisons of the MLP, the GRU and Linear in both universes")
    if 2 * n_more(d) > len(d) or (d.verdict == "less accurate").any() or n_more(sym):
        raise ValueError("the text describes the losses with raw inputs as decided in a minority of the comparisons, "
                         "none in favor of raw inputs and none for PE-Net, the Set Transformer or Set-GRU")
    N.share("info.decided", n_more(d), len(d))
    N.share("info.unc.decided", n_more(unc), len(unc))
    N["info.unc.gap"] = fmt_range(list(unc[unc.verdict == MORE].loss_pp), 1)
    N["info.sym.max"] = fmt(sym.loss_pp.max(), 1)


def signed_range(values, d):
    """'lo to hi' with d decimals, negative ends in math mode; one value when both ends print alike."""
    ends = [fmt(v, d) for v in (min(values), max(values))]
    ends = [f"${e}$" if e.startswith("-") else e for e in ends]
    return ends[0] if ends[0] == ends[1] else f"{ends[0]} to {ends[1]}"


def group_cutoff(ctx, N):
    """Classical models estimated on the data up to the end of Y-2: comparisons of the networks of the main design with
    the best classical model decided for a network at h=1 and h=5, and the change of the loss of the best classical
    model (Y-2 minus Y-1, in pp of the EWMA loss from the unrounded ratios): its largest absolute value at h=1 and h=5
    and its range at h=22; XX until the results exist."""
    keys = ["cutoff.decided.none", "cutoff.best.change.h15", "cutoff.best.change.h22"]
    files = ("hypotheses_cutoff.csv", "cutoff_levels.csv")
    if not all((ctx.root(u) / "main" / "tables" / f).exists() for u in UNIV for f in files):
        print("hypotheses_cutoff.csv missing: run scripts/66_equal_cutoff.py", file=sys.stderr)
        for k in keys:
            N[k] = "XX"
        return
    d = pd.concat([ctx.t(u, "hypotheses_cutoff.csv") for u in UNIV])
    if n_more(d):
        raise ValueError("the text states that the comparisons with the best classical model are unchanged under the "
                         "equal cutoff: no comparison decided for a network at any horizon")
    N.count("cutoff.decided", n_more(d[d.h.isin((1, 5))]), "none")
    change = {}
    for u in UNIV:
        lev = ctx.t(u, "cutoff_levels.csv").set_index(["h", "cutoff"]).qlike_rel_ewma
        for h in sorted(set(lev.index.get_level_values(0))):
            change.setdefault(h, []).append(100 * (lev[h, "Y-2"] - lev[h, "Y-1"]))
    N["cutoff.best.change.h15"] = fmt(max(abs(v) for h in (1, 5) for v in change[h]), 2)
    N["cutoff.best.change.h22"] = signed_range(change[22], 1)


def group_robust(ctx, N):
    """Robustness of the one-day advantage for the stocks: 54 stocks, ten seeds, another test, tuning and sample."""
    b4 = sel(ctx.t("stocks54", "hypotheses_routes.csv"), hypothesis="B4")
    N.count("stocks54.decided", n_more(b4), "word")
    N.count("stocks54.n", len(b4), "word")
    N.count("stocks54.tenseeds.decided", n_more(sel(ctx.t("stocks54", "hypotheses_linear.csv"), hypothesis="K1-B4",
                                                    h=1)), "word")
    N.count("tenseeds.decided", n_more(sel(ctx.t("stocks", "hypotheses_linear.csv"), hypothesis="K1-H1", h=1)), "word")
    N.count("nw.stocks.h1.decided", n_more(sel(ctx.t("stocks", "hypotheses_raw.csv"), hypothesis="K12-H1", h=1)),
            "word")
    search = ctx.t("stocks", "hypotheses_search.csv")
    N.count("search.h5.stocks.h1.decided", n_more(sel(search, hypothesis="K3a", h=1)), "none")
    N.count("search.h1.stocks.h1.decided", n_more(sel(search, hypothesis="K14a", h=1)), "word")
    against = {}
    for u in UNIV:
        d = sel(ctx.t(u, "hypotheses_search.csv"), hypothesis=["K3b", "K14b"], h=1)
        against[u] = {hy: sorted(m.rsplit("-", 1)[0] for m in g[g.verdict == "less accurate"].model)
                      for hy, g in d.groupby("hypothesis")}
    if any(against["etf"].values()) or not all(against["stocks"].values()):
        raise ValueError("the text states that only in the stock universe Linear is more accurate than a network in the "
                         "broader searches")
    N["search.lin.stocks.h1.against"] = model_list(same(tuple(v) for v in against["stocks"].values()))
    N.count("topdecile.h1.decided", n_more(sel(ctx.t("stocks", "hypotheses_sample.csv"), hypothesis="K17-H1", h=1)),
            "word")
    # the broader search: validation loss of the settings selected for the horizon against those selected at h=5
    gap = []
    for u in UNIV:
        w = wide_logs(ctx, u)
        sel5 = w[5].loc[w[5].groupby("model").val.idxmin()].set_index("model").config
        for m, x in w[22].groupby("model"):
            best = x.loc[x.val.idxmin()]
            if best.config != sel5[m]:
                gap.append(100 * (x[x.config == sel5[m]].val.item() / best.val - 1))
    N["search.val.gap.max"] = fmt(max(gap), 1)
    sd = pd.concat([ctx.t(u, "seed_sd.csv") for u in UNIV])
    sd = sd.assign(r=100 * sd.sd_loss / sd.mean_loss)
    N["seeds.h1.max"] = ceil_fmt(sd[sd.h == 1].r.max(), 1)
    N["seeds.h5.max"] = ceil_fmt(sd[sd.h == 5].r.max() + 1e-9, 0)


def group_linear(ctx, N):
    """The invariant linear model: equivalence, raw inputs and the feature ablation."""
    eq = {u: ctx.t(u, "equivalence.csv") for u in UNIV}
    N.count("equiv.h1.2pp", same(int(sel(eq[u], family="C1", h=1).equivalent_2pp.sum()) for u in UNIV), "word")
    for u in UNIV:
        N.count(f"equiv.{u}.h1.1pp", int(sel(eq[u], family="C1", h=1).equivalent_1pp.sum()), "word")
    N.count("equiv.h5.2pp", sum(int(sel(eq[u], family="C1", h=5).equivalent_2pp.sum()) for u in UNIV), "word")
    # the Set Transformer against its version with positions, per design
    pos = pd.concat([sel(eq[u], family="A4").assign(u=u) for u in UNIV])
    main = pos[pos.block == "in-range, main design"]
    pools = pos[pos.block != "in-range, main design"]
    N.share("equiv.pos.main.1pp", int(main[main.h < 22].equivalent_1pp.sum()), int((main.h < 22).sum()))
    N.share("equiv.pos.pools.2pp", int(pools.equivalent_2pp.sum()), len(pools))
    N.share("equiv.pos.etf.pools.2pp", int(pools[pools.u == "etf"].equivalent_2pp.sum()), int((pools.u == "etf").sum()))
    a4 = pd.concat([sel(ctx.t(u, "hypotheses_routes.csv"), hypothesis="A4") for u in UNIV])
    if (a4.verdict != "indistinguishable").any():
        raise ValueError("the text states that the Set Transformer and its version with positions are not significantly "
                         "different in any design")

    N["lin.etf.h1.gap"] = fmt_range(-sel(eq["etf"], family="C1", h=1).mean_diff_pp, 1)

    for u in UNIV:
        N[f"lin.{u}.h22.sym"] = fmt_range([ctx.rel(u, 22, m) for m in SYM], 3)
        N[f"rawlin.{u}.Linear.loss"] = fmt(raw_loss(ctx, u, "Linear", "Linear-RAW"), 1)
        c2 = sel(ctx.t(u, "hypotheses_raw.csv"), hypothesis="C2")
        N.share(f"rawlin.{u}.decided", n_more(c2), len(c2))
    c2 = sel(ctx.t("etf", "hypotheses_raw.csv"), hypothesis="C2")
    N["rawlin.etf.gap"] = fmt_range([100 * (ctx.lev("etf", 5, b) - ctx.lev("etf", 5, m))
                                     for m, b in zip(c2.model, c2.benchmark)], 1)
    feat = {g: [100 * (ctx.lev(u, h, f"Linear-{g}") - ctx.lev(u, h, "Linear")) for u in UNIV for h in (1, 5, 22)]
            for g in ("noasset", "noeuler", "nopairs", "noport", "portonly")}
    N["feat.noasset"] = fmt_range(feat["noasset"], 1)
    N["feat.portonly"] = fmt_range(feat["portonly"], 1)
    other = feat["nopairs"] + feat["noport"] + feat["noeuler"][:2] + feat["noeuler"][3:]  # without Euler, funds, h=22
    N["feat.other.max"] = fmt(max(other), 1)
    N["feat.noeuler.etf.h22"] = fmt(feat["noeuler"][2], 1)
    N.count("feat.n", sum(len(sel(ctx.t(u, "hypotheses_checks.csv"), hypothesis="K6")) for u in UNIV), "word")


def kurtosis_h22(ctx, u):
    """Median over the pairs of universe u of the excess kurtosis of the daily loss differentials one month ahead, to two
    significant digits (XX until the differentials are evaluated)."""
    f = ctx.root(u) / "main" / "tables" / "differential_kurtosis.csv"
    if not f.exists():
        return "XX"
    d = pd.read_csv(f)
    return fmt_sig(d[d.h == 22]["kurtosis"].median(), 2)


def comparison_kind(family):
    """The kind of a comparison in the multiplicity and precision tables: counterpart, best classical or Linear in the
    main design, or None."""
    for kind, starts in (("cp", "Symmetric vs counterpart, $h="), ("best", "Symmetric vs best classical, $h="),
                         ("lin", "Symmetric vs Linear, $h=")):
        if family.startswith(starts):
            return kind
    return None


def group_tests(ctx, N):
    """Multiplicity over all comparisons, size of the tests, precision and the test for superior predictive ability."""
    g = ctx.t("etf", "global_multiplicity.csv")
    kind = g.family.map(comparison_kind)
    main = g[(g.part == "main") & kind.notna()]
    N["global.n"] = str(len(g))
    rejected = g[g.p_global_holm < 0.05]
    N["global.holm"] = str(len(rejected))
    restricted = (rejected.model + rejected.benchmark).str.contains(r"-RAW|-P50|-P500") \
        | rejected.family.str.contains("long--short")
    if not restricted.all():
        raise ValueError("the text states that every comparison kept by the global Holm correction is on raw inputs, "
                         "a fixed pool or long-short portfolios")
    N.count("global.holm.main", int((main.p_global_holm < 0.05).sum()), "none")
    N["global.bh"] = str(int((g.p_global_bh < 0.05).sum()))
    bh = main[(kind[main.index] == "cp") & main.family.str.contains(r"h=1\$") & (main.universe == "Stocks")]
    N.count("global.bh.cp.stocks.h1", int((bh.p_global_bh < 0.05).sum()), "word")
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
    for u in UNIV:
        N[f"size.kurtosis.{u}.h22"] = kurtosis_h22(ctx, u)
    T = s.groupby("h")["T"].first()
    N["targets.h22"] = thousands(T[22])
    N["targets.h22.months"] = fmt(T[22] / 22, 0)
    pr = ctx.t("etf", "precision.csv")
    pr = pr.assign(kind=pr.family.map(comparison_kind))
    pr = pr[(pr.part == "main") & pr.kind.notna()]
    hw = pr.groupby(["kind", "h"]).halfwidth.max()
    N["precision.h1.hw"] = fmt(hw.xs(1, level="h").max(), 1)
    N["precision.h5.hw"] = fmt(hw.xs(5, level="h").max(), 1)
    for k in ("cp", "lin", "best"):
        N[f"precision.h22.{k}.hw"] = fmt(hw[(k, 22)], 1)
    N["precision.h5.lin.hw"] = fmt(hw[("lin", 5)], 1)
    N["precision.h22.mde"] = fmt(pr[pr.h == 22].mde80.max(), 0)
    spa = {u: ctx.t(u, "spa.csv") for u in UNIV}
    fwd = {u: spa[u][spa[u].direction.str.startswith("networks") & spa[u].benchmark.isin(CLASSICAL)] for u in UNIV}

    beaten = {(u, h): sel(fwd[u], h=h).p_consistent < 0.05 for u in UNIV for h in (1, 5, 22)}
    for u in UNIV:
        for h in (1, 5):
            N.share(f"spa.{u}.h{h}", int(beaten[u, h].sum()), len(beaten[u, h]))
            p = sel(fwd[u], h=h).p_consistent
            if h == 5:
                N.share(f"spa.{u}.h{h}.holm", holm_rejections(p), len(p))
            if h == 1 and holm_rejections(p) != int(beaten[u, h].sum()):
                raise ValueError("the text states that the Holm correction leaves the counts one day ahead unchanged")
    if beaten["etf", 1].sum() != len(beaten["etf", 1]):
        raise ValueError("the text states that every classical model is beaten one day ahead for the funds")
    kept = sel(fwd["stocks"], h=1)[~beaten["stocks", 1]]
    N["spa.stocks.h1.kept"] = model_list(kept.benchmark)
    N["spa.stocks.h1.kept.p"] = fmt_p(kept.p_consistent.item())
    never = [m for m in CLASSICAL if not any(sel(fwd[u], h=5, benchmark=m).p_consistent.item() < 0.05 for u in UNIV)]
    N["spa.h5.never"] = model_list(never, "or")
    N.count("spa.h22", same(int(beaten[u, 22].sum()) for u in UNIV), "none")
    pair = sel(ctx.t("etf", "hypotheses.csv"), hypothesis="H2", h=1, block="in-range").sort_values("p")
    N["spa.etf.h1.min.model"] = display(pair.model.iloc[0])
    N["spa.etf.h1.min.p"], N["spa.etf.h1.next.p"] = fmt_p(pair.p.iloc[0]), fmt_p(pair.p.iloc[1])
    if not pair.p.iloc[0] < 0.05 <= pair.p.iloc[1]:
        raise ValueError("the text states that the one-day rejection for the funds rests mainly on one network")
    rev = pd.concat([spa[u][spa[u].direction.str.startswith("classical")] for u in UNIV])
    N["spa.reverse.min"] = fmt(rev.p_consistent.min(), 2)


def group_econ(ctx, N):
    """Volatility targeting with costs, value-at-risk, minimum variance and the time to forecast new portfolios."""
    shown = CLASSICAL + ["Linear", "MLP", "MLP-sorted", "GRU", "SetTransformerPos"] + SYM
    tests = pd.concat([sel(ctx.t(u, "economic_tests.csv"), hypothesis=["H1-voltarget", "H2-voltarget"])
                       for u in UNIV])
    N.count("target.decided", n_more(tests), "none")
    N["target.n"] = str(len(tests))
    v = {u: ctx.t(u, "voltarget_costs.csv") for u in UNIV}
    base = {u: v[u][(v[u].h == 1) & (v[u].cost_bp == 10) & (v[u].band == 0)].set_index("model") for u in UNIV}
    N["target.best"] = display(same(base[u].rmse_log_monthly[shown].idxmin() for u in UNIV))
    for u in UNIV:
        b = base[u]
        N[f"turnover.{u}.sym"] = fmt_range(b.turnover_per_year[SYM], 0)
        if not (b.sharpe_net[SYM] < b.sharpe_net[["EWMA", "GJR"]].min()).all():
            raise ValueError("the text states that the networks have lower net Sharpe ratios than EWMA and GJR-GARCH")
    for m in ("EWMA", "HEAVY"):
        N[f"turnover.{m}"] = fmt_range([base[u].turnover_per_year[m] for u in UNIV], 0)
    N["breakeven.etf.max"] = fmt(base["etf"].break_even_bp[SYM].max(), 1)
    if base["stocks"].break_even_bp[SYM].notna().any():
        raise ValueError("the text states that the networks never equal EWMA after costs for the stocks")
    g = pd.concat([ctx.t(u, "var_h1.csv") for u in UNIV])
    g = g[(g.alpha == 0.01) & g.model.isin(shown + ["Linear"])]
    if not (g.hit_rate > 0.01).all():
        raise ValueError("the text states that every model under-covers with Gaussian quantiles")
    N["var.gauss.hit.lo"], N["var.gauss.hit.hi"] = fmt(100 * g.hit_rate.min(), 1), fmt(100 * g.hit_rate.max(), 1)
    var = ctx.t("etf", "var_t_fhs.csv")
    fhs = var[(var.kind == "FHS") & (var.alpha == 0.01)]
    N["var.fhs.etf.hit"] = fmt_range(100 * fhs.hit_rate, 1)
    e = {u: sel(ctx.t(u, "economic_tests.csv"), hypothesis="H1-minvar") for u in UNIV}
    won = e["stocks"][e["stocks"].verdict == MORE]
    N.count("minvar.stocks.decided", len(won), "word")
    N.count("minvar.etf.decided", n_more(e["etf"]), "none")
    N["minvar.stocks.sym"] = fmt_range(100 * won.loss_a, 1)
    N["minvar.stocks.counterpart"] = fmt_range(100 * won.loss_b, 1)
    c = {u: ctx.t(u, "compute_cost.csv").set_index("model") for u in UNIV}
    for m in ("GJR", "HEAVY"):  # estimation for a new portfolio, seconds per 1,000 portfolios on one CPU core
        N[f"time.{m}"] = fmt_range([c[u].est_10_cpu[m] / 1000 for u in UNIV], 0)
    N["time.cpu"] = fmt_range([c[u].ms_10_cpu[m] for u in UNIV for m in ["Linear"] + SYM], 0)


def group_other(ctx, N):
    """Positions with zero weight (one and five added assets)."""
    z = pd.concat([ctx.t(u, "zero_weights.csv") for u in UNIV])
    z = z.assign(median=100 * z["median"])
    one, five = z[z.k == 1], z[z.k == 5]
    N["zero.Linear.median"] = fmt_range(one[one.model == "Linear"]["median"], 1)
    N["zero.sym.median"] = fmt_range(one[one.model.isin(SYM)]["median"], 1, 0)
    N["zero.five.median"] = fmt_range(five["median"], 0)


def group_discussion(ctx, N):
    """Discussion: losses when an aid is removed, distance from the anchor, gap one month ahead."""
    cond = {u: ctx.t(u, "conditions_levels.csv").set_index("model").qlike_rel_ewma_in_range for u in UNIV}
    mlp = [float(ppd(cond[u][f"MLP-{c}"], cond[u]["MLP"])) for u in UNIV for c in ("RAW", "P50")]
    N["aids.MLP.min"], N["aids.MLP.max"] = fmt(min(mlp), 1), fmt(max(mlp), 1)
    N["aids.GRU.max"] = fmt(max(float(ppd(cond[u][f"GRU-{c}"], cond[u]["GRU"])) for u in UNIV
                                for c in ("RAW", "P50")), 1)
    N["aids.PENet.max"] = fmt(max(float(ppd(cond[u][f"PENet-{c}"], cond[u]["PENet"])) for u in UNIV
                                  for c in ("RAW", "P50")), 1)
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


def tuning(ctx, name, u="etf"):
    """A tuning log: one record per model and configuration."""
    lines = (ctx.root(u) / "tuning" / name).read_text(encoding="utf-8").splitlines()
    return pd.DataFrame([json.loads(x) for x in lines if x.strip()])


def chosen_configs(log, best):
    """Validation loss of the chosen configuration of every model in `best` ({model: hp}), indexed by model; records of
    models that `best` does not list are ignored."""
    log = log[log.model.isin(list(best))]
    return log[[hp == best[m] for m, hp in zip(log.model, log.hp)]].set_index("model").best_val


def wide_logs(ctx, u):
    return {h: tuning(ctx, name, u) for h, name in ((5, "tuning_log_wide.jsonl"), (1, "tuning_log_wide_h1.jsonl"),
                                                     (22, "tuning_log_wide_h22.jsonl"))}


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
    chosen = chosen_configs(log, best)
    nets = chosen[["MLP", "GRU"] + SYM]
    N["tuning.val.min"], N["tuning.val.max"] = fmt(nets.min(), 3), fmt(nets.max(), 3)
    srt = log[log.model == "MLP-sorted"]
    alt = srt[[hp == {**best["MLP-sorted"], "dropout": best["MLP"]["dropout"]} for hp in srt.hp]].best_val.item()
    N["tuning.MLP-sorted.gap"] = fmt(alt - chosen["MLP-sorted"], 4)
    ew = pd.read_csv(ctx.root("etf") / "tuning" / "ewma_validation.csv").iloc[0]
    N["tuning.val.EWMA"] = fmt(ew.qlike, 3)
    N["tuning.val.pairs"] = thousands(round(ew.pairs, -2))


GROUPS = [group_sample, group_counterpart, group_overall, group_rq1, group_rq2, group_robust, group_linear,
          group_tests, group_econ, group_other, group_discussion, group_models, group_information, group_cutoff]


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
