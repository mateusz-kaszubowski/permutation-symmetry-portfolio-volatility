"""Tests of scripts/64_paper_numbers.py: formatting, a synthetic results folder, the real result files and, when the
manuscript is present, that every result number in its prose comes from paper/numbers.tex."""
import re

import pandas as pd
import pytest

from conftest import ROOT, load_script

gen = load_script("64_paper_numbers.py")

REPL = ROOT / "replication"
PAPER = ROOT / "paper"
TEXTS = sorted((PAPER / "sections").glob("*.tex")) + [PAPER / "supplement" / "supplement.tex"]

# Decimal numbers that stay literal in the prose: design constants of the study, not results.
ALLOWED = {
    "0.94": "decay of the RiskMetrics EWMA",
    "0.900": "lower end of the EWMA-opt decay grid",
    "0.905": "second point of the EWMA-opt decay grid",
    "0.995": "upper end of the EWMA-opt decay grid",
    "0.99": "decay of the moving average of the weights",
    "0.3": "Dirichlet concentration of the evaluation and training portfolios",
    "0.01": "a difference of 0.01 in the loss ratio defines one pp",
    "0.5": "threshold of a large return difference in the data cross-check",
    "0.10": "target volatility of volatility targeting",
    "2.5": "level of each direction of the test and of the expected-shortfall backtest",
}
# Keys whose value differs from the number typed in the text (key: typed number); the typed number is kept until the
# authors decide, and the key is generated but not yet used.
DISAGREEMENTS = {
    "pairs.etf.h5.main": "0.860",
    "pairs.stocks.h5.main": "0.838",
    "B3.change.max": "0.1",
    "K6.other.max": "0.8",
    "seeds.h1.max": "0.3",
    "zero.Linear.median": "0.5--0.8",
    "protocol.RF.h1.max": "0.2",
    "perm.h5.stpos.p99": "10",
    "C1.h22.ci.reach": "25",
    "zero.five.median": "1--7",
    "var.fhs.etf.green": "78--86",
    "var.fhs.green": "66--91",
    "time.GJR": "16--20",
    "global.bh.H1.stocks.h1.word": "two",
}


def test_fmt_rounding():
    assert gen.fmt(0.94049, 3) == "0.940"
    assert gen.fmt(0.9455, 1) == "0.9"
    assert gen.fmt(12.25, 0) == "12"
    assert gen.fmt(-0.00001, 1) == "0.0"
    assert gen.fmt(-1.44, 1) == "-1.4"


def test_pp_differences_of_rounded_ratios():
    # differences in pp are taken between ratios as printed with three decimals
    assert gen.ppd(0.909686, 0.851289) == "5.9"
    assert gen.ppd(1.100847, 0.878484) == "22.3"
    assert gen.ppd(0.851289, 0.909686) == "-5.9"
    assert gen.ppd(0.851289, 0.909686, absolute=True) == "5.9"


def test_ranges():
    assert gen.fmt_range([0.946, 0.940, 0.9449], 3) == "0.940--0.946"
    assert gen.fmt_range([0.5, 0.52], 1) == "0.5"
    assert gen.fmt_range([3], 0) == "3"


def test_p_values_and_counts():
    assert gen.fmt_p(0.0689) == "0.069"
    assert gen.fmt_p(0.0004) == "<0.001"
    assert gen.fmt_p(0.4812, 2) == "0.48"
    assert gen.thousands(1665) == "1,665"
    assert gen.thousands(787) == "787"
    assert gen.word(0) == "zero" and gen.word(2) == "two" and gen.word(15) == "fifteen" and gen.word(30) == "thirty"
    assert gen.word(5, capital=True) == "Five"
    with pytest.raises(ValueError):
        gen.word(31)


def test_numbers_store_rejects_duplicates_and_bad_keys():
    n = gen.Numbers()
    n["a.b-c.1"] = "0.5"
    with pytest.raises(KeyError):
        n["a.b-c.1"] = "0.6"
    with pytest.raises(ValueError):
        n["a b"] = "1"
    with pytest.raises(ValueError):
        n["c"] = "x{y"


def test_render_defines_macro_with_error_for_unknown_keys():
    tex = gen.render({"b.key": "2", "a.key": "0.940--0.946"})
    assert "scripts/64_paper_numbers.py" in tex and "do not edit" in tex.lower()
    assert "\\ifcsname" in tex and "\\PackageError" in tex
    assert tex.index("a.key") < tex.index("b.key")
    assert "\\expandafter\\def\\csname pv:a.key\\endcsname{0.940--0.946}" in tex


def _synthetic(root):
    """A results folder of two universes with H1 verdicts and in-range losses of five pairs at three horizons."""
    pairs = [("DeepSets", "MLP"), ("PENet", "MLP"), ("SetTransformer", "MLP"), ("SetGRU", "GRU"), ("EQCov", "MLP")]
    for u, decided in (("results", 0), ("results_stocks", 2)):
        tab = root / u / "main" / "tables"
        tab.mkdir(parents=True)
        hyp = []
        for h in (1, 5, 22):
            rows = [dict(h=h, block="in-range", model="EWMA", qlike_rel_ewma=1.0),
                    dict(h=h, block="in-range", model="MLP", qlike_rel_ewma=0.953),
                    dict(h=h, block="in-range", model="GRU", qlike_rel_ewma=0.9561)]
            for i, (m, b) in enumerate(pairs):
                rows.append(dict(h=h, block="in-range", model=m, qlike_rel_ewma=0.945 + 0.001 * i))
                verdict = "more accurate" if (h == 1 and i < decided) else "indistinguishable"
                hyp.append(dict(hypothesis="H1", h=h, block="in-range", model=m, benchmark=b, verdict=verdict))
            pd.DataFrame(rows).to_csv(tab / f"losses_h{h}.csv", index=False)
        pd.DataFrame(hyp).to_csv(tab / "hypotheses.csv", index=False)
    return gen.Ctx(etf=root / "results", stocks=root / "results_stocks", stocks54=root / "results_stocks54")


def test_synthetic_results_folder(tmp_path):
    ctx = _synthetic(tmp_path)
    vals = gen.build(ctx, groups=[gen.group_h1])
    assert vals["H1.stocks.h1.decided.word"] == "two"
    # stocks one day ahead: 0.953-0.945, 0.953-0.946, 0.953-0.947, 0.956-0.948, 0.953-0.949
    assert vals["H1.stocks.h1.gap"] == "0.4--0.8"
    out1, out2 = tmp_path / "n1.tex", tmp_path / "n2.tex"
    gen.main(["--out", str(out1)], ctx=ctx, groups=[gen.group_h1])
    gen.main(["--out", str(out2)], ctx=ctx, groups=[gen.group_h1])
    assert out1.read_bytes() == out2.read_bytes()
    assert "\\csname pv:H1.stocks.h1.decided.word\\endcsname{two}" in out1.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def real():
    ctx = gen.Ctx(etf=REPL / "results", stocks=REPL / "results_stocks", stocks54=REPL / "results_stocks54")
    return gen.build(ctx)


@pytest.mark.parametrize("u,root", [("etf", "results"), ("stocks", "results_stocks")])
def test_best_classical_is_the_benchmark_of_the_tests(u, root):
    """The best classical model by mean in-range loss is the benchmark the tests against the best classical model use."""
    ctx = gen.Ctx(etf=REPL / "results", stocks=REPL / "results_stocks", stocks54=REPL / "results_stocks54")
    hyp = pd.read_csv(REPL / root / "main" / "tables" / "hypotheses.csv")
    for h in (1, 5, 22):
        bench = hyp[(hyp.hypothesis == "H2") & (hyp.h == h) & (hyp.block == "in-range")].benchmark.unique()
        assert list(bench) == [gen.best_classical(ctx, u, h)]


def test_best_classical_names_in_the_text(real):
    """The text names the best classical model through generated macros, in its display name."""
    ctx = gen.Ctx(etf=REPL / "results", stocks=REPL / "results_stocks", stocks54=REPL / "results_stocks54")
    assert real["best.h1"] == gen.display(gen.best_classical(ctx, "etf", 1))
    assert real["best.h1"] == gen.display(gen.best_classical(ctx, "stocks", 1))
    for u in ("etf", "stocks"):
        assert real[f"best.{u}.h22"] == gen.display(gen.best_classical(ctx, u, 22))
    assert gen.display("GJR") == "GJR-GARCH" and gen.display("HEAVY") == "HEAVY"


def test_effective_pool_sizes(real):
    """The fixed pools of 50 and 500 portfolios are effectively about 39 and 483 portfolios large."""
    assert (real["pool.effective.50"], real["pool.effective.500"]) == ("39", "483")


def test_real_spot_checks(real):
    loss = pd.read_csv(REPL / "results_stocks" / "main" / "tables" / "losses_h5.csv")
    linear = loss[(loss.block == "in-range") & (loss.model == "Linear")].qlike_rel_ewma.item()
    assert real["loss.stocks.h5.Linear"] == f"{linear:.3f}"
    hyp = pd.read_csv(REPL / "results_stocks" / "main" / "tables" / "hypotheses.csv")
    h1 = hyp[(hyp.hypothesis == "H1") & (hyp.h == 1) & (hyp.block == "in-range")]
    assert real["H1.stocks.h1.decided.word"] == gen.word((h1.verdict == "more accurate").sum())
    sym = ["DeepSets", "PENet", "SetTransformer", "SetGRU", "EQCov"]
    etf = pd.read_csv(REPL / "results" / "main" / "tables" / "losses_h1.csv")
    v = etf[(etf.block == "in-range") & etf.model.isin(sym)].qlike_rel_ewma
    assert real["overall.etf.h1.sym"] == f"{v.min():.3f}--{v.max():.3f}"
    glob = pd.read_csv(REPL / "results" / "main" / "tables" / "global_multiplicity.csv")
    assert real["global.n"] == str(len(glob))


@pytest.mark.skipif(not (PAPER / "sections").is_dir(), reason="the manuscript is not in this checkout")
def test_manuscript_uses_only_generated_numbers():
    numbers = (PAPER / "numbers.tex").read_text(encoding="utf-8")
    defined = set(re.findall(r"^\\expandafter\\def\\csname pv:([^\\]+)\\endcsname", numbers, re.M))
    used = set()
    literals = {}
    for p in TEXTS:
        s = p.read_text(encoding="utf-8")
        used |= set(re.findall(r"\\pv\{([^}]+)\}", s))
        if p.name == "supplement.tex":
            s = s[s.index("\\begin{document}"):]
        prose = re.sub(r"%.*", "", s)
        prose = re.sub(r"\\pv\{[^}]+\}", "", prose)
        prose = re.sub(r"\\(ref|label|cite|citep|citet|input|includegraphics|url)(\[[^\]]*\])?\{[^}]*\}", "", prose)
        prose = re.sub(r"\d+(\.\d+)?(cm|em|pt|in)\b", "", prose)  # lengths of the layout
        for m in re.findall(r"(?<![\w.])\d+\.\d+", prose):
            literals.setdefault(m, p.name)
    assert used - defined == set(), "keys used in the text but not generated"
    assert defined - used == set(DISAGREEMENTS), "keys generated but not used in the text"
    typed = {x for v in DISAGREEMENTS.values() for x in re.findall(r"\d+\.\d+", v)}
    assert set(literals) - set(ALLOWED) - typed == set(), f"decimal literals left in the prose: {literals}"
