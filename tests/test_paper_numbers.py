"""Tests of scripts/64_paper_numbers.py: formatting, a synthetic results folder, the real result files and, when the
manuscript is present, that every result number in its prose comes from paper/numbers.tex."""
import re

import pandas as pd
import pytest

from conftest import ROOT, load_script

gen = load_script("64_paper_numbers.py")

REPL = ROOT / "replication"
PAPER = ROOT / "paper"
TEXTS = sorted((PAPER / "sections").glob("*.tex"))

# Decimal numbers that stay literal in the prose: design constants of the study, not results.
ALLOWED = {
    "0.94": "decay of the RiskMetrics EWMA",
    "0.99": "decay of the moving average of the weights",
    "0.3": "Dirichlet concentration of the evaluation and training portfolios",
    "0.01": "a difference of 0.01 in the loss ratio defines one pp",
    "0.5": "threshold of a large return difference in the data cross-check",
    "0.10": "target volatility of volatility targeting",
    "2.5": "level of each direction of the test and of the expected-shortfall backtest",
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


def test_count_out_of_a_total():
    n = gen.Numbers()
    n.share("a", 8, 8)
    n.share("b", 7, 8)
    n.share("c", 0, 5)
    assert (n["a.of"], n["b.of"], n["c.of"]) == ("all eight", "seven of the eight", "none of the five")
    with pytest.raises(ValueError):
        n.share("d", 9, 8)


def test_render_defines_macro_with_error_for_unknown_keys():
    tex = gen.render({"b.key": "2", "a.key": "0.940--0.946"})
    assert "scripts/64_paper_numbers.py" in tex and "do not edit" in tex.lower()
    assert "\\ifcsname" in tex and "\\PackageError" in tex
    assert tex.index("a.key") < tex.index("b.key")
    assert "\\expandafter\\def\\csname pv:a.key\\endcsname{0.940--0.946}" in tex


def _synthetic(root):
    """A results folder of two universes with verdicts against the counterparts and in-range losses of five pairs at three horizons."""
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
    vals = gen.build(ctx, groups=[gen.group_counterpart])
    assert vals["cp.stocks.h1.decided.word"] == "two"
    assert vals["cp.stocks.h1.models"] == "Deep Sets and PE-Net"
    # stocks one day ahead: 0.953-0.945, 0.953-0.946, 0.953-0.947, 0.956-0.948, 0.953-0.949
    assert vals["cp.stocks.h1.gap"] == "0.4--0.8"
    assert vals["cp.stocks.h1.gap.bound"] == "1"
    out1, out2 = tmp_path / "n1.tex", tmp_path / "n2.tex"
    gen.main(["--out", str(out1)], ctx=ctx, groups=[gen.group_counterpart])
    gen.main(["--out", str(out2)], ctx=ctx, groups=[gen.group_counterpart])
    assert out1.read_bytes() == out2.read_bytes()
    assert "\\csname pv:cp.stocks.h1.decided.word\\endcsname{two}" in out1.read_text(encoding="utf-8")


def test_model_lists_in_words():
    assert gen.model_list(["SetGRU"]) == "Set-GRU"
    assert gen.model_list(["SetTransformer", "SetGRU"]) == "the Set Transformer and Set-GRU"
    assert gen.model_list(["PENet", "SetTransformer", "PENet"]) == "PE-Net and the Set Transformer"
    assert gen.model_list(["LogHAR-X", "HEAVY", "GJR"], "or") == "LogHAR-X, HEAVY or GJR-GARCH"


def _descriptives(root, days):
    for u, n in (("results", days[0]), ("results_stocks", days[1])):
        d = root / u / "descriptives"
        d.mkdir(parents=True)
        pd.DataFrame([dict(first_date="2007-12-19", last_date="2026-09-18", n_days=n)]).to_csv(d / "sample.csv",
                                                                                               index=False)
        rows = [dict(h=h, year=y, n=250 + (y - 2020) % 4 - (h == 22)) for h in (1, 5, 22) for y in range(2020, 2026)]
        rows += [dict(h=h, year=2026, n=180 - h) for h in (1, 5, 22)]
        pd.DataFrame(rows).to_csv(d / "origins_per_year.csv", index=False)
    return gen.Ctx(etf=root / "results", stocks=root / "results_stocks", stocks54=root / "results_stocks54")


def test_sample_length_and_origins_per_year(tmp_path):
    vals = gen.build(_descriptives(tmp_path, (4716, 4716)), groups=[gen.group_sample])
    assert vals["sample.days"] == "4,716"
    assert vals["origins.year"] == "249--253"
    assert (vals["origins.last.h1"], vals["origins.last.h5"], vals["origins.last.h22"]) == ("179", "175", "158")


def test_sample_length_must_agree_between_universes(tmp_path):
    with pytest.raises(ValueError):
        gen.build(_descriptives(tmp_path, (4716, 4700)), groups=[gen.group_sample])


def test_chosen_configurations_only_of_the_tuned_models():
    """The tuning log can hold models that best_hp.json no longer lists; only the listed ones are looked up."""
    log = pd.DataFrame(dict(model=["MLP", "MLP", "Old", "GRU"], best_val=[1.2, 1.1, 0.9, 1.3],
                            hp=[dict(w=1), dict(w=2), dict(w=1), dict(d=4)]))
    chosen = gen.chosen_configs(log, {"MLP": dict(w=2), "GRU": dict(d=4)})
    assert chosen.to_dict() == {"MLP": 1.1, "GRU": 1.3}


def test_holm_rejections():
    """Rejections at 5% after a Holm correction over the given p-values (step-down, stops at the first acceptance)."""
    assert gen.holm_rejections([0.0002, 0.0010, 0.0024, 0.0034, 0.0036, 0.0054, 0.0056, 0.0126]) == 8
    assert gen.holm_rejections([0.0146, 0.0174, 0.0180, 0.0242, 0.11, 0.11, 0.55, 0.74]) == 0  # 8 * 0.0146 > 0.05
    assert gen.holm_rejections([0.0, 0.0018, 0.0054, 0.018, 0.0192, 0.02, 0.11, 0.5]) == 3  # 5 * 0.018 > 0.05
    assert gen.holm_rejections([0.04]) == 1 and gen.holm_rejections([]) == 0


def test_information_numbers_wait_for_the_tests(tmp_path):
    """Main design against raw inputs: XX until the result file exists, then the counts decided in favor of the main
    design and the losses with raw inputs in pp of the in-range EWMA loss (raw minus main)."""
    roots = {u: tmp_path / f"results_{u}" for u in ("etf", "stocks")}
    ctx = gen.Ctx(etf=roots["etf"], stocks=roots["stocks"])
    for u, root in roots.items():
        (root / "main" / "tables").mkdir(parents=True)
        pd.DataFrame(dict(block=["in-range"], model=["EWMA"], qlike=[0.5])).to_csv(
            root / "main" / "tables" / "losses_h5.csv", index=False)
    N = gen.Numbers()
    gen.group_information(ctx, N)
    assert N == dict.fromkeys(["info.decided.of", "info.unc.decided.of", "info.unc.gap", "info.sym.max"], "XX")

    ind, more, less = "indistinguishable", "more accurate", "less accurate"
    # loss ratios relative to EWMA; the losses with raw inputs are computed from the ratios as printed
    levels = {"MLP": 0.8512, "MLP-RAW": 0.9104, "GRU": 0.8784, "GRU-RAW": 1.1008, "Linear": 0.854, "Linear-RAW": 0.894,
              "MLP-idsort": 0.85, "MLP-idsort-RAW": 0.86, "PENet": 0.848, "PENet-RAW": 0.85, "SetGRU": 0.85,
              "SetGRU-RAW": 0.87, "DeepSets": 0.857, "DeepSets-RAW": 0.873}
    for root in roots.values():
        pd.DataFrame(dict(h=5, model=list(levels), qlike_rel_ewma=list(levels.values()))).to_csv(
            root / "main" / "tables" / "routes_levels.csv", index=False)

    def write(verdicts):
        for root in roots.values():
            pd.DataFrame(dict(hypothesis="information", h=5, block="in-range",
                              model=["MLP", "GRU", "Linear", "PENet", "SetGRU", "DeepSets", "MLP-idsort"],
                              benchmark=["MLP-RAW", "GRU-RAW", "Linear-RAW", "PENet-RAW", "SetGRU-RAW", "DeepSets-RAW",
                                         "MLP-idsort-RAW"],
                              mean_diff=[-0.03, -0.1, -0.02, 0.001, -0.01, -0.02, -0.005],
                              verdict=verdicts + [more])).to_csv(
                root / "main" / "tables" / "hypotheses_information.csv", index=False)

    write([more, more, ind, ind, ind, ind])
    N = gen.Numbers()
    gen.group_information(ctx, N)
    # MLP-idsort, invariant by sorting, counts in the total but not among the unconstrained networks and Linear
    assert (N["info.decided.of"], N["info.unc.decided.of"]) == ("six of the fourteen", "four of the six")
    # range over the decided comparisons only: MLP 0.910 - 0.851 and GRU 1.101 - 0.878, not Linear (4.0 pp)
    assert N["info.unc.gap"] == "5.9--22.3"
    assert N["info.sym.max"] == "2.0"  # Set-GRU 0.870 - 0.850; PE-Net, the Set Transformer and Set-GRU never decided
    # the text describes the differences without a majority decided, none against the main design and none decided
    # for PE-Net, the Set Transformer or Set-GRU
    for verdicts in ([more, more, more, ind, ind, more], [more, ind, ind, ind, ind, less],
                     [more, ind, ind, ind, more, ind]):
        write(verdicts)
        with pytest.raises(ValueError):
            gen.group_information(gen.Ctx(etf=roots["etf"], stocks=roots["stocks"]), gen.Numbers())


def test_equal_cutoff_numbers_wait_for_the_tests(tmp_path):
    """Classical models estimated up to Y-2: XX until the result files exist, then the comparisons at h=1 and h=5
    decided for a network and the change of the loss of the best classical model in pp (Y-2 minus Y-1)."""
    roots = {u: tmp_path / f"results_{u}" for u in ("etf", "stocks")}
    for root in roots.values():
        (root / "main" / "tables").mkdir(parents=True)
    keys = ["cutoff.decided.none", "cutoff.best.change.h15", "cutoff.best.change.h22"]
    N = gen.Numbers()
    gen.group_cutoff(gen.Ctx(etf=roots["etf"], stocks=roots["stocks"]), N)
    assert N == dict.fromkeys(keys, "XX")

    def write(verdict_h22):
        for i, root in enumerate(roots.values()):
            t = root / "main" / "tables"
            pd.DataFrame(dict(hypothesis=["D3", "D3", "D3b", "D3"], h=[1, 5, 1, 22], block="in-range",
                              model=["DeepSets", "DeepSets", "MLP", "DeepSets"], benchmark="HEAVY",
                              verdict=["indistinguishable"] * 3 + [verdict_h22])).to_csv(
                t / "hypotheses_cutoff.csv", index=False)
            pd.DataFrame(dict(cutoff=["Y-1", "Y-2"] * 3, h=[1, 1, 5, 5, 22, 22], model="HEAVY",
                              qlike_rel_ewma=[0.9506, 0.9508 + i * 0.0003, 0.8348, 0.8346, 0.66, 0.637 + i * 0.02])).to_csv(
                t / "cutoff_levels.csv", index=False)

    write("indistinguishable")
    N = gen.Numbers()
    gen.group_cutoff(gen.Ctx(etf=roots["etf"], stocks=roots["stocks"]), N)
    assert N["cutoff.decided.none"] == "none"
    assert N["cutoff.best.change.h15"] == "0.05"  # largest absolute change at h=1 and h=5, unrounded ratios
    assert N["cutoff.best.change.h22"] == "$-2.3$ to $-0.3$"  # negative ends in math mode
    write("more accurate")  # the text states that no comparison is decided at any horizon
    with pytest.raises(ValueError):
        gen.group_cutoff(gen.Ctx(etf=roots["etf"], stocks=roots["stocks"]), gen.Numbers())


def test_kurtosis_of_the_differentials(tmp_path):
    tab = tmp_path / "results" / "main" / "tables"
    tab.mkdir(parents=True)
    ctx = gen.Ctx(etf=tmp_path / "results", stocks=tmp_path / "results_stocks")
    assert gen.kurtosis_h22(ctx, "etf") == "XX"  # placeholder until the differentials are evaluated
    pd.DataFrame(dict(h=[5, 22, 22, 22, 22, 22], model=["PENet", "DeepSets", "PENet", "SetTransformer", "SetGRU",
                                                        "EQCov"], kurtosis=[9.0, 150.0, 210.0, 198.0, 260.0, 120.0])
                 ).to_csv(tab / "differential_kurtosis.csv", index=False)
    assert gen.kurtosis_h22(ctx, "etf") == "200"  # median 198, two significant digits
    stab = tmp_path / "results_stocks" / "main" / "tables"
    stab.mkdir(parents=True)
    pd.DataFrame(dict(h=[22, 22, 22], model=["DeepSets", "PENet", "EQCov"], kurtosis=[87.0, 141.0, 157.0])
                 ).to_csv(stab / "differential_kurtosis.csv", index=False)
    assert gen.kurtosis_h22(ctx, "stocks") == "140"  # each universe from its own differentials
    assert gen.fmt_sig(163.4, 2) == "160" and gen.fmt_sig(1234.0, 2) == "1,200" and gen.fmt_sig(9.87, 2) == "9.9"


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
    assert real["cp.stocks.h1.decided.word"] == gen.word((h1.verdict == "more accurate").sum())
    sym = ["DeepSets", "PENet", "SetTransformer", "SetGRU", "EQCov"]
    etf = pd.read_csv(REPL / "results" / "main" / "tables" / "losses_h1.csv")
    v = etf[(etf.block == "in-range") & etf.model.isin(sym)].qlike_rel_ewma
    assert real["overall.etf.h1.sym"] == f"{v.min():.3f}--{v.max():.3f}"
    glob = pd.read_csv(REPL / "results" / "main" / "tables" / "global_multiplicity.csv")
    assert real["global.n"] == str(len(glob))
    assert real["classical.n.word"] == "eight"
    assert (real["spa.etf.h1.of"], real["spa.stocks.h1.of"]) == ("all eight", "seven of the eight")
    assert (real["spa.etf.h5.holm.of"], real["spa.stocks.h5.holm.of"]) == ("none of the eight", "three of the eight")
    # the equivalence margin against the gain of the best classical model over EWMA and the gap to the best model
    # without range-based variances, one day ahead, from the printed loss ratios
    assert (real["margin.gain.h1"], real["margin.gap.h1"]) == ("4.8--4.9", "1.8--2.1")
    # the Set Transformer against its version with positions: equivalence per design
    assert (real["equiv.pos.main.1pp.of"], real["equiv.pos.pools.2pp.of"]) == ("all four", "five of the eight")
    assert real["equiv.pos.etf.pools.2pp.of"] == "one of the four"
    # the one-day test of superior predictive ability for the funds: the network with the smallest pairwise p-value
    assert (real["spa.etf.h1.min.model"], real["spa.etf.h1.min.p"], real["spa.etf.h1.next.p"]) == ("Set-GRU", "0.018",
                                                                                                 "0.135")
    assert real["mse.Linear.cases.of"] == "all six"
    assert (real["raw.etf.decided.of"], real["rawlin.etf.decided.of"]) == ("all four", "all five")
    prec = pd.read_csv(REPL / "results" / "main" / "tables" / "precision.csv")
    lin = prec[(prec.part == "main") & prec.family.str.startswith("Symmetric vs Linear, $h=")].groupby("h").halfwidth.max()
    assert (real["precision.h5.lin.hw"], real["precision.h22.lin.hw"]) == (f"{lin[5]:.1f}", f"{lin[22]:.1f}")
    assert (real["sample.days"], real["origins.year"]) == ("4,716", "250--253")
    assert (real["origins.last.h1"], real["origins.last.h5"], real["origins.last.h22"]) == ("178", "174", "157")
    assert real["longshort.stocks.models"] == "PE-Net and the Set Transformer"
    assert real["global.bh.cp.stocks.h1.word"] == "three"
    assert real["search.lin.stocks.h1.against"] == "MLP"  # the network behind Linear in both broader searches
    assert real["size.kurtosis.etf.h22"] == "160" and real["size.kurtosis.stocks.h22"] == "140"


@pytest.mark.skipif(not (PAPER / "sections").is_dir(), reason="the manuscript is not in this checkout")
def test_manuscript_uses_only_generated_numbers():
    numbers = (PAPER / "numbers.tex").read_text(encoding="utf-8")
    defined = set(re.findall(r"^\\expandafter\\def\\csname pv:([^\\]+)\\endcsname", numbers, re.M))
    used = set()
    literals = {}
    for p in TEXTS:
        s = p.read_text(encoding="utf-8")
        used |= set(re.findall(r"\\pv\{([^}]+)\}", s))
        prose = re.sub(r"%.*", "", s)
        prose = re.sub(r"\\pv\{[^}]+\}", "", prose)
        prose = re.sub(r"\\(ref|label|cite|citep|citet|input|includegraphics|url)(\[[^\]]*\])?\{[^}]*\}", "", prose)
        prose = re.sub(r"\d+(\.\d+)?(cm|em|pt|in)\b", "", prose)  # lengths of the layout
        for m in re.findall(r"(?<![\w.])\d+\.\d+", prose):
            literals.setdefault(m, p.name)
    assert used - defined == set(), "keys used in the text but not generated"
    assert defined - used == set(), "keys generated but not used in the text"
    assert set(literals) - set(ALLOWED) == set(), f"decimal literals left in the prose: {literals}"
