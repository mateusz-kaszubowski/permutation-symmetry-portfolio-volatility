"""Multiple-testing corrections and decision rule of the scripts, and their consistency with the result tables."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests

from conftest import ROOT, load_script

hyp = load_script("15_hypotheses.py")
routes = load_script("24_routes_tests.py")
mult = load_script("32_precision_multiplicity.py")
REP = ROOT / "replication"
UNIVERSES = [REP / "results", REP / "results_stocks"]
LABELS = re.compile(r"\b(?:H[12]|A[1-4]|B[1-4]|C[1-3]|G[12]|K[0-9]+)\b")
needs_tables = pytest.mark.skipif(not (REP / "results" / "main" / "tables").exists(), reason="no result tables")


@pytest.mark.parametrize("seed", range(5))
def test_holm_matches_statsmodels(seed):
    p = np.random.default_rng(seed).uniform(0, 0.2, 9)
    assert np.allclose(hyp.holm(p), multipletests(p, method="holm")[1])


@pytest.mark.parametrize("seed", range(5))
def test_bh_matches_statsmodels(seed):
    p = np.random.default_rng(seed).uniform(0, 0.2, 9)
    assert np.allclose(mult.bh(p), multipletests(p, method="fdr_bh")[1])


def test_holm_edge_cases():
    assert np.allclose(hyp.holm([0.01]), [0.01])
    assert np.allclose(hyp.holm([0.5, 0.6]), [1.0, 1.0])
    assert np.allclose(hyp.holm([0.01, 0.01, 0.04]), [0.03, 0.03, 0.04])


def test_verdict_rule():
    assert hyp.verdict(-0.1, 0.01) == "more accurate"
    assert hyp.verdict(0.1, 0.01) == "less accurate"
    assert hyp.verdict(-0.1, 0.05) == "indistinguishable"
    assert hyp.verdict(-0.1, 0.2) == "indistinguishable"


def test_family_adds_adjusted_p():
    rows = [dict(mean_diff=-1, p=0.01), dict(mean_diff=1, p=0.02), dict(mean_diff=-1, p=0.5)]
    out = hyp.family(rows)
    assert [r["verdict"] for r in out] == ["more accurate", "less accurate", "indistinguishable"]
    assert np.allclose([r["p_holm"] for r in out], [0.03, 0.04, 0.5])
    assert hyp.family([]) == []


def test_compare_and_comparisons(rng):
    T = 400
    La = rng.standard_normal((T, 6)) ** 2
    Lb = La + 0.5
    cols = np.array([0, 2, 4])
    res, d = hyp.compare(La, Lb, cols, 1)
    assert np.isclose(res["mean_diff"], -0.5) and np.allclose(d, -0.5)
    L = {"A": La + rng.normal(0, 0.1, (T, 6)), "B": Lb}
    rows = routes.comparisons(L, cols, 1, "X", "in-range", [("A", "B"), ("A", "missing")])
    assert len(rows) == 1 and rows[0]["verdict"] == "more accurate" and rows[0]["hypothesis"] == "X"


def test_cols_of_blocks():
    gidx = {"N5": np.array([0, 1]), "N10": np.array([2]), "N30": np.array([3]), "N10-LS": np.array([4])}
    assert hyp.cols_of(gidx, "in-range").tolist() == [0, 1, 2]
    assert hyp.cols_of(gidx, "long-short").tolist() == [4]
    assert list(hyp.BLOCKS) == ["in-range", "long-short"]


def test_family_rows(tmp_path):
    t = tmp_path / "main" / "tables"
    t.mkdir(parents=True)
    pd.DataFrame(dict(hypothesis=["H1", "H1", "H2"], h=[1, 5, 1])).to_csv(t / "x.csv", index=False)
    assert len(mult.family_rows(tmp_path, "x.csv", dict(hypothesis="H1"))) == 2
    assert mult.family_rows(tmp_path, "x.csv", dict(hypothesis="H9")) is None
    assert mult.family_rows(tmp_path, "x.csv", dict(other=1)) is None
    assert mult.family_rows(tmp_path, "missing.csv", {}) is None


# consistency of the stored result tables (replication/) with the decision rule
def hypothesis_tables():
    return [f for u in UNIVERSES for f in sorted((u / "main" / "tables").glob("hypotheses*.csv"))]


@needs_tables
@pytest.mark.parametrize("path", hypothesis_tables(), ids=lambda p: f"{p.parts[-4]}/{p.name}")
def test_stored_verdicts_follow_rule(path):
    d = pd.read_csv(path)
    if "verdict" not in d.columns or "p_holm" not in d.columns:
        pytest.skip("no verdicts")
    d = d.dropna(subset=["p_holm", "mean_diff"])
    d = d[~d.verdict.isin(["descriptive", "--"])]
    assert (d.p_holm >= d.p - 1e-12).all() and (d.p_holm <= 1 + 1e-12).all()
    expect = [hyp.verdict(m, p) for m, p in zip(d.mean_diff, d.p_holm)]
    assert list(d.verdict) == expect


def test_multiplicity_sets_name_comparisons_in_words():
    families = [f for _, rows in mult.SETS for f, *_ in rows] + [f for _, k in mult.CHECKS for f in k.values()]
    assert families and not any(LABELS.search(f) for f in families)
    assert [part for part, _ in mult.SETS] == ["main", "main", "sensitivity", "economic"]
    assert {r[2]["hypothesis"] for r in mult.SETS[3][1]} == {"H1-minvar", "H1-voltarget", "H2-voltarget"}
    checks = {k for _, labels in mult.CHECKS for k in labels}
    assert checks == {"K3a", "K3b", "K3c", "K14a", "K14b", "K14c", "K4a", "K4b", "K6", "K7", "K17-H1", "K17-C1",
                      "K18-H1", "K18-C1"}


@needs_tables
@pytest.mark.parametrize("name", ["global_multiplicity", "precision"])
def test_stored_family_labels_are_unambiguous(name):
    """Every family names its comparison in words; the ten-seed repetitions are sensitivity rows, not main families."""
    d = pd.read_csv(REP / "results" / "main" / "tables" / f"{name}.csv")
    assert not d.family.str.contains(LABELS).any()
    seeds = d[d.family.str.contains("ten seeds")]
    assert len(seeds) == 15 and (seeds.part == "sensitivity").all()


@needs_tables
def test_stored_global_correction():
    g = pd.read_csv(REP / "results" / "main" / "tables" / "global_multiplicity.csv")
    assert len(g) > 600
    assert np.allclose(g.p_global_holm, hyp.holm(g.p.to_numpy()))
    assert np.allclose(g.p_global_bh, mult.bh(g.p.to_numpy()))
    assert (g.p_global_holm >= g.p_holm - 1e-12).all()


@needs_tables
@pytest.mark.parametrize("u", UNIVERSES, ids=["etf", "stocks"])
def test_stored_holm_within_families(u):
    """The families of the main hypotheses span the horizons and both universes (scripts/60_holm_families.py)."""
    d = pd.concat([pd.read_csv(r / "main" / "tables" / "hypotheses.csv") for r in UNIVERSES])
    for (hy, b), g in d[d.block == "in-range"].groupby(["hypothesis", "block"]):
        assert len(g) == 30 if hy in ("H1", "H2") else True
        assert np.allclose(g.p_holm, hyp.holm(g.p.to_numpy()))


@needs_tables
@pytest.mark.parametrize("u", UNIVERSES, ids=["etf", "stocks"])
def test_stored_losses_relative_to_ewma(u):
    for h in (1, 5, 22):
        d = pd.read_csv(u / "main" / "tables" / f"losses_h{h}.csv")
        assert (d.qlike > 0).all()
        assert d[(d.block == "in-range")].model.is_unique


@needs_tables
def test_stored_tuning_choices_exist():
    hp = json.loads(Path(REP / "results" / "tuning" / "best_hp.json").read_text())
    assert {"MLP", "MLP-sorted", "DeepSets", "PENet", "SetTransformer", "SetGRU", "EQCov", "GRU"} <= set(hp)
    assert hp["MLP-sorted"]["dropout"] == 0.1 and hp["MLP"]["dropout"] == 0.3


def test_levels_only_of_the_reported_variants():
    names = ["EWMA", "HEAVY", "HIST", "GBM", "VolCorr", "MLP", "MLP-P50s", "GRU-TTA", "DeepSets-wideh", "MLP-idsort-RAW",
             "Linear-noeuler", "DeepSets-L", "MLP-small", "SetTransformerPos-P500s", "DeepSetsP-RAW", "MLP-K2", "PENet-N54",
             "EQCov-P2", "Linear-RF", "MLP-sorted-P50-d3", "MLP-tsort", "PortMLP-P2"]
    assert routes.reported(names) == names[:2] + names[5:15]


def test_minvar_tests_compare_with_counterparts(rng):
    """Minimum variance: every symmetric network against its counterpart, nothing against a classical model."""
    econ = load_script("17_economic_tests.py")
    models = list(hyp.SYMMETRIC) + ["MLP", "GRU"]
    df = pd.DataFrame([dict(model=m, origin=t, subset=j, realised_var=(0.5 if m in hyp.SYMMETRIC else 1.0)
                            * (1 + 0.1 * rng.standard_normal()) * 1e-4)
                       for m in models for t in range(300) for j in range(2)])
    rows = econ.minvar_tests(df)
    assert [(r["model"], r["benchmark"]) for r in rows] == [(a, hyp.COUNTERPART[a]) for a in hyp.SYMMETRIC]
    assert {r["hypothesis"] for r in rows} == {"H1-minvar"} and all(r["verdict"] == "more accurate" for r in rows)


def test_both_targeting_scripts_use_the_shared_rule():
    from pvol import evaluate as ev
    for script in ("17_economic_tests.py", "58_voltarget_costs.py"):
        mod = load_script(script)
        assert mod.vol_targeting is ev.vol_targeting and mod.targeting_loss is ev.targeting_loss


def test_voltarget_tests_cap_the_leverage(rng):
    """The economic tests of volatility targeting use the leverage limit: a model that forecasts far too little variance
    is held at the cap, so its loss equals the capped one and differs from the uncapped one."""
    from pvol import evaluate as ev
    econ = load_script("17_economic_tests.py")
    T, P, h = 420, 3, 5
    r = 0.01 * rng.standard_normal((T + h + 1, P))
    origins = np.arange(T)
    F = {m: np.full((T, P), 0.01**2 * 252) * (1 + 0.1 * rng.random((T, P)))
         for m in list(hyp.SYMMETRIC) + ["MLP", "GRU"] + list(hyp.CLASSICAL)}
    F["DeepSets"] = F["DeepSets"] * 1e-3  # sigma_hat far below the realized volatility: exposure at the cap
    rows = econ.voltarget_family(r, F, origins, h)
    capped = np.sqrt(ev.targeting_loss(ev.vol_targeting(r, F["DeepSets"], origins, h)[0]).mean())
    free = np.sqrt(ev.targeting_loss(ev.vol_targeting(r, F["DeepSets"], origins, h, cap=np.inf)[0]).mean())
    ds = [x for x in rows if x["model"] == "DeepSets"]
    assert len(ds) == 2 and all(np.isclose(x["loss_a"], capped) for x in ds) and not np.isclose(capped, free)
    assert {x["hypothesis"] for x in rows} == {"H1-voltarget", "H2-voltarget"}


def test_differential_kurtosis():
    """Kurtosis of the demeaned daily loss differentials of the symmetric networks against their counterparts."""
    from scipy import stats

    raw = load_script("51_raw_spa_ewc.py")
    g = np.random.default_rng(0)
    diffs = [g.standard_normal(500), g.standard_t(3, 500)]
    rows = raw.differential_kurtosis(22, ["DeepSets", "PENet"], diffs)
    assert [(r["h"], r["model"]) for r in rows] == [(22, "DeepSets"), (22, "PENet")]
    assert rows[1]["kurtosis"] == pytest.approx(stats.kurtosis(diffs[1]))
    assert abs(rows[0]["kurtosis"]) < 1
