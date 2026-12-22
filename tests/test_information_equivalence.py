"""Tests of scripts/65_information_tests.py (main design against raw inputs) and of the equivalence rows of
scripts/39_equivalence.py for the Set Transformer against its version with positions."""
import numpy as np
import pandas as pd
import pytest

from conftest import load_script

info = load_script("65_information_tests.py")
eqv = load_script("39_equivalence.py")


def test_information_pairs_match_each_model_with_its_raw_input_version():
    models = {"MLP", "MLP-RAW", "DeepSets", "DeepSets-RAW", "DeepSets-P50", "GRU", "Linear-RAW", "SetGRU-RAW",
              "EWMA", "MLP-sorted", "MLP-sorted-RAW"}
    assert info.information_pairs(models) == [("DeepSets", "DeepSets-RAW"), ("MLP", "MLP-RAW"),
                                              ("MLP-sorted", "MLP-sorted-RAW")]


def test_information_tests_compare_main_against_raw_on_the_same_portfolios_and_days():
    g = np.random.default_rng(0)
    T, P = 400, 6
    base = g.gamma(2.0, 0.5, size=(T, P))
    L = {"MLP": base, "MLP-RAW": base + 0.3, "PENet": base, "PENet-RAW": base + g.normal(0, 0.05, size=(T, P)),
         "EWMA": base + 1.0}
    cols = np.array([0, 2, 4])
    rows = info.information_tests(L, cols, 5)
    assert [(r["model"], r["benchmark"]) for r in rows] == [("MLP", "MLP-RAW"), ("PENet", "PENet-RAW")]
    assert all(r["hypothesis"] == "information" and r["h"] == 5 and r["block"] == "in-range" for r in rows)
    mlp = rows[0]
    assert mlp["mean_diff"] == pytest.approx(-0.3)  # main minus raw, over the given portfolios only
    assert mlp["loss_a"] == pytest.approx(base[:, cols].mean())
    assert mlp["verdict"] == "more accurate"  # main design decided more accurate
    assert rows[1]["verdict"] == "indistinguishable"
    assert all(r["p_holm"] >= r["p"] for r in rows)  # one Holm family


def test_tost_row_recovers_the_interval_from_the_test_statistic():
    # mean 0.001 with DM = 2 against an EWMA loss of 0.1: 1 pp with a standard error of 0.5 pp; 1,000 days give
    # floor(0.4 * 1000^(2/3)) = 40 degrees of freedom
    r = eqv.tost_row("A4", "in-range, pool 50", 5, "SetTransformer-P50", "SetTransformerPos-P50", 0.001, 2.0, 0.1,
                     1000)
    assert (r["mean_diff_pp"], r["se_pp"]) == (pytest.approx(1.0), pytest.approx(0.5))
    assert r["lo90"] == pytest.approx(1.0 - 1.6839 * 0.5, abs=1e-3)
    assert r["equivalent_2pp"] and not r["equivalent_1pp"]
    assert r["block"] == "in-range, pool 50" and r["family"] == "A4" and r["benchmark"] == "SetTransformerPos-P50"


def test_position_rows_cover_every_design_of_the_comparison():
    routes = pd.DataFrame(dict(
        hypothesis=["A4", "A4", "A4", "A4", "A4", "B2"],
        h=[1, 5, 22, 5, 5, 5],
        block=["in-range, main design"] * 3 + ["in-range, pool 50", "in-range, pool 500", "in-range, main design"],
        model=["SetTransformer"] * 3 + ["SetTransformer-P50", "SetTransformer-P500", "DeepSets"]))
    sel = eqv.position_rows(routes)
    assert len(sel) == 5 and set(sel.block) == {"in-range, main design", "in-range, pool 50", "in-range, pool 500"}
