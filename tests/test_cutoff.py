"""Estimation cutoff of the classical models: with lag 2 the parameters for test year Y use no observation after the
end of Y-2, and the forecasts are written to a folder of their own."""
import numpy as np
import pandas as pd
import pytest

from conftest import load_script
from pvol import baselines as bl
from pvol import baselines_range as bx
from pvol.dataset import fit_end, fit_origins, year_bounds
from pvol.experiment import classical_preds_dir


def toy_dates(years=range(2016, 2021), per_year=60):
    return np.array([f"{y}-{1 + d // 28:02d}-{1 + d % 28:02d}" for y in years for d in range(per_year)])


def test_fit_end_is_the_last_day_of_the_year_lag_years_before():
    dates = toy_dates()
    assert fit_end(dates, 2020) == year_bounds(dates, 2019)[1]  # the main design: data up to the end of Y-1
    assert fit_end(dates, 2020, lag=2) == year_bounds(dates, 2018)[1]
    assert fit_end(dates, 2020, lag=2) == 179  # 2016-2018, 60 days each


def test_fit_origins_keep_the_targets_inside_the_estimation_sample():
    for h in (1, 5, 22):
        idx = fit_origins(30, 179, h)
        assert idx[0] == 30 and idx[-1] + h == 179  # the h-day target of the last origin ends on the cutoff day


def test_classical_forecasts_of_another_cutoff_go_to_their_own_folder(tmp_path, monkeypatch):
    import pvol.experiment as ex

    monkeypatch.setattr(ex, "RESULTS", tmp_path)
    assert classical_preds_dir(5) == tmp_path / "main" / "h5" / "preds"
    assert classical_preds_dir(5, lag=2) == tmp_path / "main" / "cutoff2" / "h5" / "preds"


def perturb_after(a, end, rng):
    b = a.copy()
    b[end + 1:] = rng.standard_normal(b[end + 1:].shape) * 0.05
    return b


def test_parameters_do_not_depend_on_data_after_the_cutoff(rng):
    dates = toy_dates(range(2014, 2021), per_year=120)
    end, h, lo = fit_end(dates, 2020, lag=2), 5, 30
    R = rng.standard_normal((len(dates), 4)) * 0.01
    R2 = perturb_after(R, end, rng)
    p = dict(ids=[0, 2, 3], weights=[0.5, 0.3, 0.2])
    rp, rp2 = bl.portfolio_returns(R, p), bl.portfolio_returns(R2, p)
    t = np.arange(end + 130, end + 140)  # origins in the test year
    # HAR: the regression coefficients
    assert np.allclose(bl.har_forecast(rp, fit_origins(lo, end, h), t, h)[1],
                       bl.har_forecast(rp2, fit_origins(lo, end, h), t, h)[1])
    # GARCH and GJR-GARCH: the estimated parameters
    for o in (0, 1):
        assert np.allclose(bl.garch_portfolio(rp, end, t, h, o=o)[1], bl.garch_portfolio(rp2, end, t, h, o=o)[1])
    # DCC: the correlation dynamics
    a, b = bl.DCC().fit(R, end, n_jobs=1), bl.DCC().fit(R2, end, n_jobs=1)
    assert np.isclose(a.a, b.a) and np.isclose(a.b, b.b)


def test_heavy_is_estimated_on_the_sample_up_to_the_cutoff(rng, monkeypatch):
    T, end, lo = 600, 400, 30
    rp = rng.standard_normal(T) * 0.01
    rk = rp ** 2 + 1e-6
    seen = []
    fit = bx._fit_heavy

    def spy(target, driver, init):
        seen.append(len(target))
        return fit(target, driver, init)

    monkeypatch.setattr(bx, "_fit_heavy", spy)
    bx.heavy_forecasts(rp, rk, lo, end, np.arange(450, 460), (1, 5))
    assert seen and all(n <= end + 1 - lo for n in seen)


def test_equal_cutoff_comparisons(tmp_path):
    """Every network against the best classical model under the other cutoff: one family for the symmetric networks
    (as in the main comparison) and one for the MLP, the GRU and Linear."""
    eq = load_script("66_equal_cutoff.py")
    rng = np.random.default_rng(0)
    T, n = 300, 12
    y = np.exp(rng.normal(-9, 0.5, (T, n)))
    ports = [dict(group="N10") for _ in range(n)]
    good = y * np.exp(rng.normal(0, 0.05, (T, n)))
    bad = y * np.exp(rng.normal(0.6, 0.05, (T, n)))
    nets = {m: good for m in eq.SYMMETRIC + eq.OTHER}
    classical = {"EWMA": bad, "HAR": bad * 1.1, "HEAVY": bad * 0.95}
    rows = eq.compare_h(y, ports, nets, classical, h=1)
    d = pd.DataFrame(rows)
    assert set(d.benchmark) == {"HEAVY"}  # the classical model with the lowest average loss
    assert set(d[d.hypothesis == "D3"].model) == set(eq.SYMMETRIC)
    assert set(d[d.hypothesis == "D3b"].model) == set(eq.OTHER)
    assert (d.mean_diff < 0).all() and d.p.notna().all()
    lv = eq.best_levels(y, ports, classical, h=1)
    assert lv["model"] == "HEAVY" and lv["qlike_rel_ewma"] < 1


if __name__ == "__main__":
    pytest.main([__file__])


def test_model_inputs_move_to_the_cpu_for_timing():
    import torch

    cc = load_script("22_compute_cost.py")
    x = {"a": torch.zeros(2), "b": (torch.ones(1), [torch.ones(3)]), "n": 4}
    y = cc.to_device(x, "cpu")
    assert y["b"][1][0].device.type == "cpu" and isinstance(y["b"], tuple) and y["n"] == 4
