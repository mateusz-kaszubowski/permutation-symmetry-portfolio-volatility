"""Forecast evaluation: losses, Diebold-Mariano tests, VaR backtests, volatility targeting."""
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .config import RESULTS, SEEDS
from .portfolios import load

# LogHAR-X and HEAVY: range-based benchmarks (scripts/26_range_benchmarks.py)
CLASSICAL = ["EWMA", "HAR", "LogHAR-X", "HEAVY", "GARCH", "GJR", "DCC", "DCCNL"]
# Linear: learned benchmark on the information of the networks
NEURAL = ["Linear", "MLP", "MLP-sorted", "GRU", "SetTransformerPos", "DeepSets", "PENet", "SetTransformer",
          "SetGRU", "EQCov"]
# MLP-sorted is invariant except for ties in the weights (equal-weighted portfolios)
INVARIANT = {"Linear", "MLP-sorted", "DeepSets", "PENet", "SetTransformer", "SetGRU", "EQCov"}
Y_FLOOR = 1e-12


# loading
def load_run(exp, h, seeds=SEEDS):
    """Targets, origins, portfolios and forecasts (variance units). NN forecasts: per seed and seed-ensemble.

    seeds: the seeds to load, by default the five seeds of every ensemble (the repetition with ten seeds stores seeds 5-9 of
    the stock universe under the same tags); None loads every seed on disk."""
    d = RESULTS / exp / f"h{h}"
    y = np.load(d / "targets.npy")
    origins = np.load(d / "origins.npy")
    ports = load(RESULTS / exp / "portfolios.json")
    F, F_seed = {}, {}
    for f in sorted(glob.glob(str(d / "preds" / "*.npy"))):
        stem = Path(f).stem
        if stem.endswith(("__perm", ".tmp")):  # permuted forecasts; an unfinished write
            continue
        m = re.match(r"(.+)__s(\d+)$", stem)
        if m is None:
            F[stem] = np.exp(np.load(f).astype(np.float64))
        elif seeds is None or int(m.group(2)) in seeds:
            F_seed.setdefault(m.group(1), {})[int(m.group(2))] = np.exp(np.load(f).astype(np.float64))
    for name, runs in F_seed.items():
        F[name] = np.mean(np.stack(list(runs.values())), 0)  # ensemble = average variance forecast over seeds
    return dict(y=y, origins=origins, ports=ports, F=F, F_seed=F_seed)


# losses
def qlike(y, f):
    r = np.maximum(y, Y_FLOOR) / f
    return r - np.log(r) - 1.0


def mse(y, f):
    return (y - f) ** 2


def group_index(ports):
    g = pd.Series([p["group"] for p in ports])
    return {k: np.where(g == k)[0] for k in g.unique()}


def daily_loss(L, cols):
    """Cross-sectional average over the portfolios in cols -> (T,) daily loss series."""
    return np.nanmean(L[:, cols], axis=1)


# Diebold-Mariano tests of equal accuracy on a daily loss differential series
def ewc_df(T):
    """Degrees of freedom of the fixed-smoothing test: the number of cosine projections, floor(0.4 T^(2/3))."""
    return int(np.floor(0.4 * T ** (2 / 3)))


def dm_test(d, h=None):
    """Two-sided Diebold-Mariano test of E[d]=0 with a fixed-smoothing (EWC) long-run variance: nu = floor(0.4 T^(2/3))
    cosine projections and a t distribution with nu degrees of freedom (Lazarus, Lewis, Stock and Watson 2018). Its size
    is close to nominal also for the autocorrelated differentials of overlapping h-day targets, so the same test is used
    at every horizon (h is accepted for symmetry with dm_test_nw). Returns (stat, p-value); the standard error of the
    mean differential is mean / stat."""
    d = np.asarray(d, dtype=np.float64)
    d = d[np.isfinite(d)]
    T = len(d)
    nu = ewc_df(T)
    t = np.arange(1, T + 1)
    cos = np.cos(np.pi * np.arange(1, nu + 1)[:, None] * (t[None, :] - 0.5) / T)
    lam = np.sqrt(2 / T) * cos @ (d - d.mean())
    stat = np.sqrt(T) * d.mean() / np.sqrt(np.mean(lam ** 2))
    return stat, 2 * stats.t.sf(abs(stat), df=nu)


def dm_test_nw(d, h):
    """Two-sided DM test of E[d]=0 with a Newey-West long-run variance and the HLN correction (alternative test);
    returns (stat, p-value).

    Long-run variance: Newey-West, Bartlett kernel, lag = max(h, floor(4 (T/100)^(2/9))) to cover the MA(h-1)
    structure of overlapping multi-day targets. Harvey, Leybourne and Newbold (1997) small-sample correction.
    """
    d = np.asarray(d, dtype=np.float64)
    d = d[np.isfinite(d)]
    T = len(d)
    dc = d - d.mean()
    lag = max(h, int(np.floor(4 * (T / 100) ** (2 / 9))))
    lrv = dc @ dc / T
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / T
    stat = d.mean() / np.sqrt(lrv / T)
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat *= hln
    p = 2 * stats.t.sf(abs(stat), df=T - 1)
    return stat, p


# block bootstrap
def bootstrap_block(T, h):
    """Mean block length of the stationary bootstrap: T^(1/3), at least h (the loss differentials of h-day targets
    are autocorrelated up to lag h - 1) and at least 5."""
    return max(5, h, int(round(T ** (1 / 3))))


# volatility targeting
VT_TARGET = 0.10  # target volatility per year
VT_LEVERAGE = 2.0  # largest exposure
MONTH = 21


def vol_targeting(r, f, origins, h, target=VT_TARGET, cap=VT_LEVERAGE):
    """r: (T_all, P) daily returns; f: (T, P) annualized variance forecasts at `origins`. The exposure
    e = min(target / sqrt(f), cap) is reset every h origins and held for h days. Returns the daily managed returns, the
    units of exposure traded per day (on the first day after a reset; none for the first position) and the share of
    capped resets per portfolio."""
    reb = np.arange(0, len(origins), h)
    e = np.minimum(target / np.sqrt(f[reb]), cap)  # (resets, P)
    trade = np.abs(np.diff(e, axis=0, prepend=e[:1]))
    ret, units = [], []
    for k, t in enumerate(origins[reb]):
        block = r[t + 1 : t + 1 + h] * e[k]
        u = np.zeros_like(block)
        u[0] = trade[k]
        ret.append(block)
        units.append(u)
    return np.concatenate(ret), np.concatenate(units), (e >= cap).mean(0)


def targeting_loss(g, target=VT_TARGET):
    """Squared log deviation of the realized volatility of each complete month of g (days x portfolios) from the
    target, averaged over the portfolios: one value per month."""
    n = (len(g) // MONTH) * MONTH
    mv = np.sqrt((g[:n].reshape(-1, MONTH, g.shape[1]) ** 2).mean(1) * 252)
    return (np.log(mv / target) ** 2).mean(1)


# VaR backtests (h = 1)
def kupiec_pof(hits, alpha):
    n, x = len(hits), int(hits.sum())
    pi = x / n
    if x in (0, n):
        ll1 = 0.0
    else:
        ll1 = x * np.log(pi) + (n - x) * np.log(1 - pi)
    ll0 = x * np.log(alpha) + (n - x) * np.log(1 - alpha)
    lr = -2 * (ll0 - ll1)
    return lr, stats.chi2.sf(lr, 1)


def christoffersen_ind(hits):
    h = hits.astype(int)
    a, b = h[:-1], h[1:]
    n00 = np.sum((a == 0) & (b == 0)); n01 = np.sum((a == 0) & (b == 1))
    n10 = np.sum((a == 1) & (b == 0)); n11 = np.sum((a == 1) & (b == 1))
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1); p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def ll(q, k0, k1):
        return (k0 * np.log(1 - q) if k0 else 0.0) + (k1 * np.log(q) if k1 else 0.0)

    lr = -2 * (ll(p, n00 + n10, n01 + n11) - ll(p01, n00, n01) - ll(p11, n10, n11))
    return lr, stats.chi2.sf(lr, 1)


def var_backtest(r_next, f, alpha):
    """Gaussian VaR at level alpha from variance forecast f; per-portfolio Kupiec and Christoffersen CC tests."""
    q = stats.norm.ppf(alpha)
    res = []
    for j in range(r_next.shape[1]):
        if not np.all(np.isfinite(f[:, j])):
            continue
        hits = r_next[:, j] < q * np.sqrt(f[:, j])
        lr_uc, p_uc = kupiec_pof(hits, alpha)
        lr_ind, _ = christoffersen_ind(hits)
        p_cc = stats.chi2.sf(lr_uc + lr_ind, 2)
        res.append((hits.mean(), p_uc, p_cc))
    res = np.array(res)
    return dict(hit_rate=res[:, 0].mean(), rej_uc=(res[:, 1] < 0.05).mean(), rej_cc=(res[:, 2] < 0.05).mean())
