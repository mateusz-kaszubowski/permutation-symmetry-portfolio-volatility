"""Computational cost of the networks: parameters, training time per (seed, test year) run at h=5 (from the training
logs), forecast time per 1,000 portfolios on the GPU for N = 10 and the whole universe (ms_10, ms_all) and on one CPU
core for N = 10 (ms_10_cpu). For the classical models of the decision table (EWMA, GJR-GARCH, HEAVY), on one CPU core
and per 1,000 new ten-asset portfolios at one origin: the estimation on the training window that a univariate model
needs for every new portfolio (est_10_cpu, with the range-based variance history that HEAVY needs) and the forecast
with the estimated parameters (ms_10_cpu), measured on 50 portfolios and scaled.

Writes results*/main/tables/compute_cost.csv for the current universe (PVOL_UNIVERSE).
"""
import copy
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from pvol import baselines as bl  # noqa: E402
from pvol import baselines_range as bx  # noqa: E402
from pvol.config import RESULTS, UNIVERSE_NAME  # noqa: E402
from pvol.data import load_panel  # noqa: E402
from pvol.dataset import SEQ_MARGIN, PanelGPU, make_split, year_bounds  # noqa: E402
from pvol.evaluate import NEURAL  # noqa: E402
from pvol.experiment import load_tuned_hp  # noqa: E402
from pvol.models import SEQ_MODELS, SLOT_MODELS  # noqa: E402
from pvol.train import TrainCfg, build_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs" / f"{UNIVERSE_NAME}.log"  # written by scripts/run_all.sh
B, REPS = 1000, 20
LINE = re.compile(r"\[main h=5\] (\S+) seed=(\d+) year=(\d+): val \S+ epochs (\d+) (\d+)s")


def train_times():
    rows = [LINE.match(s) for s in LOG.read_text(encoding="utf-8").splitlines()] if LOG.exists() else []
    d = pd.DataFrame([(m[1], m[2], m[3], int(m[4]), int(m[5])) for m in rows if m], columns=["model", "seed", "year", "epochs", "sec"])
    d = d.drop_duplicates(["model", "seed", "year"], keep="last")
    return d.groupby("model").agg(epochs=("epochs", "mean"), train_sec=("sec", "mean"), runs=("sec", "size"))


def to_device(x, device):
    """A model input (tensor, or dict, list or tuple of tensors) on another device."""
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_device(v, device) for v in x)
    return x


@torch.no_grad()
def forecast_ms_cpu(model, name, panel, split, gen, N=10):
    """Milliseconds per 1,000 portfolios of N assets on one CPU core (the model and its inputs copied to the CPU)."""
    t, S, w = panel.sample(B, N, split.val, gen)
    inp, _ = panel.batch(t, S, w, gru_len=TrainCfg().gru_len if name in SEQ_MODELS else 0)
    inp, cpu_model = to_device(inp, "cpu"), copy.deepcopy(model).to("cpu").eval()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for _ in range(2):  # warm-up
            cpu_model(inp)
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            cpu_model(inp)
            ts.append(time.perf_counter() - t0)
    finally:
        torch.set_num_threads(threads)
    return 1000 * float(np.median(ts))


@torch.no_grad()
def forecast_ms(model, name, panel, split, N, gen):
    """Milliseconds per 1,000 portfolios. Large portfolios are scored in chunks, as in train.predict_portfolios, because
    the pairwise tensors grow with N^2 (a single batch of 1,000 portfolios of 122 stocks would spill out of GPU memory)."""
    b = min(B, max(1, 8192 * 100 // (N * N))) if N > 10 else B
    t, S, w = panel.sample(b, N, split.val, gen)
    inp, _ = panel.batch(t, S, w, gru_len=TrainCfg().gru_len if name in SEQ_MODELS else 0)
    for _ in range(3):  # warm-up
        model(inp)
    torch.cuda.synchronize()
    ts = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        model(inp)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return 1000 * float(np.median(ts)) * B / b


def classical_ms(p, n=50, seed=0):
    """CPU milliseconds per 1,000 new ten-asset portfolios at the first origin of 2026: {model: (estimation,
    forecast)}."""
    g = np.random.default_rng(seed)
    R, S, X, P = p["R"].astype(np.float64), p["S_ewma"], p["X"], p["P"]
    names = list(p["feat_names"])
    fidx = [names.index("log_rng_1")]
    dates, fv = p["dates"], int(p["first_valid"])
    t0, fit_end = year_bounds(dates, 2026)[0], year_bounds(dates, 2025)[1]
    lo = fv + SEQ_MARGIN
    ports = [dict(ids=list(g.choice(R.shape[1], 10, replace=False)), weights=list(g.dirichlet(np.ones(10))))
             for _ in range(n)]
    t_all = np.arange(lo, t0 + 1)
    scale = 1000 * 1000 / n  # seconds for n portfolios -> milliseconds per 1,000
    out = {}
    for name in ("EWMA", "GJR", "HEAVY"):
        est = fc = 0.0
        for q in ports:
            rp = bl.portfolio_returns(R, q)
            if name == "EWMA":  # fixed decay: nothing to estimate
                start = time.perf_counter()
                bl.ewma_forecast(S, q, np.array([t0]))
                fc += time.perf_counter() - start
            elif name == "GJR":
                start = time.perf_counter()
                params = bl.fit_garch(rp[1 : fit_end + 1], o=1)
                mid = time.perf_counter()
                nxt = bl.garch_filter(rp[1:], params)
                bl.garch_multistep(nxt[np.array([t0]) - 1], params, 1)
                est, fc = est + mid - start, fc + time.perf_counter() - mid
            else:
                start = time.perf_counter()
                rk = np.zeros(len(dates))
                rk[t_all] = bl.range_portfolio_var(X, P, q, t_all, fidx)[:, 0]
                params = bx.heavy_fit(rp, rk, lo, fit_end)
                mid = time.perf_counter()
                bx.heavy_forecasts(rp, rk, lo, fit_end, np.array([t0]), (1,), params)
                est, fc = est + mid - start, fc + time.perf_counter() - mid
        out[name] = (est * scale if name != "EWMA" else np.nan, fc * scale)
    return out


if __name__ == "__main__":
    raw = load_panel()
    panel = PanelGPU(raw)
    split = make_split(panel.dates, panel.first_valid, 2026, 5)
    gen = torch.Generator(device=panel.device).manual_seed(0)
    panel.fit_scalers(split.train, torch.Generator(device=panel.device).manual_seed(0))
    hp = load_tuned_hp()
    tt = train_times()
    rows = []
    for name in NEURAL:  # the networks and Linear
        model = build_model(name, hp.get("SetTransformer" if name == "SetTransformerPos" else name)).to(panel.device).eval()
        r = dict(model=name, params=sum(p.numel() for p in model.parameters()))
        for N in (10, panel.M):
            key = "ms_all" if N == panel.M else f"ms_{N}"
            r[key] = np.nan if name in SLOT_MODELS and N > 20 else forecast_ms(model, name, panel, split, N, gen)
        r["ms_10_cpu"] = forecast_ms_cpu(model, name, panel, split, gen)
        if name in tt.index:
            r.update(tt.loc[name].to_dict())
        rows.append(r)
        print(r, flush=True)
    for name, (est, fc) in classical_ms(raw).items():
        rows.append(dict(model=name, est_10_cpu=est, ms_10_cpu=fc))
        print(rows[-1], flush=True)
    out = RESULTS / "main" / "tables" / "compute_cost.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("written", out)
