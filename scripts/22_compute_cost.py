"""Computational cost of the networks: parameters, training time per (seed, test year) run at h=5 (from the training
logs) and forecast time per 1,000 portfolios on the GPU for N = 10 and the whole universe. For the classical models of
the decision table (EWMA, GJR-GARCH, HEAVY) the time to forecast 1,000 new ten-asset portfolios at one origin on the CPU
(one core), including the estimation on the training window that a univariate model needs for every new portfolio
(measured on 50 portfolios and scaled).

Writes results*/main/tables/compute_cost.csv for the current universe (PVOL_UNIVERSE); the table of the supplementary
material is written by scripts/46_supplement_tables.py.
"""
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
    """CPU milliseconds per 1,000 new ten-asset portfolios at the first origin of 2026 (estimation included)."""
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
    out = {}
    for name in ("EWMA", "GJR", "HEAVY"):
        start = time.perf_counter()
        for q in ports:
            if name == "EWMA":
                bl.ewma_forecast(S, q, np.array([t0]))
            elif name == "GJR":
                bl.garch_portfolio(bl.portfolio_returns(R, q), fit_end, np.array([t0]), 1, o=1)
            else:
                rk = np.zeros(len(dates))
                rk[t_all] = bl.range_portfolio_var(X, P, q, t_all, fidx)[:, 0]
                bx.heavy_forecasts(bl.portfolio_returns(R, q), rk, lo, fit_end, np.array([t0]), (1,))
        out[name] = 1000 * (time.perf_counter() - start) * 1000 / n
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
    for name in (m for m in NEURAL if m != "GBM"):  # the networks and Linear (GBM runs on the CPU)
        model = build_model(name, hp.get("SetTransformer" if name == "SetTransformerPos" else name)).to(panel.device).eval()
        r = dict(model=name, params=sum(p.numel() for p in model.parameters()))
        for N in (10, panel.M):
            key = "ms_all" if N == panel.M else f"ms_{N}"
            r[key] = np.nan if name in SLOT_MODELS and N > 20 else forecast_ms(model, name, panel, split, N, gen)
        if name in tt.index:
            r.update(tt.loc[name].to_dict())
        rows.append(r)
        print(r, flush=True)
    for name, ms in classical_ms(raw).items():
        rows.append(dict(model=name, ms_10_cpu=ms))
        print(rows[-1], flush=True)
    out = RESULTS / "main" / "tables" / "compute_cost.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("written", out)
