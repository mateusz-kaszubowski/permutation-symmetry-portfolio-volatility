"""DCC-NL (Engle, Ledoit and Wolf, 2019): DCC with the correlation target from nonlinear shrinkage (Ledoit and Wolf,
2020). Forecasts saved next to the other classical benchmarks.

Usage: [PVOL_UNIVERSE=stocks] python scripts/04c_shrinkage.py [--cutoff-lag 2]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402

from pvol import baselines as bl  # noqa: E402
from pvol.config import HORIZONS, RESULTS, TEST_YEARS  # noqa: E402
from pvol.data import load_panel  # noqa: E402
from pvol.dataset import fit_end, origins_in_year  # noqa: E402
from pvol.experiment import classical_preds_dir  # noqa: E402
from pvol.portfolios import load  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff-lag", type=int, default=1)
    lag = ap.parse_args().cutoff_lag
    out = {h: classical_preds_dir(h, lag) for h in HORIZONS}
    for d in out.values():
        d.mkdir(parents=True, exist_ok=True)
        (d.parent / "info").mkdir(parents=True, exist_ok=True)
    p = load_panel()
    R = p["R"].astype(np.float64)
    dates = p["dates"]
    ports = load(RESULTS / "main" / "portfolios.json")
    preds = {h: [] for h in HORIZONS}
    for y in TEST_YEARS:
        t0 = time.time()
        dcc = bl.DCC().fit(R, fit_end(dates, y, lag), n_jobs=6, target="nls")
        for h in HORIZONS:
            t_idx = origins_in_year(dates, y, h)
            preds[h].append(bl.dcc_portfolio_forecasts(dcc, ports, t_idx, h))
            (out[h].parent / "info" / f"DCCNL__y{y}.json").write_text(json.dumps(dict(a=dcc.a, b=dcc.b)))
        print(f"year {y}: DCC-NL a={dcc.a:.4f} b={dcc.b:.4f}  {time.time() - t0:.0f}s", flush=True)
    for h, v in preds.items():
        np.save(out[h] / "DCCNL.npy",
                np.log(np.maximum(np.concatenate(v), 1e-12)).astype(np.float32))
    print("done")
