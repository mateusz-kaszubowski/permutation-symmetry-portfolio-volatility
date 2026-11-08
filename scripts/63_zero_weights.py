"""Positions with zero weight (diagnostic of the symmetries of the target beyond the order of the assets).

The target w' Sigma w does not change when assets with zero weight are added to a portfolio. The networks are retrained
in the main design (h = 5, seed 0, every test year, tuned hyper-parameters) and applied to 100 in-range portfolios of
ten assets, as listed and with k = 1 or 5 further assets of zero weight appended (drawn at random from the other assets
of the universe, in a random position). Reported: median and 99th percentile over origins and portfolios of the absolute
change of the log variance forecast. Writes results*/main/tables/zero_weights.csv.

Usage: [PVOL_UNIVERSE=stocks] python scripts/63_zero_weights.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from pvol.config import RESULTS, TEST_YEARS  # noqa: E402
from pvol.data import load_panel  # noqa: E402
from pvol.dataset import make_split, origins_in_year  # noqa: E402
from pvol.experiment import Experiment, load_tuned_hp  # noqa: E402
from pvol.train import predict_portfolios, train_model  # noqa: E402

H, N_PORTS, KS = 5, 100, (1, 5)
MODELS = ["Linear", "MLP", "MLP-sorted", "DeepSets", "PENet", "SetTransformer", "SetGRU", "EQCov"]

if __name__ == "__main__":
    ex = Experiment("main", load_panel())
    rng = np.random.default_rng(778)
    base = [p for p in ex.portfolios if p["group"] == "N10"][:N_PORTS]
    n_assets = len(ex.panel.asset_ids)
    padded = {}
    for k in KS:
        padded[k] = []
        for p in base:
            extra = rng.choice([i for i in range(n_assets) if i not in p["ids"]], k, replace=False)
            ids, w = list(p["ids"]), list(p["weights"])
            for e in extra:
                pos = int(rng.integers(len(ids) + 1))
                ids.insert(pos, int(e))
                w.insert(pos, 0.0)
            padded[k].append(dict(ids=ids, weights=w))
    hp = load_tuned_hp()
    rows = []
    for name in MODELS:
        parts = {k: [] for k in (0,) + KS}
        for y in TEST_YEARS:
            split = make_split(ex.panel.dates, ex.panel.first_valid, y, H)
            model, _ = train_model(name, ex.panel, split, H, 0, hp=hp.get(name, {}))
            t_idx = origins_in_year(ex.panel.dates, y, H)
            parts[0].append(predict_portfolios(model, name, ex.panel, base, t_idx))
            for k in KS:
                parts[k].append(predict_portfolios(model, name, ex.panel, padded[k], t_idx))
            del model
            torch.cuda.empty_cache()
        f0 = np.concatenate(parts[0])
        for k in KS:
            d = np.abs(np.concatenate(parts[k]) - f0)
            rows.append(dict(model=name, k=k, median=np.nanmedian(d), p99=np.nanquantile(d, 0.99), max=np.nanmax(d)))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "main" / "tables" / "zero_weights.csv", index=False)
