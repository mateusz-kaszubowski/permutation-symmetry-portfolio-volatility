"""Experiment runners: expanding-window refits (one per test year), predictions saved per model/seed."""
import json
import os
import time

import numpy as np
import torch

from . import baselines as bl
from .config import RESULTS, TEST_YEARS
from .dataset import SEQ_MARGIN, PanelGPU, fit_end, fit_origins, make_split, origins_in_year
from .portfolios import load, make_eval_portfolios, save
from .train import predict_portfolios, realized_targets, train_model

TUNED_HP = RESULTS / "tuning" / "best_hp.json"


def classical_preds_dir(h, lag=1):
    """Folder of the classical forecasts: next to the network forecasts for the main cutoff (end of Y-1), in a folder
    of its own for an earlier cutoff."""
    base = RESULTS / "main" if lag == 1 else RESULTS / "main" / f"cutoff{lag}"
    return base / f"h{h}" / "preds"


def save_atomic(path, arr):
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


class Experiment:
    """exp='main': all assets of the universe, evaluated on the portfolios of portfolios.make_eval_portfolios."""

    def __init__(self, name, panel_np, device="cuda"):
        self.name = name
        self.np = panel_np
        self.dir = RESULTS / name
        (self.dir / "tables").mkdir(parents=True, exist_ok=True)
        if name != "main":
            raise ValueError(name)
        path = self.dir / "portfolios.json"
        if not path.exists():
            save(make_eval_portfolios(panel_np["tickers"]), path)
        self.portfolios = load(path)
        self.perm_portfolios = self._perm_set()
        self.panel = PanelGPU(panel_np, device=device)

    def _perm_set(self, group="N10", n_ports=100, n_perm=5, seed=777):
        """The same portfolios with the assets listed in n_perm different orders (for permutation-consistency)."""
        path = self.dir / "perm_portfolios.json"
        if path.exists():
            return load(path)
        rng = np.random.default_rng(seed)
        base = [(j, p) for j, p in enumerate(self.portfolios) if p["group"] == group][:n_ports]
        out = []
        for k in range(n_perm):
            for j, p in base:
                o = rng.permutation(len(p["ids"]))
                out.append(dict(group=p["group"], src=j, perm=k, ids=[p["ids"][i] for i in o],
                                weights=[p["weights"][i] for i in o]))
        save(out, path)
        return out

    def hdir(self, h):
        d = self.dir / f"h{h}"
        (d / "preds").mkdir(parents=True, exist_ok=True)
        (d / "info").mkdir(parents=True, exist_ok=True)
        return d

    def origins(self, h, years=TEST_YEARS):
        return np.concatenate([origins_in_year(self.panel.dates, y, h) for y in years])

    def write_targets(self, h):
        d = self.hdir(h)
        t_idx = self.origins(h)
        np.save(d / "origins.npy", t_idx)
        np.save(d / "targets.npy", realized_targets(self.panel, self.portfolios, t_idx, h))
        return t_idx

    # neural networks
    def run_nn(self, name, h, seeds, hp=None, cfg=None, years=TEST_YEARS, tag=None, skip_existing=True, tta_k=0):
        d = self.hdir(h)
        tag = tag or name
        for seed in seeds:
            out = d / "preds" / f"{tag}__s{seed}.npy"
            if skip_existing and out.exists():
                continue
            parts, perm_parts = [], []
            for y in years:
                split = make_split(self.panel.dates, self.panel.first_valid, y, h)
                model, info = train_model(name, self.panel, split, h, seed, cfg=cfg, hp=hp)
                t_idx = origins_in_year(self.panel.dates, y, h)
                parts.append(predict_portfolios(model, name, self.panel, self.portfolios, t_idx, tta_k=tta_k))
                perm_parts.append(predict_portfolios(model, name, self.panel, self.perm_portfolios, t_idx, tta_k=tta_k))
                info.update(year=y, tag=tag)
                (d / "info" / f"{tag}__s{seed}__y{y}.json").write_text(json.dumps(info))
                print(f"[{self.name} h={h}] {tag} seed={seed} year={y}: val {info['best_val']:.4f} "
                      f"epochs {info['epochs']} {info['seconds']:.0f}s", flush=True)
                del model
                torch.cuda.empty_cache()
            # the forecast file marks the run as finished, so it is written last and atomically
            save_atomic(d / "preds" / f"{tag}__s{seed}__perm.npy", np.concatenate(perm_parts).astype(np.float32))
            save_atomic(out, np.concatenate(parts).astype(np.float32))

    # classical benchmarks
    def run_baselines(self, h, years=TEST_YEARS, which=("EWMA", "HAR", "GARCH", "GJR", "DCC"), lag=1):
        """Classical forecasts with parameters estimated on the data up to the end of test year - lag."""
        out = classical_preds_dir(h, lag)
        out.mkdir(parents=True, exist_ok=True)
        info = out.parent / "info"
        info.mkdir(parents=True, exist_ok=True)
        R = self.np["R"].astype(np.float64)
        S = self.np["S_ewma"]
        dates = self.panel.dates
        fv = self.panel.first_valid
        preds = {k: [] for k in which}
        for y in years:
            t0 = time.time()
            t_idx = origins_in_year(dates, y, h)
            end = fit_end(dates, y, lag)
            fit_idx = fit_origins(fv + SEQ_MARGIN, end, h)
            rps = [bl.portfolio_returns(R, p) for p in self.portfolios]
            if "EWMA" in which:
                preds["EWMA"].append(np.column_stack([bl.ewma_forecast(S, p, t_idx) for p in self.portfolios]))
            if "HAR" in which:
                preds["HAR"].append(np.column_stack([bl.har_forecast(rp, fit_idx, t_idx, h)[0] for rp in rps]))
            if "GARCH" in which:
                preds["GARCH"].append(bl.run_garch_many(R, self.portfolios, end, t_idx, h))
            if "GJR" in which:
                preds["GJR"].append(bl.run_garch_many(R, self.portfolios, end, t_idx, h, o=1))
            if "DCC" in which:
                dcc = bl.DCC().fit(R, end)
                preds["DCC"].append(bl.dcc_portfolio_forecasts(dcc, self.portfolios, t_idx, h))
                (info / f"DCC__y{y}.json").write_text(json.dumps(dict(a=dcc.a, b=dcc.b)))
            print(f"[{self.name} h={h}] baselines year={y} {time.time() - t0:.0f}s", flush=True)
        for k, v in preds.items():
            np.save(out / f"{k}.npy", np.log(np.maximum(np.concatenate(v), 1e-12)).astype(np.float32))


def load_tuned_hp():
    return json.loads(TUNED_HP.read_text()) if TUNED_HP.exists() else {}
