"""Per-asset volatility network with the EWMA correlation (K15).

K15 (tags VolCorr-asset, VolCorr): w' D R_ewma D w with D = diag(sigma_ewma * exp(delta)) and delta from an MLP shared
    across assets that sees only the features of each asset (src/pvol/models.py, VolCorr). VolCorr-asset is trained on
    single assets (a univariate volatility model combined with the EWMA correlation), VolCorr on the portfolios of the
    main design. Training protocol of the main design; h = 1, 5, 22, seeds 0-4.
tune: the same budget as the networks (scripts/03_tune.py): four widths on the tuning fold (training up to the end of
    2016, validation 2017-2018, h = 5, seed 0), chosen separately for the two variants on the ETF universe and used for
    both universes (results/tuning/volcorr_hp.json).
The tests are in scripts/57_volcorr_tests.py.

Usage: [PVOL_UNIVERSE=stocks] python scripts/56_volcorr.py [tune] [train]
Resumable: finished (tag, seed) pairs are skipped; forecasts of another width are retrained.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch  # noqa: E402

from pvol.config import HORIZONS, ROOT, SEEDS, UNIVERSE_NAME  # noqa: E402
from pvol.data import load_panel  # noqa: E402
from pvol.dataset import SEQ_MARGIN, PanelGPU, Split, year_bounds  # noqa: E402
from pvol.experiment import Experiment  # noqa: E402
from pvol.models import MODELS  # noqa: E402
from pvol.train import TrainCfg, train_model  # noqa: E402

GRID = [dict(hidden=(32, 32)), dict(hidden=(64, 64)), dict(hidden=(128, 128)), dict(hidden=(64, 64, 64))]
VARIANTS = {"VolCorr-asset": dict(n_min=1, n_max=1), "VolCorr": {}}
HP_FILE = ROOT / "results" / "tuning" / "volcorr_hp.json"  # tuned on the ETF universe


def tune():
    panel = PanelGPU(load_panel())
    h = 5
    v0, v1 = year_bounds(panel.dates, 2017)[0], year_bounds(panel.dates, 2018)[1]
    split = Split(train=(panel.first_valid + SEQ_MARGIN, v0 - 1 - h), val=(v0, v1 - h))
    best = {}
    for tag, cfg in VARIANTS.items():
        for hp in GRID:
            model, info = train_model("VolCorr", panel, split, h, seed=0, cfg=TrainCfg(**cfg), hp=hp)
            print(f"{tag} {hp}: val {info['best_val']:.4f}", flush=True)
            if tag not in best or info["best_val"] < best[tag][1]:
                best[tag] = (hp, info["best_val"])
            del model
            torch.cuda.empty_cache()
    HP_FILE.write_text(json.dumps({k: v[0] for k, v in best.items()}, indent=1))


def n_params(hp):
    return sum(p.numel() for p in MODELS["VolCorr"](**hp).parameters())


if __name__ == "__main__":
    todo = sys.argv[1:] or ["tune", "train"]
    if "tune" in todo and UNIVERSE_NAME == "etf" and not HP_FILE.exists():
        tune()
    if "train" in todo:
        hps = json.loads(HP_FILE.read_text())
        ex = Experiment("main", load_panel())
        for h in HORIZONS:
            for tag, cfg in VARIANTS.items():
                for seed in SEEDS:  # forecasts of another width than the tuned one are trained again
                    info = ex.hdir(h) / "info" / f"{tag}__s{seed}__y2020.json"
                    pred = ex.hdir(h) / "preds" / f"{tag}__s{seed}.npy"
                    if pred.exists() and info.exists() and json.loads(info.read_text())["n_params"] != n_params(hps[tag]):
                        pred.unlink()
                for seed in SEEDS:
                    ex.run_nn("VolCorr", h, [seed], hp=hps[tag], cfg=TrainCfg(**cfg), tag=tag)
    print("VolCorr finished", flush=True)
