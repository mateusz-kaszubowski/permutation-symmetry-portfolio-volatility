"""Symmetry with the architecture held fixed: the Set Transformer with a learned embedding of the input slot
(SetTransformerPos, not invariant), trained with the settings of the Set Transformer.

main:  main design (fresh random portfolios in random order), h = 1, 5, 22.
pool:  fixed pools of 50 and 500 portfolios with a fixed asset order (tags -P50, -P500) and the same pools in a new
       random order in every draw (tags -P50s, -P500s), h = 5, as in the training on fixed pools.

Usage: [PVOL_UNIVERSE=stocks] python scripts/59_symmetry_ablation.py main pool
Resumable: finished (tag, seed) pairs are skipped.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pvol.config import HORIZONS, SEEDS  # noqa: E402
from pvol.data import load_panel  # noqa: E402
from pvol.experiment import Experiment, load_tuned_hp  # noqa: E402
from pvol.train import TrainCfg  # noqa: E402

NAME = "SetTransformerPos"

if __name__ == "__main__":
    todo = sys.argv[1:] or ["main", "pool"]
    hp = load_tuned_hp()["SetTransformer"]
    ex = Experiment("main", load_panel())
    for e in todo:
        for seed in SEEDS:
            if e == "main":
                for h in HORIZONS:
                    ex.run_nn(NAME, h, [seed], hp=hp)
            elif e == "pool":
                for P in (50, 500):
                    ex.run_nn(NAME, 5, [seed], hp=hp, cfg=TrainCfg(portfolio_pool=P), tag=f"{NAME}-P{P}")
                    ex.run_nn(NAME, 5, [seed], hp=hp, cfg=TrainCfg(portfolio_pool=P, pool_shuffle=True),
                              tag=f"{NAME}-P{P}s")
            else:
                raise SystemExit(f"unknown experiment {e}")
        print(f"{e} finished", flush=True)
