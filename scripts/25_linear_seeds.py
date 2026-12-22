"""Linear model and ten seeds.

linear: the linear benchmark on the information of the networks (model Linear), main design, h = 1, 5, 22, 5 seeds.
seeds:  seeds 5-9 of the main networks at h = 1 (stock universe: also the 8-ordering averaging tags MLP-TTA, GRU-TTA;
        PVOL_UNIVERSE=stocks54: the networks of the 54-stock subsample).

Usage: [PVOL_UNIVERSE=stocks|stocks54] python scripts/25_linear_seeds.py linear seeds
Resumable: finished (tag, seed) pairs are skipped.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pvol.config import SEEDS  # noqa: E402
from pvol.config import UNIVERSE_NAME  # noqa: E402
from pvol.data import load_panel  # noqa: E402
from pvol.experiment import Experiment, load_tuned_hp  # noqa: E402

NETS = ["MLP", "GRU", "DeepSets", "PENet", "SetTransformer", "SetGRU", "EQCov"]

if __name__ == "__main__":
    todo = sys.argv[1:] or ["linear", "seeds"]
    hp = load_tuned_hp()
    hp["Linear"] = {}
    ex = Experiment("main", load_panel())
    for e in todo:
        if e == "linear":
            for h in (1, 5, 22):
                ex.run_nn("Linear", h, list(SEEDS), hp={})
        elif e == "seeds":
            for seed in range(len(SEEDS), 10):
                for m in NETS:
                    ex.run_nn(m, 1, [seed], hp=hp[m])
                if UNIVERSE_NAME == "stocks":
                    for m in ("MLP", "GRU"):
                        ex.run_nn(m, 1, [seed], hp=hp[m], tag=f"{m}-TTA", tta_k=8)
        else:
            raise SystemExit(f"unknown experiment {e}")
        print(f"{e} finished", flush=True)
