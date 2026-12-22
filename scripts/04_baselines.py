"""Targets and the forecasts of EWMA, HAR, GARCH, GJR-GARCH and DCC for every horizon and test year."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pvol.config import HORIZONS  # noqa: E402
from pvol.data import load_panel  # noqa: E402
from pvol.experiment import Experiment  # noqa: E402

if __name__ == "__main__":
    ex = Experiment("main", load_panel())
    for h in HORIZONS:
        ex.write_targets(h)
        ex.run_baselines(h)
