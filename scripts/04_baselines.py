"""Targets and the forecasts of EWMA, HAR, GARCH, GJR-GARCH and DCC for every horizon and test year.

Usage: [PVOL_UNIVERSE=stocks] python scripts/04_baselines.py [--cutoff-lag 2]
--cutoff-lag 2 estimates the parameters on the data up to the end of Y-2 instead of Y-1 and writes the forecasts to
results*/main/cutoff2/ (the targets are not rewritten).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pvol.config import HORIZONS  # noqa: E402
from pvol.data import load_panel  # noqa: E402
from pvol.experiment import Experiment  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff-lag", type=int, default=1)
    lag = ap.parse_args().cutoff_lag
    ex = Experiment("main", load_panel())
    for h in HORIZONS:
        if lag == 1:
            ex.write_targets(h)
        ex.run_baselines(h, lag=lag)
