"""The length of the sample and the number of forecast origins per test year and horizon.

Writes results*/descriptives/sample.csv and origins_per_year.csv (the latter from the origins of the main experiment,
results*/main/h*/origins.npy, when they exist). Usage: [PVOL_UNIVERSE=stocks] python scripts/07_descriptives.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pvol.config import HORIZONS, RESULTS  # noqa: E402
from pvol.data import load_panel  # noqa: E402


def sample_tables(dates, origins):
    """Length of the sample, and the number of forecast origins per calendar year for every horizon (origins: dict of
    index arrays into dates by horizon)."""
    dates = np.asarray(dates).astype(str)
    sample = pd.DataFrame([dict(first_date=dates[0], last_date=dates[-1], n_days=len(dates))])
    years = np.array([int(d[:4]) for d in dates])
    per_year = pd.DataFrame([dict(h=h, year=int(y), n=int(n)) for h, o in origins.items()
                             for y, n in zip(*np.unique(years[o], return_counts=True))], columns=["h", "year", "n"])
    return sample, per_year


if __name__ == "__main__":
    p = load_panel()
    out = RESULTS / "descriptives"
    out.mkdir(parents=True, exist_ok=True)
    origins = {h: np.load(f) for h in HORIZONS if (f := RESULTS / "main" / f"h{h}" / "origins.npy").exists()}
    sample, per_year = sample_tables(p["dates"], origins)
    sample.to_csv(out / "sample.csv", index=False)
    per_year.to_csv(out / "origins_per_year.csv", index=False)
    print(sample.to_string(index=False))
    print(per_year.pivot(index="year", columns="h", values="n").to_string())
