"""Holm correction over the families of the hypotheses (after all test scripts, before the tables).

A family holds all comparisons of one hypothesis across the horizons, the training conditions and both universes
(ETF and stocks); the 54-stock subsample forms families of its own. Comparisons on another block of portfolios
(larger portfolios, long-short, structured allocations, unseen assets) and on a sample without a test year are separate
families. Rows marked as auxiliary, reference or descriptive, and the differences between training conditions (A1d, A2d,
B1b), are reported without a verdict (p_holm = p, verdict 'descriptive').

Every hypothesis file of every universe is rewritten in place: p_holm and verdict of each row are replaced (the raw
p-values come from the main Diebold-Mariano test of the scripts that wrote the files).

Usage: python scripts/60_holm_families.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("hyp", Path(__file__).with_name("15_hypotheses.py"))
hyp = importlib.util.module_from_spec(_spec)
sys.argv = sys.argv[:1]
_spec.loader.exec_module(hyp)

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {"two universes": [ROOT / "results", ROOT / "results_stocks"], "54 stocks": [ROOT / "results_stocks54"]}
FILES = sorted({f.name for r in sum(GROUPS.values(), []) for f in (r / "main" / "tables").glob("hypotheses*.csv")}
               | {"economic_tests.csv", "voltarget_costs_tests.csv"})
DESCRIPTIVE = ("A1d", "A2d", "B1b")


def descriptive(label):
    return label in DESCRIPTIVE or any(k in label for k in ("aux", "descriptive", "reference"))


def portfolio_block(block):
    """The block of evaluation portfolios: training conditions after a comma (pool, raw inputs, ...) and the training
    condition labels of K4 belong to the in-range block; a sample without a test year stays separate."""
    if not isinstance(block, str):
        return "in-range"
    if "excl." in block:
        return block
    b = block.split(",")[0].strip()
    return "in-range" if b in ("main design", "pool 50", "raw inputs") else b


if __name__ == "__main__":
    for group, roots in GROUPS.items():
        frames = {}
        for root in roots:
            for fname in FILES:
                f = root / "main" / "tables" / fname
                if f.exists():
                    frames[(root, fname)] = pd.read_csv(f)
        keys = []
        for (root, fname), d in frames.items():
            blocks = d["block"] if "block" in d.columns else pd.Series([np.nan] * len(d))
            keys.append(pd.DataFrame({"src": [(root, fname)] * len(d), "row": np.arange(len(d)),
                                      "family": [(fname, hy, portfolio_block(b)) for hy, b in zip(d.hypothesis, blocks)],
                                      "p": d.p.values, "mean_diff": d.mean_diff.values,
                                      "descr": [descriptive(str(hy)) for hy in d.hypothesis]}))
        if not keys:
            continue
        allrows = pd.concat(keys, ignore_index=True)
        allrows["p_holm"] = allrows["p"]
        allrows["verdict"] = "descriptive"
        tested = ~allrows.descr & allrows.p.notna()
        for fam, idx in allrows[tested].groupby("family").groups.items():
            adj = hyp.holm(allrows.loc[idx, "p"].values)
            allrows.loc[idx, "p_holm"] = adj
            allrows.loc[idx, "verdict"] = [hyp.verdict(m, a) for m, a in zip(allrows.loc[idx, "mean_diff"], adj)]
        allrows.loc[allrows.descr & allrows.p.isna(), "verdict"] = "--"
        for src, g in allrows.groupby("src"):
            d = frames[src]
            d.loc[g.row.values, "p_holm"] = g.p_holm.values
            d["verdict"] = d["verdict"].astype(object)
            d.loc[g.row.values, "verdict"] = g.verdict.values
            d.to_csv(src[0] / "main" / "tables" / src[1], index=False)
        n_fam = allrows[tested].family.nunique()
        print(f"{group}: {tested.sum()} tested comparisons in {n_fam} families, "
              f"{(allrows.verdict != 'indistinguishable').sum() - (~tested).sum()} decided")
