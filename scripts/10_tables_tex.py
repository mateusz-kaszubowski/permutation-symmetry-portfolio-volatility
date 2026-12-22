"""LaTeX tables for the paper, generated only from the CSV files in results*/ (no numbers typed by hand)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pvol.config import HORIZONS, ROOT  # noqa: E402
from pvol.evaluate import CLASSICAL, NEURAL  # noqa: E402

OUT = ROOT / "paper" / "tables"
LAB = {"SetTransformer": "Set Transformer", "DeepSets": "Deep Sets", "EQCov": "EQ-Cov", "PENet": "PE-Net",
       "SetGRU": "Set-GRU", "SetTransformerPos": "Set Transf.\\ + pos.", "GJR": "GJR-GARCH", "DCCNL": "DCC-NL"}
SYM = {"Linear": "pool.", "MLP": "--", "MLP-sorted": "canon.", "GRU": "--", "SetTransformerPos": "--",
       "DeepSets": "arch.", "PENet": "arch.", "SetTransformer": "arch.", "SetGRU": "arch.", "EQCov": "arch."}


def lab(m):
    return LAB.get(m, m)


CAPTION_MAX_WORDS = 20


def framed(env, setup, caption, label, tabular, notes):
    """Lines of a table: a one-sentence caption above the tabular and a notes block below it, at the table width."""
    if len(caption.split()) > CAPTION_MAX_WORDS:
        raise ValueError(f"caption of {len(caption.split())} words: {caption}")
    return [f"\\begin{{{env}}}[t]\\centering\\footnotesize{setup}", "\\begin{threeparttable}",
            f"\\caption{{{caption}}}\\label{{{label}}}", *tabular,
            "\\begin{tablenotes}[flushleft]\\footnotesize", f"\\item[]\\hspace*{{-\\labelsep}}Notes. {notes}", "\\end{tablenotes}",
            "\\end{threeparttable}", f"\\end{{{env}}}"]


UNIVERSES = [("ETF", ROOT / "results"), ("Stocks", ROOT / "results_stocks")]  # every table reads both universes
# the classical models, the invariant linear model and the networks of the article
MAIN_MODELS = CLASSICAL + ["Linear", "MLP", "MLP-sorted", "GRU", "SetTransformerPos", "DeepSets", "PENet",
                           "SetTransformer", "SetGRU", "EQCov"]


def qlike_cells(root, models, exp="main"):
    """{h: {model: cell}} with the in-range QLIKE relative to EWMA of the given models; the best of them in bold."""
    out = {}
    for h in HORIZONS:
        f = root / exp / "tables" / f"losses_h{h}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        db = d[(d.block == "in-range") & d.model.isin(models)].set_index("model")
        best = db.qlike_rel_ewma.min()
        for m, v in db.qlike_rel_ewma.items():
            cell = f"{v:.3f}"
            out.setdefault(h, {})[m] = f"\\textbf{{{cell}}}" if np.isclose(v, best) else cell
    return out


def main_table(exp="main"):
    """In-range portfolios, three horizons, both universes (portrait)."""
    cells = {u: qlike_cells(root, MAIN_MODELS, exp) for u, root in UNIVERSES}
    models = [m for m in CLASSICAL + NEURAL if m in MAIN_MODELS
              and any(m in c.get(h, {}) for c in cells.values() for h in HORIZONS)]
    first_learned = next(m for m in models if m in NEURAL)
    L = ["\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{5pt}",
         "\\caption{Out-of-sample QLIKE relative to EWMA (below 1: better than EWMA), in-range portfolios, "
         "2020--2026. Sym.: pool.\\ = invariant pooled features, canon.\\ = sorting, arch.\\ = architectural, -- = none. "
         "Bold: best in the column.}\\label{tab:main}",
         "\\begin{tabular}{llrrrrrr}\\toprule",
         " & & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{u}}}" for u, _ in UNIVERSES) + "\\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
         "Model & Sym. & " + " & ".join(f"$h={h}$" for _ in UNIVERSES for h in HORIZONS) + "\\\\ \\midrule"]
    for m in models:
        if m in (first_learned, "MLP", "DeepSets"):
            L.append("\\midrule")
        vals = [cells[u].get(h, {}).get(m, "--") for u, _ in UNIVERSES for h in HORIZONS]
        L.append(f"{lab(m)} & {SYM.get(m, '')} & " + " & ".join(vals) + "\\\\")
    L += ["\\bottomrule\\end{tabular}", "\\end{table}"]
    (OUT / "main_main.tex").write_text("\n".join(L), encoding="utf-8")


def perm_table_both(exp="main"):
    """Permutation consistency, both universes: median (panel A) and 99th percentile (panel B) of the range of the
    log-variance forecast across five orderings of the same portfolio."""
    vals = {}
    for u, root in UNIVERSES:
        for h in HORIZONS:
            f = root / exp / "tables" / f"perm_h{h}.csv"
            if f.exists() and f.stat().st_size > 10:
                for _, r in pd.read_csv(f).iterrows():
                    vals[(u, r.model, h)] = (r.median_range_logvar, r.p99_range_logvar)
    models = [m for m in NEURAL + ["MLP-TTA", "GRU-TTA"]
              if any((u, m, h) in vals for u, _ in UNIVERSES for h in HORIZONS)
              and any(vals.get((u, m, h), (0, 0))[1] > 1e-4 for u, _ in UNIVERSES for h in HORIZONS)]
    L = ["\\begin{tabular}{lrrrrrr}\\toprule",
         " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{u}}}" for u, _ in UNIVERSES) + "\\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
         "Model & " + " & ".join(f"$h={h}$" for _ in UNIVERSES for h in HORIZONS) + "\\\\"]
    for k, title in enumerate(["A. Median range", "B. 99th percentile of the range"]):
        L += ["\\midrule", f"\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}}\\\\"]
        for m in models:
            cells = [f"{vals[(u, m, h)][k]:.3f}" if (u, m, h) in vals else "--" for u, _ in UNIVERSES for h in HORIZONS]
            L.append(f"\\quad {'ST + pos.' if m == 'SetTransformerPos' else lab(m)} & " + " & ".join(cells) + "\\\\")
    L += ["\\bottomrule\\end{tabular}"]
    L = framed("table", "\\setlength{\\tabcolsep}{4pt}",
               "Permutation consistency: range of the log-variance forecast of the same portfolio listed in five orders.",
               "tab:perm", L,
               "100 ten-asset portfolios, each listed in five orders. A: median of the range; B: its 99th percentile. A "
               "range $r$ means that the largest forecast exceeds the smallest by $e^r-1$. MLP-TTA, GRU-TTA (test-time "
               "augmentation): forecasts averaged over eight random orderings. ST + pos.: the Set Transformer with positions. Invariant models "
               "(range $<10^{-6}$) are not shown.")
    (OUT / "perm_main.tex").write_text("\n".join(L), encoding="utf-8")


DECISION_MODELS = ["EWMA", "GJR", "HEAVY", "Linear", "DeepSets", "PENet", "SetTransformer", "EQCov"]
REFIT = {"GJR", "HEAVY"}  # univariate models estimated anew for every new portfolio


def fmt_ms(ms):
    """A time in milliseconds without decimals; '$<1$' for a time that would print as 0, '--' when missing."""
    if pd.isna(ms):
        return "--"
    s = f"{ms:,.0f}"
    return "$<1$" if s == "0" else s


def time_cells(cc, m):
    """Times per 1,000 new ten-asset portfolios: forecast on the GPU (networks and Linear), forecast on one CPU core and
    estimation on one CPU core ('none' for a model that estimates nothing for a new portfolio)."""
    est = fmt_ms(cc.est_10_cpu.get(m, np.nan)) if m in REFIT else "none"
    return [fmt_ms(cc.ms_10.get(m, np.nan)), fmt_ms(cc.ms_10_cpu.get(m, np.nan)), est]


def decision_table(exp="main"):
    """Main text: accuracy, volatility targeting, value-at-risk and cost of the candidate models, both universes."""
    L = ["\\begin{tabular}{lrrrrrrrrrrr}\\toprule",
         "Model & $h=1$ & $h=5$ & $h=22$ & Targeting & Turnover & Break-even & VaR & GPU & CPU & Estimation & Param.\\\\"]
    for u, root in UNIVERSES:
        t = root / exp / "tables"
        loss = {h: pd.read_csv(t / f"losses_h{h}.csv").query("block == 'in-range'").set_index("model").qlike_rel_ewma
                for h in HORIZONS}
        vt = pd.read_csv(t / "voltarget_costs.csv").query("h == 1 and band == 0 and cost_bp == 10").set_index("model")
        var = pd.read_csv(t / "var_t_fhs.csv").query("kind == 'FHS' and alpha == 0.01").set_index("model")
        cc = pd.read_csv(t / "compute_cost.csv").set_index("model")
        L += ["\\midrule", f"\\multicolumn{{12}}{{l}}{{\\emph{{{u}}}}}\\\\"]
        for m in DECISION_MODELS:
            f = lambda v, k=3: "--" if pd.isna(v) else f"{v:.{k}f}"  # noqa: E731
            be = vt.break_even_bp.get(m, np.nan) if m != "EWMA" else np.nan
            cells = [f(loss[h].get(m, np.nan)) for h in HORIZONS] + [
                f(vt.rmse_log_monthly.get(m, np.nan)), f(vt.turnover_per_year.get(m, np.nan), 1),
                ("$\\infty$" if np.isinf(be) else f(be, 1)) if m != "EWMA" else "",
                f(100 * var.hit_rate.get(m, np.nan), 2)] + time_cells(cc, m) + [
                f"{int(cc.params[m]):,}" if m in cc.index and "params" in cc.columns and pd.notna(cc.params.get(m)) else "--"]
            L.append(f"\\quad {lab(m)} & " + " & ".join(cells) + "\\\\")
    L += ["\\bottomrule\\end{tabular}"]
    L = framed("table*", "\\setlength{\\tabcolsep}{4pt}",
               "Candidate models for a risk system: accuracy, volatility targeting, value-at-risk and cost, in-range "
               "portfolios.", "tab:decision", L,
               "$h=1$, 5, 22: QLIKE relative to EWMA. Targeting: root mean squared monthly log deviation of "
               "realized from target volatility (10\\% per year, leverage at most 2, $h=1$). Turnover: units of "
               "exposure traded per year. Break-even: cost per unit traded (basis points) at which the net "
               "Sharpe ratio equals that of EWMA (`--': below EWMA before costs). VaR: hit rate of the one-day "
               "1\\% value-at-risk (VaR) with filtered historical simulation (per cent). GPU, CPU, Estimation: "
               "milliseconds per 1,000 new ten-asset portfolios for the forecast on an RTX 3060 Ti graphics "
               "processing unit (GPU), the forecast on one core of the central processing unit (CPU) and the "
               "estimation on one CPU core that a univariate classical model needs for each new portfolio. Param.: "
               "parameters of one network. All models are invariant to the order of the constituents.")
    (OUT / "decision.tex").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main_table()
    perm_table_both()
    decision_table()
    print("tables written to", OUT)
