"""Tests of scripts/10_tables_tex.py: formatting of the cells."""
import math
import re

import pytest

from conftest import ROOT, load_script

tab = load_script("10_tables_tex.py")


def test_time_below_one_millisecond_prints_as_less_than_one():
    assert tab.fmt_ms(0.3) == "$<1$"
    assert tab.fmt_ms(0.5) == "$<1$"  # every time that would print as 0
    assert tab.fmt_ms(2.4) == "2"
    assert tab.fmt_ms(18126.2) == "18,126"
    assert tab.fmt_ms(math.nan) == "--"


def test_table_has_a_short_caption_above_and_notes_below_the_tabular():
    lines = tab.framed("table", "", "What the table shows.", "tab:x", ["\\begin{tabular}{l}", "\\end{tabular}"],
                       "A: the first term.")
    text = "\n".join(lines)
    assert lines[0].startswith("\\begin{table}[t]") and lines[-1] == "\\end{table}"
    assert "\\caption{What the table shows.}\\label{tab:x}" in text
    assert text.index("\\caption") < text.index("\\begin{tabular}") < text.index("\\end{tabular}") < text.index("Notes.")
    assert "\\item[]\\hspace*{-\\labelsep}Notes. A: the first term." in text
    assert "\\begin{tablenotes}[flushleft]\\footnotesize" in text and "\\textbf" not in text


def test_long_caption_is_rejected():
    with pytest.raises(ValueError):
        tab.framed("table", "", " ".join(["word"] * 21), "tab:x", [], "A: b.")


@pytest.mark.parametrize("name", ["perm_main", "scoreboard", "robust_main", "decision"])
def test_generated_tables_have_short_captions_and_notes(name):
    f = ROOT / "paper" / "tables" / f"{name}.tex"
    if not f.exists():
        pytest.skip("tables not generated")
    text = f.read_text(encoding="utf-8")
    caption = re.search(r"\\caption\{(.*?)\}\\label", text).group(1)
    assert len(caption.split()) <= tab.CAPTION_MAX_WORDS
    assert "\\item[]\\hspace*{-\\labelsep}Notes. " in text
