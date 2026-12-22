"""Tests of scripts/10_tables_tex.py: formatting of the cells."""
import math

from conftest import load_script

tab = load_script("10_tables_tex.py")


def test_time_below_one_millisecond_prints_as_less_than_one():
    assert tab.fmt_ms(0.3) == "$<1$"
    assert tab.fmt_ms(0.5) == "$<1$"  # every time that would print as 0
    assert tab.fmt_ms(2.4) == "2"
    assert tab.fmt_ms(18126.2) == "18,126"
    assert tab.fmt_ms(math.nan) == "--"
