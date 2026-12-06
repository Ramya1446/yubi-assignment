"""Day counts: exact parity with published ISDA/ICMA values + algebraic invariants."""
from datetime import date, timedelta
from fractions import Fraction as F

import pytest
from hypothesis import given, strategies as st

from bondengine.dates import add_months
from bondengine.daycount import DayCount, year_fraction as yf

D = date


class TestIsdaPaperExamples:
    """ISDA, 'EMU and Market Conventions: Recent Developments' (1998), ACT/ACT section."""

    def test_regular_semiannual(self):
        s, e = D(2003, 11, 1), D(2004, 5, 1)
        assert yf("ACT/ACT-ISDA", s, e) == F(61, 365) + F(121, 366)      # 0.49772438056
        assert yf("ACT/ACT-ICMA", s, e, ref_start=s, ref_end=e, freq=2) == F(1, 2)

    def test_short_first_annual(self):
        s, e = D(1999, 2, 1), D(1999, 7, 1)
        assert yf("ACT/ACT-ISDA", s, e) == F(150, 365)                    # 0.41095890411
        assert yf("ACT/ACT-ICMA", s, e, ref_start=D(1998, 7, 1), ref_end=e, freq=1) == F(150, 365)

    def test_long_first_annual(self):
        s, e = D(2002, 8, 15), D(2003, 7, 15)
        assert yf("ACT/ACT-ISDA", s, e) == F(334, 365)                    # 0.91506849315
        assert yf("ACT/ACT-ICMA", s, e, ref_start=D(2002, 7, 15), ref_end=e, freq=1) == F(334, 365)

    def test_long_first_quarterly(self):
        s, e = D(1999, 11, 30), D(2000, 4, 30)
        assert yf("ACT/ACT-ISDA", s, e) == F(32, 365) + F(120, 366)       # 0.41554008533
        icma = yf("ACT/ACT-ICMA", s, e, ref_start=D(2000, 1, 30), ref_end=e, freq=4)
        assert icma == F(91, 4 * 91) + F(61, 4 * 92)                       # 0.41576086957
        assert round(float(icma), 11) == 0.41576086957


@pytest.mark.parametrize("s,e,bb,e30,us", [
    (D(2007, 1, 15), D(2007, 7, 15), 180, 180, 180),
    (D(2007, 1, 31), D(2007, 3, 31), 60, 60, 60),
    (D(2007, 2, 28), D(2007, 8, 31), 183, 182, 180),
    (D(2008, 2, 29), D(2009, 2, 28), 359, 359, 360),
    (D(2007, 3, 30), D(2007, 3, 31), 0, 0, 0),
    (D(2007, 3, 15), D(2007, 3, 31), 16, 15, 16),
])
def test_thirty_360_variants(s, e, bb, e30, us):
    assert yf("30/360", s, e) == F(bb, 360)
    assert yf("30E/360", s, e) == F(e30, 360)
    assert yf("30U/360", s, e) == F(us, 360)


def test_act365l():
    assert yf("ACT/365L", D(2023, 3, 1), D(2024, 3, 1), freq=1) == 1          # Feb-29 inside: 366/366
    assert yf("ACT/365L", D(2022, 3, 1), D(2023, 3, 1), freq=1) == 1
    assert yf("ACT/365L", D(2024, 3, 1), D(2025, 3, 1), freq=1) == F(365, 365)
    assert yf("ACT/365L", D(2023, 9, 1), D(2024, 3, 1), freq=2) == F(182, 366)  # end in leap year
    assert yf("ACT/365L", D(2024, 9, 1), D(2025, 3, 1), freq=2) == F(181, 365)


dates = st.dates(min_value=D(1950, 1, 1), max_value=D(2090, 12, 31))


@given(dates, dates, dates)
def test_additive_conventions(a, b, c):
    a, b, c = sorted([a, b, c])
    for dc in ("ACT/360", "ACT/365F", "ACT/364", "ACT/ACT-ISDA"):
        assert yf(dc, a, b) + yf(dc, b, c) == yf(dc, a, c)


@given(dates, dates)
def test_antisymmetry_and_zero(a, b):
    for dc in DayCount:
        if dc is DayCount.ACT_ACT_ICMA:
            continue
        assert yf(dc, a, b) == -yf(dc, b, a)
        assert yf(dc, a, a) == 0


@given(st.integers(min_value=1960, max_value=2090))
def test_isda_full_calendar_year_is_one(y):
    assert yf("ACT/ACT-ISDA", D(y, 1, 1), D(y + 1, 1, 1)) == 1


@given(dates, st.sampled_from([1, 2, 4, 12]), st.booleans(), st.integers(min_value=1, max_value=60))
def test_icma_regular_period_is_exactly_one_over_f(anchor, f, eom, k):
    """Regular periods rolled from a maturity anchor pay exactly 1/f -- including clamped month ends."""
    step = 12 // f
    e = add_months(anchor, -k * step, eom=eom)
    s = add_months(anchor, -(k + 1) * step, eom=eom)
    assert yf("ACT/ACT-ICMA", s, e, ref_start=s, ref_end=e, freq=f, eom=eom, anchor=anchor) == F(1, f)


@given(dates, st.integers(min_value=1, max_value=400))
def test_bounds(a, n):
    b = a + timedelta(days=n)
    for dc in DayCount:
        if dc is DayCount.ACT_ACT_ICMA:
            continue
        v = yf(dc, a, b, freq=1)
        assert 0 <= v <= F(n + 3, 360)  # 30/360 can count up to 3 extra days across February
