"""Day-count conventions, computed in exact rational arithmetic.

Every year fraction is a ``fractions.Fraction``. Floats only appear once the
schedule is compiled into the vectorised kernel, so convention logic can be
tested for *exact* parity against published ISDA/ICMA reference values.

Conventions (ISDA 2006 §4.16 / ICMA Rule 251 naming):
  ACT/360, ACT/365F, ACT/364, ACT/ACT-ISDA, ACT/ACT-ICMA, ACT/365L,
  30/360 (Bond Basis), 30E/360 (Eurobond), 30U/360 (US/SIA with Feb EOM rule).
"""
from __future__ import annotations

from datetime import date
from enum import Enum
from fractions import Fraction

from .dates import add_months, contains_feb29, is_leap


class DayCount(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_364 = "ACT/364"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"
    ACT_365L = "ACT/365L"
    THIRTY_360 = "30/360"
    THIRTY_E_360 = "30E/360"
    THIRTY_U_360 = "30U/360"


_THIRTY = {DayCount.THIRTY_360, DayCount.THIRTY_E_360, DayCount.THIRTY_U_360}


def _is_last_feb(d: date) -> bool:
    return d.month == 2 and d.day == (29 if is_leap(d.year) else 28)


def thirty_days(dc: DayCount, start: date, end: date) -> int:
    y1, m1, d1 = start.year, start.month, start.day
    y2, m2, d2 = end.year, end.month, end.day
    if dc is DayCount.THIRTY_360:  # ISDA 30/360, "Bond Basis"
        if d1 == 31:
            d1 = 30
        if d2 == 31 and d1 == 30:
            d2 = 30
    elif dc is DayCount.THIRTY_E_360:  # "Eurobond Basis"
        d1 = min(d1, 30)
        d2 = min(d2, 30)
    elif dc is DayCount.THIRTY_U_360:  # SIA, with end-of-February rules
        if _is_last_feb(start) and _is_last_feb(end):
            d2 = 30
        if _is_last_feb(start):
            d1 = 30
        if d2 == 31 and d1 >= 30:
            d2 = 30
        if d1 == 31:
            d1 = 30
    else:  # pragma: no cover
        raise ValueError(dc)
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def day_count_days(dc: DayCount | str, start: date, end: date) -> int:
    """Numerator days under the convention (actual days or 30/360-style days)."""
    if dc.__class__ is not DayCount:
        dc = DayCount(dc)
    if dc in _THIRTY:
        return thirty_days(dc, start, end)
    return (end - start).days


def _act_act_isda(start: date, end: date) -> Fraction:
    if start == end:
        return Fraction(0)
    total = Fraction(0)
    cur = start
    while cur < end:
        year_end = date(cur.year + 1, 1, 1)
        seg_end = min(end, year_end)
        total += Fraction((seg_end - cur).days, 366 if is_leap(cur.year) else 365)
        cur = seg_end
    return total


def _act_act_icma(start: date, end: date, ref_start: date | None, ref_end: date,
                  freq: int, eom: bool, anchor: date | None = None) -> Fraction:
    """ICMA Rule 251 with explicit reference period.

    ``[ref_start, ref_end]`` is the regular coupon period the accrual belongs to
    (the *actual* schedule dates, so month-end clamping never distorts it). If the
    accrual is inside it -> days / (freq * ref_days): exactly 1/freq for a full
    regular period. If the accrual starts earlier (long front stub), further
    notional periods are rolled back from ``ref_start`` and each overlap is weighted
    by its own notional length.
    """
    if start == end:
        return Fraction(0)
    if freq <= 0:
        raise ValueError("ACT/ACT-ICMA needs a coupon frequency")
    if end > ref_end:
        raise ValueError("ACT/ACT-ICMA: accrual extends beyond its reference period")
    step = 12 // freq
    p_start = ref_start if ref_start is not None else add_months(ref_end, -step, eom=eom)
    p_end = ref_end
    total = Fraction(0)
    # Earlier notional dates are rolled from the schedule anchor (maturity), the
    # same way the schedule itself is generated, so clamped month-ends agree.
    roll_from = anchor or ref_end
    j = 0
    while True:
        lo, hi = max(start, p_start), min(end, p_end)
        if hi > lo:
            total += Fraction((hi - lo).days, freq * (p_end - p_start).days)
        if p_start <= start:
            return total
        while add_months(roll_from, -j * step, eom=eom) >= p_start:
            j += 1
        p_end = p_start
        p_start = add_months(roll_from, -j * step, eom=eom)


def year_fraction(
    dc: DayCount | str,
    start: date,
    end: date,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    freq: int = 0,
    eom: bool = False,
    anchor: date | None = None,
) -> Fraction:
    """Exact year fraction for [start, end].

    ``ref_start``/``ref_end`` describe the coupon period that contains the
    accrual (needed by ACT/ACT-ICMA and ACT/365L when accruing to a mid-period
    settlement date).
    """
    if dc.__class__ is not DayCount:
        dc = DayCount(dc)
    if end < start:
        return -year_fraction(dc, end, start, ref_start=ref_start, ref_end=ref_end, freq=freq,
                              eom=eom, anchor=anchor)
    if dc in _THIRTY:
        return Fraction(thirty_days(dc, start, end), 360)
    days = (end - start).days
    if dc is DayCount.ACT_360:
        return Fraction(days, 360)
    if dc is DayCount.ACT_365F:
        return Fraction(days, 365)
    if dc is DayCount.ACT_364:
        return Fraction(days, 364)
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(start, end)
    if dc is DayCount.ACT_ACT_ICMA:
        return _act_act_icma(start, end, ref_start, ref_end or end, freq, eom, anchor)
    if dc is DayCount.ACT_365L:
        ps, pe = ref_start or start, ref_end or end
        if freq == 1:
            denom = 366 if contains_feb29(ps, pe) else 365
        else:
            denom = 366 if is_leap(pe.year) else 365
        return Fraction(days, denom)
    raise ValueError(f"unsupported day count {dc}")  # pragma: no cover
