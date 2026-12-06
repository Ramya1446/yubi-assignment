"""Pure date arithmetic. No floats, no time zones: a bond date is a civil date."""
from __future__ import annotations

import calendar as _cal
from datetime import date


def is_leap(year: int) -> bool:
    return _cal.isleap(year)


def days_in_month(year: int, month: int) -> int:
    return _cal.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def add_months(d: date, months: int, *, eom: bool = False) -> date:
    """Shift by whole months, clamping the day to the target month length.

    With ``eom=True`` and ``d`` on a month end, the result is the target month end
    (31-Aug -> 28/29-Feb -> 31-Mar). Callers that build schedules must always roll
    from a fixed anchor (maturity), never iteratively from the previous date,
    otherwise a single clamp (31 -> 30) propagates through every earlier date.
    """
    total = d.year * 12 + (d.month - 1) + months
    y, m = divmod(total, 12)
    m += 1
    dim = days_in_month(y, m)
    if eom and is_end_of_month(d):
        return date(y, m, dim)
    return date(y, m, min(d.day, dim))


def contains_feb29(start: date, end: date) -> bool:
    """True if 29-Feb lies in the half-open interval (start, end]."""
    for y in range(start.year, end.year + 1):
        if is_leap(y):
            f = date(y, 2, 29)
            if start < f <= end:
                return True
    return False


def parse_date(s: str | date) -> date:
    if isinstance(s, date):
        return s
    try:
        return date.fromisoformat(str(s).strip())
    except ValueError as exc:  # pragma: no cover - message path
        raise ValueError(f"invalid ISO date {s!r}") from exc
