"""Business-day calendars and adjustment conventions.

Calendars are data, not code: holidays are loaded from JSON (explicit dates) and
optional fixed-date rules, so a new market needs no code change.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from pathlib import Path
from typing import Iterable


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


@dataclass(frozen=True)
class HolidayCalendar:
    name: str
    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend: frozenset[int] = frozenset({5, 6})  # Mon=0 .. Sun=6

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def adjust(self, d: date, conv: BusinessDayConvention | str) -> date:
        if conv.__class__ is not BusinessDayConvention:
            conv = BusinessDayConvention(conv)
        if conv is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        if conv in (BusinessDayConvention.FOLLOWING, BusinessDayConvention.MODIFIED_FOLLOWING):
            a = self._roll(d, +1)
            if conv is BusinessDayConvention.MODIFIED_FOLLOWING and a.month != d.month:
                a = self._roll(d, -1)
            return a
        a = self._roll(d, -1)
        if conv is BusinessDayConvention.MODIFIED_PRECEDING and a.month != d.month:
            a = self._roll(d, +1)
        return a

    def _roll(self, d: date, step: int) -> date:
        # Bounded loop: a calendar with >60 consecutive non-business days is corrupt.
        for _ in range(60):
            d += timedelta(days=step)
            if self.is_business_day(d):
                return d
        raise ValueError(f"calendar {self.name}: no business day within 60 days of {d}")

    def add_business_days(self, d: date, n: int) -> date:
        if n == 0:
            return self.adjust(d, BusinessDayConvention.FOLLOWING)
        step = 1 if n > 0 else -1
        remaining = abs(n)
        while remaining:
            d += timedelta(days=step)
            if self.is_business_day(d):
                remaining -= 1
        return d

    def business_days_between(self, start: date, end: date) -> int:
        """Business days in (start, end]."""
        n, d = 0, start
        while d < end:
            d += timedelta(days=1)
            n += self.is_business_day(d)
        return n


WEEKENDS_ONLY = HolidayCalendar("WEEKENDS_ONLY")


def calendar_from_spec(spec: dict) -> HolidayCalendar:
    hol: set[date] = {date.fromisoformat(x) for x in spec.get("holidays", [])}
    rules = spec.get("fixed_date_rules", [])
    y0, y1 = spec.get("rule_years", [1990, 2100])
    for r in rules:
        for y in range(int(y0), int(y1) + 1):
            hol.add(date(y, int(r["month"]), int(r["day"])))
    weekend = frozenset(int(x) for x in spec.get("weekend", [5, 6]))
    return HolidayCalendar(spec["name"], frozenset(hol), weekend)


def load_calendars(path: str | Path) -> dict[str, HolidayCalendar]:
    raw = json.loads(Path(path).read_text())
    cals = {c["name"]: calendar_from_spec(c) for c in raw}
    cals.setdefault(WEEKENDS_ONLY.name, WEEKENDS_ONLY)
    return cals


def merge(cals: Iterable[HolidayCalendar], name: str | None = None) -> HolidayCalendar:
    cals = list(cals)
    hol: set[date] = set()
    wk: set[int] = set()
    for c in cals:
        hol |= c.holidays
        wk |= c.weekend
    return HolidayCalendar(name or "+".join(c.name for c in cals), frozenset(hol), frozenset(wk))
