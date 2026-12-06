"""Term-sheet model with strict validation.

A term sheet is immutable once validated. Numeric economic terms are held as
``Fraction`` (parsed from decimal strings) so that "7.35" means exactly 7.35%,
not the nearest binary float.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from typing import Any

from .calendar import BusinessDayConvention
from .dates import parse_date
from .daycount import DayCount
from .errors import TermSheetError

ALLOWED_FREQ = (0, 1, 2, 4, 12)


class YieldConvention(str, Enum):
    STREET = "STREET"          # periodic compounding at coupon frequency (ICMA / street)
    ANNUAL_ACT365 = "ANNUAL_ACT365"  # XIRR-style (1+y)^(days/365) on payment dates (Indian corporate YTM)


def to_fraction(x: Any, name: str) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, bool):
        raise TermSheetError(f"{name}: boolean is not a number", field=name)
    if isinstance(x, float):
        # Route through repr -> Decimal so 7.35 is 735/100, not 7.3499999...
        x = repr(x)
    try:
        return Fraction(Decimal(str(x)))
    except Exception as exc:
        raise TermSheetError(f"{name}: not a number: {x!r}", field=name) from exc


@dataclass(frozen=True)
class CouponStep:
    effective: date   # first accrual period *starting* on/after this date uses `rate`
    rate: Fraction    # percent p.a.


@dataclass(frozen=True)
class Amortization:
    date: date        # must coincide with a scheduled coupon (accrual end) date
    amount: Fraction  # principal repaid, in units of face


@dataclass(frozen=True)
class CallPut:
    date: date
    price: Fraction   # percent of outstanding face
    kind: str = "CALL"


@dataclass(frozen=True)
class TermSheet:
    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: Fraction                 # percent p.a.
    frequency: int                        # 0 = zero coupon
    day_count: DayCount
    face_value: Fraction = Fraction(100)
    redemption: Fraction = Fraction(100)  # percent of outstanding at maturity
    business_day_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    maturity_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    calendar: str = "WEEKENDS_ONLY"
    eom: bool = False
    first_coupon_date: date | None = None
    stub: str = "SHORT"                   # SHORT | LONG front stub when not explicit
    settlement_days: int = 1
    ex_coupon_days: int = 0               # record-date lag (calendar days before coupon)
    yield_convention: YieldConvention = YieldConvention.STREET
    compounding_frequency: int = 0        # for zero coupons (0 => 1)
    coupon_steps: tuple[CouponStep, ...] = ()
    amortization: tuple[Amortization, ...] = ()
    calls: tuple[CallPut, ...] = ()
    meta: dict = field(default_factory=dict, compare=False, hash=False)

    # ------------------------------------------------------------------ helpers
    @property
    def comp_freq(self) -> int:
        if self.frequency:
            return self.frequency
        return self.compounding_frequency or 1

    def rate_for_period_start(self, start: date) -> Fraction:
        rate = self.coupon_rate
        for s in self.coupon_steps:  # sorted ascending at validation time
            if start >= s.effective:
                rate = s.rate
        return rate

    # --------------------------------------------------------------- validation
    def validate(self) -> "TermSheet":
        def fail(msg: str, f: str) -> None:
            raise TermSheetError(f"{self.bond_id}: {msg}", field=f)

        if not self.bond_id:
            fail("bond_id is empty", "bond_id")
        if self.maturity_date <= self.issue_date:
            fail("maturity must be after issue", "maturity_date")
        if self.frequency not in ALLOWED_FREQ:
            fail(f"frequency must be one of {ALLOWED_FREQ}", "frequency")
        if self.coupon_rate < 0 or self.coupon_rate > 100:
            fail("coupon_rate must be within [0, 100] percent", "coupon_rate")
        if self.frequency == 0 and (self.coupon_rate != 0 or self.coupon_steps):
            fail("zero-coupon bond cannot carry a coupon", "coupon_rate")
        if self.face_value <= 0:
            fail("face_value must be positive", "face_value")
        if self.redemption <= 0:
            fail("redemption must be positive", "redemption")
        if self.settlement_days < 0 or self.settlement_days > 30:
            fail("settlement_days must be in [0, 30]", "settlement_days")
        if self.ex_coupon_days < 0 or self.ex_coupon_days > 60:
            fail("ex_coupon_days must be in [0, 60]", "ex_coupon_days")
        if self.stub not in ("SHORT", "LONG"):
            fail("stub must be SHORT or LONG", "stub")
        if self.compounding_frequency not in ALLOWED_FREQ:
            fail("compounding_frequency invalid", "compounding_frequency")
        if self.day_count is DayCount.ACT_ACT_ICMA and self.frequency == 0:
            fail("ACT/ACT-ICMA requires a coupon frequency", "day_count")
        if self.first_coupon_date is not None and not (
            self.issue_date < self.first_coupon_date <= self.maturity_date
        ):
            fail("first_coupon_date must lie in (issue, maturity]", "first_coupon_date")
        if (self.maturity_date - self.issue_date).days > 366 * 100:
            fail("tenor above 100 years is not supported", "maturity_date")
        prev = None
        for s in self.coupon_steps:
            if not (0 <= s.rate <= 100):
                fail("step coupon outside [0, 100]", "coupon_steps")
            if prev and s.effective <= prev:
                fail("coupon_steps must be strictly increasing", "coupon_steps")
            prev = s.effective
        total = Fraction(0)
        prev = None
        for a in self.amortization:
            if a.amount <= 0:
                fail("amortization amount must be positive", "amortization")
            if prev and a.date <= prev:
                fail("amortization dates must be strictly increasing", "amortization")
            if not (self.issue_date < a.date < self.maturity_date):
                fail("amortization must fall strictly before maturity", "amortization")
            prev = a.date
            total += a.amount
        if total >= self.face_value:
            fail("amortization must leave positive face outstanding at maturity", "amortization")
        for c in self.calls:
            if not (self.issue_date < c.date < self.maturity_date):
                fail("call/put date must be inside the bond's life", "calls")
            if c.price <= 0:
                fail("call/put price must be positive", "calls")
            if c.kind not in ("CALL", "PUT"):
                fail("call/put kind must be CALL or PUT", "calls")
        return self

    # ------------------------------------------------------------ construction
    @classmethod
    def from_dict(cls, d: dict) -> "TermSheet":
        try:
            freq = int(d.get("frequency", 2))
            ts = cls(
                bond_id=str(d["bond_id"]),
                issue_date=parse_date(d["issue_date"]),
                maturity_date=parse_date(d["maturity_date"]),
                coupon_rate=to_fraction(d.get("coupon_rate", 0), "coupon_rate"),
                frequency=freq,
                day_count=DayCount(d.get("day_count", "30/360")),
                face_value=to_fraction(d.get("face_value", 100), "face_value"),
                redemption=to_fraction(d.get("redemption", 100), "redemption"),
                business_day_convention=BusinessDayConvention(
                    d.get("business_day_convention", "FOLLOWING")),
                maturity_convention=BusinessDayConvention(
                    d.get("maturity_convention", d.get("business_day_convention", "FOLLOWING"))),
                calendar=str(d.get("calendar", "WEEKENDS_ONLY")),
                eom=bool(d.get("eom", False)),
                first_coupon_date=parse_date(d["first_coupon_date"]) if d.get("first_coupon_date") else None,
                stub=str(d.get("stub", "SHORT")).upper(),
                settlement_days=int(d.get("settlement_days", 1)),
                ex_coupon_days=int(d.get("ex_coupon_days", 0)),
                yield_convention=YieldConvention(d.get("yield_convention", "STREET")),
                compounding_frequency=int(d.get("compounding_frequency", 0)),
                coupon_steps=tuple(
                    CouponStep(parse_date(s["effective"]), to_fraction(s["rate"], "coupon_steps.rate"))
                    for s in d.get("coupon_steps", [])),
                amortization=tuple(
                    Amortization(parse_date(a["date"]), to_fraction(a["amount"], "amortization.amount"))
                    for a in d.get("amortization", [])),
                calls=tuple(
                    CallPut(parse_date(c["date"]), to_fraction(c.get("price", 100), "calls.price"),
                            str(c.get("kind", "CALL")).upper())
                    for c in d.get("calls", [])),
                meta={k: v for k, v in d.items() if k in ("issuer", "rating", "sector", "isin")},
            )
        except TermSheetError:
            raise
        except (KeyError, ValueError, TypeError) as exc:
            raise TermSheetError(f"{d.get('bond_id', '?')}: {exc}") from exc
        return ts.validate()
