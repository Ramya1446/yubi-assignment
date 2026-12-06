"""Coupon schedule generation (exact) and settlement-time compilation.

Two stages, deliberately separated:

1. ``build_schedule(term_sheet, calendar)`` -> ``Schedule``: depends only on the
   term sheet. Accrual dates are *unadjusted* (rolled backward from maturity off a
   fixed anchor), payment dates are business-day adjusted. Amounts are exact
   ``Fraction``s.
2. ``compile_for_settlement(schedule, settle)`` -> ``CompiledBond``: the cash flows
   a buyer settling on ``settle`` is entitled to, their discount exponents and the
   accrued interest -- still exact. The vectorised kernel only ever sees this.

Market ticks never touch stage 1 or 2; they only re-run float kernels on the
compiled arrays. That separation is the main throughput lever.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction

from .calendar import BusinessDayConvention, HolidayCalendar
from .dates import add_months
from .daycount import DayCount, day_count_days, year_fraction
from .errors import ScheduleError
from .termsheet import TermSheet, YieldConvention


@dataclass(frozen=True)
class Period:
    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date         # start of the regular (notional) period ending at accrual_end
    notional: Fraction      # outstanding face during the period
    rate: Fraction          # percent p.a.
    year_fraction: Fraction
    coupon: Fraction        # notional * rate/100 * year_fraction
    principal: Fraction     # principal paid on payment_date
    units: Fraction         # length in coupon-period units (exactly 1 when regular)
    is_stub: bool


@dataclass(frozen=True)
class Schedule:
    bond: TermSheet
    periods: tuple[Period, ...]

    @property
    def total_principal(self) -> Fraction:
        return sum((p.principal for p in self.periods), Fraction(0))


def _anchor_dates(ts: TermSheet) -> list[date]:
    """Unadjusted regular coupon dates, each rolled from the maturity anchor
    (never from the previous date), oldest first, including the first regular
    date strictly before the earliest accrual-relevant date."""
    step = 12 // ts.frequency
    out: list[date] = []
    k = 0
    while True:
        d = add_months(ts.maturity_date, -k * step, eom=ts.eom)
        out.append(d)
        if d <= ts.issue_date:
            break
        k += 1
        if k > 12 * 101:  # pragma: no cover - guarded by tenor validation
            raise ScheduleError(f"{ts.bond_id}: schedule runaway")
    out.reverse()
    return out  # out[0] <= issue < out[1] < ... < maturity


_ZERO = Fraction(0)
_ONE = Fraction(1)


def _yf(ts: TermSheet, ref_start: date, start: date, end: date, a: date, b: date) -> Fraction:
    if ts.day_count is DayCount.ACT_ACT_ICMA:
        return year_fraction(ts.day_count, a, b, ref_start=ref_start, ref_end=end,
                             freq=ts.frequency, eom=ts.eom, anchor=ts.maturity_date)
    return year_fraction(ts.day_count, a, b, ref_start=start, ref_end=end,
                         freq=ts.frequency, eom=ts.eom)


def accrual_yf(ts: TermSheet, p: "Period", a: date, b: date) -> Fraction:
    """Year fraction of [a, b] inside period ``p`` under the bond's day count."""
    return _yf(ts, p.ref_start, p.accrual_start, p.accrual_end, a, b)


def build_schedule(ts: TermSheet, cal: HolidayCalendar) -> Schedule:
    if ts.frequency == 0:
        bounds = [ts.issue_date, ts.maturity_date]
        refs = [ts.issue_date]
    else:
        anchors = _anchor_dates(ts)
        prev_of = {anchors[i + 1]: anchors[i] for i in range(len(anchors) - 1)}
        coupon_dates = [d for d in anchors if d > ts.issue_date]
        if ts.first_coupon_date is not None:
            if ts.first_coupon_date not in coupon_dates:
                raise ScheduleError(
                    f"{ts.bond_id}: first_coupon_date {ts.first_coupon_date} is not on the "
                    f"coupon cycle rolled back from maturity {ts.maturity_date}")
            coupon_dates = [d for d in coupon_dates if d >= ts.first_coupon_date]
        elif ts.stub == "LONG" and anchors[0] != ts.issue_date and len(coupon_dates) > 1:
            coupon_dates = coupon_dates[1:]  # merge the short front stub into a long one
        bounds = [ts.issue_date] + coupon_dates
        refs = [prev_of[e] for e in coupon_dates]

    amort = {a.date: a.amount for a in ts.amortization}
    ends = set(bounds[1:])
    for a in ts.amortization:
        if a.date not in ends:
            raise ScheduleError(f"{ts.bond_id}: amortization date {a.date} is not a coupon date")
    for c in ts.calls:
        if c.date not in ends:
            raise ScheduleError(f"{ts.bond_id}: call/put date {c.date} is not a coupon date")

    periods: list[Period] = []
    outstanding = ts.face_value
    n = len(bounds) - 1
    for i in range(n):
        s, e = bounds[i], bounds[i + 1]
        last = i == n - 1
        rate = ts.rate_for_period_start(s)
        stub = ts.frequency > 0 and refs[i] != s
        if ts.frequency:
            yf = _yf(ts, refs[i], s, e, s, e)
            units = _ONE if not stub else year_fraction(
                DayCount.ACT_ACT_ICMA, s, e, ref_start=refs[i], ref_end=e,
                freq=ts.frequency, eom=ts.eom, anchor=ts.maturity_date) * ts.frequency
        else:
            yf = year_fraction(ts.day_count, s, e)
            units = _ZERO  # zero coupons discount on year fractions
        coupon = outstanding * rate / 100 * yf
        if last:
            principal = outstanding * ts.redemption / 100
            pay = cal.adjust(e, ts.maturity_convention)
        else:
            principal = amort.get(e, _ZERO)
            pay = cal.adjust(e, ts.business_day_convention)
        periods.append(Period(s, e, pay, refs[i], outstanding, rate, yf, coupon, principal,
                              units, stub))
        if not last:
            outstanding -= principal
    return Schedule(ts, tuple(periods))


# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Flow:
    payment_date: date
    accrual_end: date
    amount: Fraction        # per 100 of outstanding face at settlement
    t_units: Fraction       # discount exponent in compounding periods
    tau: Fraction           # ACT/365F years from settlement to payment (curve time)


@dataclass(frozen=True)
class CompiledBond:
    bond_id: str
    scenario: str           # "MAT" or e.g. "CALL:2029-06-30"
    settlement: date
    comp_freq: int          # k in (1 + y/k)^-t
    accrued: Fraction       # per 100 outstanding; negative when ex-coupon
    ex_coupon: bool
    flows: tuple[Flow, ...]


def _days_ratio(dc: DayCount, a: date, b: date, s: date, e: date) -> Fraction:
    num = day_count_days(dc, a, b)
    den = day_count_days(dc, s, e)
    if den <= 0:  # degenerate 30/360 micro-stub: fall back to actual days
        num, den = (b - a).days, (e - s).days
    return Fraction(num, den)


def compile_for_settlement(sch: Schedule, settle: date, *, horizon: date | None = None,
                           horizon_price: Fraction | None = None, scenario: str = "MAT",
                           cal: HolidayCalendar | None = None) -> CompiledBond:
    ts = sch.bond
    if settle < ts.issue_date:
        raise ScheduleError(f"{ts.bond_id}: settlement {settle} precedes issue {ts.issue_date}")
    if settle >= ts.maturity_date:
        raise ScheduleError(f"{ts.bond_id}: settlement {settle} is on/after maturity")
    if horizon is not None and horizon <= settle:
        raise ScheduleError(f"{ts.bond_id}: horizon {horizon} is not after settlement")

    periods = sch.periods
    idx = next(i for i, p in enumerate(periods) if p.accrual_start <= settle < p.accrual_end)
    cur = periods[idx]
    outstanding = cur.notional
    scale = Fraction(100) / outstanding

    record_date = cur.accrual_end - timedelta(days=ts.ex_coupon_days)
    ex = ts.ex_coupon_days > 0 and settle >= record_date and ts.frequency > 0
    if ts.frequency == 0:
        accrued = Fraction(0)
    elif ex:
        accrued = -cur.notional * cur.rate / 100 * accrual_yf(ts, cur, settle, cur.accrual_end)
    else:
        accrued = cur.notional * cur.rate / 100 * accrual_yf(ts, cur, cur.accrual_start, settle)

    street = ts.yield_convention is YieldConvention.STREET
    k = ts.comp_freq if street else 1
    flows: list[Flow] = []
    t_acc = Fraction(0)
    for j in range(idx, len(periods)):
        p = periods[j]
        if horizon is not None and p.accrual_end > horizon:
            break
        if street and ts.frequency:
            if j == idx:
                t_acc = p.units * _days_ratio(ts.day_count, settle, p.accrual_end,
                                              p.accrual_start, p.accrual_end)
            else:
                t_acc += p.units
            t = t_acc
        elif street:  # zero coupon
            t = year_fraction(ts.day_count, settle, p.accrual_end) * k
        else:  # ANNUAL_ACT365: true payment dates, 365-day years
            t = Fraction((p.payment_date - settle).days, 365)
        if p.payment_date <= settle:  # PRECEDING roll paid it to the seller already
            continue
        amount = Fraction(0) if (j == idx and ex) else p.coupon
        amount += p.principal
        if horizon is not None and p.accrual_end == horizon and p.accrual_end != ts.maturity_date:
            remaining = p.notional - p.principal
            amount += remaining * (horizon_price if horizon_price is not None else Fraction(100)) / 100
        if amount == 0:
            continue
        tau = Fraction((p.payment_date - settle).days, 365)
        flows.append(Flow(p.payment_date, p.accrual_end, amount * scale, t, tau))
    if not flows:
        raise ScheduleError(f"{ts.bond_id}: no cash flows remain after settlement {settle}")
    return CompiledBond(ts.bond_id, scenario, settle, k, accrued * scale, ex, tuple(flows))


def settlement_date(ts: TermSheet, cal: HolidayCalendar, trade_date: date) -> date:
    return cal.add_business_days(trade_date, ts.settlement_days) if ts.settlement_days else \
        cal.adjust(trade_date, BusinessDayConvention.FOLLOWING)
