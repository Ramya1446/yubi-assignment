"""Schedule invariants (property-based) and explicit term-sheet edge cases."""
from datetime import date
from fractions import Fraction as F

import pytest
from hypothesis import given

from bondengine.calendar import WEEKENDS_ONLY, calendar_from_spec
from bondengine.errors import ScheduleError, TermSheetError
from bondengine.schedule import build_schedule, compile_for_settlement
from bondengine.synth import IN_CAL
from bondengine.termsheet import TermSheet

from strategies import bond_and_settlement, term_sheets

IN = calendar_from_spec(IN_CAL)


def ts(**kw):
    base = dict(bond_id="T", issue_date="2024-03-31", maturity_date="2029-03-31", coupon_rate="7.5",
                frequency=2, day_count="ACT/ACT-ICMA")
    base.update(kw)
    return TermSheet.from_dict(base)


@given(term_sheets())
def test_schedule_invariants(t):
    sch = build_schedule(t, IN)
    ps = sch.periods
    assert ps[0].accrual_start == t.issue_date
    assert ps[-1].accrual_end == t.maturity_date
    for a, b in zip(ps, ps[1:]):
        assert a.accrual_end == b.accrual_start                  # contiguous, no gaps/overlaps
    for p in ps:
        assert p.accrual_start < p.accrual_end
        assert IN.is_business_day(p.payment_date) or t.business_day_convention.value == "UNADJUSTED"
        assert p.coupon >= 0 and p.year_fraction >= 0
        if not t.day_count.value.startswith("30"):
            assert p.year_fraction > 0  # 30/360 family can legitimately count 0 days (30th -> 31st)
        if t.frequency and not p.is_stub:
            assert p.units == 1
        if p.is_stub:
            assert 0 < p.units < 2
    # principal conservation: everything outstanding is repaid exactly once
    assert sch.total_principal == t.face_value * t.redemption / 100


@given(bond_and_settlement())
def test_compiled_flow_invariants(bs):
    t, settle = bs
    sch = build_schedule(t, IN)
    try:
        cb = compile_for_settlement(sch, settle)
    except ScheduleError as e:  # only legitimate reason: everything already paid (PRECEDING roll)
        assert "no cash flows remain" in str(e)
        return
    ts_ = [f.t_units for f in cb.flows]
    assert all(x > 0 for x in ts_) and ts_ == sorted(ts_)
    assert all(f.payment_date > settle for f in cb.flows)
    assert all(f.amount > 0 for f in cb.flows)
    assert cb.ex_coupon == (cb.accrued < 0) or cb.accrued == 0


def test_thirty_360_one_day_stub_accrues_zero_but_still_prices():
    """Found by Hypothesis: 30-Jul -> 31-Jul is 0 days under 30/360 (31st counts as 30th)."""
    t = ts(issue_date="2000-07-30", maturity_date="2016-03-31", frequency=12, day_count="30/360",
           coupon_rate="6", eom=True)
    p0 = build_schedule(t, WEEKENDS_ONLY).periods[0]
    assert p0.accrual_end == date(2000, 7, 31) and p0.year_fraction == 0 and p0.coupon == 0
    assert p0.units == F(1, 31)                    # discounting still uses real elapsed time
    cb = compile_for_settlement(build_schedule(t, WEEKENDS_ONLY), date(2000, 7, 30))
    # the zero-amount 31-Jul flow is dropped; 31-Aug sits 1/31 + 1 periods away
    assert cb.flows[0].accrual_end == date(2000, 8, 31) and cb.flows[0].t_units == 1 + F(1, 31)


def test_anchor_roll_never_drifts():
    """Regression: rolling iteratively from 30-Sep would give 30-Mar; anchor roll keeps 31-Mar."""
    ends = [p.accrual_end for p in build_schedule(ts(), WEEKENDS_ONLY).periods]
    assert date(2026, 3, 31) in ends and date(2026, 9, 30) in ends
    assert all(e.day in (30, 31) for e in ends)


def test_eom_rule():
    t_eom = ts(issue_date="2025-02-28", maturity_date="2030-02-28", eom=True)
    t_no = ts(issue_date="2025-02-28", maturity_date="2030-02-28", eom=False)
    assert date(2025, 8, 31) in [p.accrual_end for p in build_schedule(t_eom, WEEKENDS_ONLY).periods]
    assert date(2025, 8, 28) in [p.accrual_end for p in build_schedule(t_no, WEEKENDS_ONLY).periods]


def test_short_and_long_front_stub():
    short = build_schedule(ts(issue_date="2024-05-10"), WEEKENDS_ONLY).periods
    long_ = build_schedule(ts(issue_date="2024-05-10", stub="LONG"), WEEKENDS_ONLY).periods
    assert short[0].is_stub and short[0].accrual_end == date(2024, 9, 30)
    assert long_[0].is_stub and long_[0].accrual_end == date(2025, 3, 31)
    assert long_[0].units == 1 + F((date(2024, 9, 30) - date(2024, 5, 10)).days,
                                   (date(2024, 9, 30) - date(2024, 3, 31)).days)
    assert len(long_) == len(short) - 1


def test_explicit_first_coupon_must_be_on_cycle():
    build_schedule(ts(issue_date="2024-05-10", first_coupon_date="2025-03-31"), WEEKENDS_ONLY)
    with pytest.raises(ScheduleError):
        build_schedule(ts(issue_date="2024-05-10", first_coupon_date="2025-03-15"), WEEKENDS_ONLY)


def test_amortization_and_step_up():
    t = ts(amortization=[{"date": "2027-03-31", "amount": "25"}, {"date": "2028-03-31", "amount": "25"}],
           coupon_steps=[{"effective": "2026-03-31", "rate": "8.0"}])
    ps = build_schedule(t, WEEKENDS_ONLY).periods
    by_end = {p.accrual_end: p for p in ps}
    assert by_end[date(2027, 3, 31)].principal == 25
    assert by_end[date(2027, 9, 30)].notional == 75
    assert by_end[date(2029, 3, 31)].principal == 50
    assert by_end[date(2026, 3, 31)].rate == F("7.5") and by_end[date(2026, 9, 30)].rate == 8
    assert by_end[date(2027, 9, 30)].coupon == 75 * F(8, 100) / 2
    with pytest.raises(ScheduleError):
        build_schedule(ts(amortization=[{"date": "2027-03-15", "amount": "25"}]), WEEKENDS_ONLY)


def test_maturity_preceding_and_payment_adjustment():
    t = ts(issue_date="2025-01-26", maturity_date="2030-01-26", frequency=1, day_count="ACT/365L",
           calendar="IN", maturity_convention="PRECEDING")
    ps = build_schedule(t, IN).periods
    assert ps[-1].accrual_end == date(2030, 1, 26)          # Saturday + Republic Day
    assert ps[-1].payment_date == date(2030, 1, 25)
    assert ps[1].payment_date == date(2027, 1, 27)            # 26-Jan-2027 is a holiday (Tue)


def test_ex_coupon_window():
    t = ts(frequency=1, day_count="ACT/365F", issue_date="2024-03-15", maturity_date="2031-03-15",
           ex_coupon_days=15)
    sch = build_schedule(t, WEEKENDS_ONLY)
    inside = compile_for_settlement(sch, date(2027, 3, 5))
    outside = compile_for_settlement(sch, date(2027, 2, 27))
    assert inside.ex_coupon and inside.accrued == -F(75, 10) * F(10, 365)
    assert not outside.ex_coupon and outside.accrued > 0
    assert inside.flows[0].accrual_end == date(2028, 3, 15)   # 2027 coupon goes to the seller


def test_settlement_bounds():
    sch = build_schedule(ts(), WEEKENDS_ONLY)
    with pytest.raises(ScheduleError):
        compile_for_settlement(sch, date(2024, 3, 30))
    with pytest.raises(ScheduleError):
        compile_for_settlement(sch, date(2029, 3, 31))
    cb = compile_for_settlement(sch, date(2024, 9, 30))       # on a coupon date
    assert cb.accrued == 0 and cb.flows[0].accrual_end == date(2025, 3, 31) and cb.flows[0].t_units == 1


@pytest.mark.parametrize("bad", [
    dict(maturity_date="2024-01-01"), dict(frequency=3), dict(coupon_rate="-1"),
    dict(coupon_rate="101"), dict(face_value="0"), dict(stub="MIDDLE"), dict(day_count="ACT/999"),
    dict(frequency=0, coupon_rate="5"), dict(first_coupon_date="2030-01-01"),
    dict(amortization=[{"date": "2027-03-31", "amount": "100"}]),
    dict(calls=[{"date": "2035-01-01", "price": "100"}]), dict(coupon_rate="abc"),
    dict(settlement_days=-1), dict(maturity_date="2200-01-01"),
])
def test_term_sheet_validation_rejects(bad):
    with pytest.raises(TermSheetError):
        ts(**bad)
