"""Pricing invariants, external parity (Excel) and high-precision reference parity."""
import hashlib
import math
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction as F

import numpy as np
import pytest
from hypothesis import assume, given, strategies as st

from bondengine import reference
from bondengine.calendar import WEEKENDS_ONLY
from bondengine.engine import BondEngine
from bondengine.errors import ScheduleError
from bondengine.synth import random_termsheets
from bondengine.termsheet import TermSheet

from strategies import bond_and_settlement


def one(**kw):
    base = dict(bond_id="P", issue_date="2020-01-15", maturity_date="2030-01-15", coupon_rate="6",
                frequency=2, day_count="30/360")
    base.update(kw)
    return TermSheet.from_dict(base)


def batch_for(t, settle):
    return BondEngine([t]).compile({t.bond_id: settle})


def compile_or_skip(t, settle):
    try:
        return batch_for(t, settle)
    except ScheduleError:
        assume(False)


# ------------------------------------------------------------------ external parity
def test_excel_price_doc_example():
    """Microsoft Excel PRICE() documentation: 94.63436162."""
    t = one(issue_date="2007-11-15", maturity_date="2017-11-15", coupon_rate="5.75", day_count="30U/360")
    assert round(float(batch_for(t, date(2008, 2, 15)).price_from_yield(0.065)["clean"][0]), 8) == 94.63436162


def test_excel_yield_doc_example():
    """Microsoft Excel YIELD() documentation: 6.5% (input price is itself rounded to 5dp)."""
    t = one(issue_date="2006-11-15", maturity_date="2016-11-15", coupon_rate="5.75", day_count="30U/360")
    y, ok = batch_for(t, date(2008, 2, 15)).yield_from_clean(95.04287)
    assert ok[0] and abs(y[0] - 0.065) < 5e-8


# ------------------------------------------------------------------ exact parity
@pytest.mark.parametrize("dc", ["30/360", "ACT/ACT-ICMA", "30E/360"])
@pytest.mark.parametrize("freq", [1, 2, 4, 12])
def test_par_bond_prices_to_exactly_100(dc, freq):
    t = one(day_count=dc, frequency=freq, coupon_rate="7.35")
    b = batch_for(t, date(2024, 1, 15))
    assert reference.exact_clean_price(b.rows[0], "0.0735") == 100              # exact rational
    assert abs(reference.clean_price(b.rows[0], "0.0735") - Decimal(100)) < Decimal("1e-45")
    assert abs(b.price_from_yield(0.0735)["clean"][0] - 100.0) < 1e-12           # float64


def test_zero_coupon_closed_form():
    t = TermSheet.from_dict(dict(bond_id="Z", issue_date="2024-01-01", maturity_date="2034-01-01",
                                 frequency=0, coupon_rate="0", day_count="ACT/365F",
                                 compounding_frequency=1))
    s = date(2026, 6, 30)
    tau = (date(2034, 1, 1) - s).days / 365
    assert math.isclose(batch_for(t, s).price_from_yield(0.071)["clean"][0], 100 / 1.071 ** tau,
                        rel_tol=1e-14)


def test_annual_act365_convention_matches_manual_xirr():
    t = one(frequency=1, day_count="ACT/365F", yield_convention="ANNUAL_ACT365", coupon_rate="8")
    s = date(2025, 6, 2)
    b = batch_for(t, s)
    manual = sum(float(f.amount) / 1.08 ** ((f.payment_date - s).days / 365) for f in b.rows[0].flows)
    assert math.isclose(b.price_from_yield(0.08)["dirty"][0], manual, rel_tol=1e-14)


# ------------------------------------------------------------------ properties
yields = st.floats(min_value=-0.02, max_value=0.4, allow_nan=False)


@given(bond_and_settlement(), yields)
def test_roundtrip_and_identity(bs, y):
    t, s = bs
    b = compile_or_skip(t, s)
    r = b.price_from_yield(y)
    assume(r["dirty"][0] > 1e-6)
    assert r["dirty"][0] - r["accrued"][0] == r["clean"][0]                      # exact identity
    y2, ok = b.yield_from_clean(r["clean"])
    assert ok[0]
    assert abs(b.price_from_yield(y2)["clean"][0] - r["clean"][0]) <= 1e-9 * max(1, r["dirty"][0])


@given(bond_and_settlement(), yields)
def test_float_engine_matches_50_digit_reference(bs, y):
    t, s = bs
    b = compile_or_skip(t, s)
    f = b.price_from_yield(y)["clean"][0]
    ref = float(reference.clean_price(b.rows[0], repr(y)))
    assert abs(f - ref) <= 1e-12 * max(1.0, abs(ref)) * 1e2


@given(bond_and_settlement(), st.floats(min_value=0.0, max_value=0.3))
def test_monotone_convex_and_analytic_risk(bs, y):
    t, s = bs
    b = compile_or_skip(t, s)
    h = 1e-4
    lo, mid, hi = (b.price_from_yield(v)["dirty"][0] for v in (y - h, y, y + h))
    assert lo > mid > hi                                                         # decreasing
    assert lo - 2 * mid + hi > -1e-12 * mid                                      # convex
    r = b.price_from_yield(y)
    fd_mod = (lo - hi) / (2 * h) / mid
    assert math.isclose(r["modified_duration"][0], fd_mod, rel_tol=1e-5, abs_tol=1e-9)
    assert math.isclose(r["dv01"][0], r["modified_duration"][0] * mid * 1e-4, rel_tol=1e-12)


def test_accrued_resets_on_coupon_dates_and_grows_linearly():
    t = one(day_count="ACT/ACT-ICMA")
    eng = BondEngine([t])
    acc = [float(eng.compile({"P": date(2024, 1, 15) + timedelta(days=k)}).rows[0].accrued) for k in range(0, 182)]
    assert acc[0] == 0
    assert all(b > a for a, b in zip(acc, acc[1:]))
    assert abs(acc[91] - 3 * 91 / 182) < 1e-12


def test_ex_coupon_detaches_exactly_the_coupon_pv():
    """Same settlement date, cum (ex window 14d) vs ex (ex window 15d): no carry, so the
    dirty-price gap must be exactly the PV of the detached coupon, and the clean price
    jumps by c*(1 - v^w) -- the coupon's time value over the ex window (not zero!)."""
    s = date(2026, 12, 31)
    cum = BondEngine([one(frequency=1, day_count="ACT/365F", ex_coupon_days=14, coupon_rate="9")]).compile({"P": s})
    ex = BondEngine([one(frequency=1, day_count="ACT/365F", ex_coupon_days=15, coupon_rate="9")]).compile({"P": s})
    assert ex.rows[0].ex_coupon and not cum.rows[0].ex_coupon
    rc, rx = cum.price_from_yield(0.09), ex.price_from_yield(0.09)
    w = float(cum.rows[0].flows[0].t_units)
    v_w = 1.09 ** (-w)
    assert math.isclose(rc["dirty"][0] - rx["dirty"][0], 9 * v_w, rel_tol=1e-13)
    assert math.isclose(rc["clean"][0] - rx["clean"][0], 9 * (v_w - 1), rel_tol=1e-9)
    assert float(cum.rows[0].accrued - ex.rows[0].accrued) == 9.0


def test_yield_to_worst_not_above_ytm_for_premium_callable():
    t = one(coupon_rate="9", calls=[{"date": "2027-01-15", "price": "100"}])
    eng = BondEngine([t])
    b = eng.compile({"P": date(2024, 3, 1)}, with_calls=True)
    y, ok = b.yield_from_clean([104.0, 104.0])
    assert ok.all() and y[1] < y[0]


def test_batch_composition_bitwise_invariance():
    rng = np.random.default_rng(3)
    s = date(2026, 12, 7)
    universe = random_termsheets(rng, 400, s)
    eng = BondEngine(universe)
    ys = rng.uniform(0.0, 0.15, 400)
    full = eng.compile({b.bond_id: s for b in universe})
    pf = full.price_from_yield(ys)["clean"]
    yf_, _ = full.yield_from_clean(pf)
    for i in rng.choice(400, 25, replace=False):
        alone = eng.compile({universe[i].bond_id: s})
        assert alone.price_from_yield(ys[i])["clean"][0] == pf[i]
        assert alone.yield_from_clean(pf[i])[0][0] == yf_[i]


def test_determinism_across_engines():
    rng = np.random.default_rng(11)
    s = date(2026, 12, 7)
    u = random_termsheets(rng, 300, s)
    y = rng.uniform(0.0, 0.15, 300)
    h = [hashlib.sha256(BondEngine(u).compile({b.bond_id: s for b in u}).price_from_yield(y)["clean"]
                        .tobytes()).hexdigest() for _ in range(3)]
    assert len(set(h)) == 1


def test_negative_and_extreme_inputs():
    b = batch_for(one(), date(2024, 3, 1))
    y, ok = b.yield_from_clean(140.0)                                            # deep negative yield
    assert ok[0] and y[0] < 0
    y, ok = b.yield_from_clean(1e6)                                              # impossible price
    assert not ok[0] and np.isnan(y[0])
    y, ok = b.yield_from_clean(float("nan"))
    assert not ok[0]
    with pytest.raises(Exception):
        b.price_from_yield(-2.5)                                                 # base <= 0


def test_long_and_dense_bonds():
    t100 = one(issue_date="2020-01-15", maturity_date="2119-01-15", frequency=12)
    b = batch_for(t100, date(2024, 1, 20))
    assert len(b.rows[0].flows) > 1100
    y, ok = b.yield_from_clean(b.price_from_yield(0.0612)["clean"])
    assert ok[0] and abs(y[0] - 0.0612) < 1e-12


def test_one_day_stub():
    t = one(issue_date="2029-07-14", maturity_date="2030-01-15", day_count="30/360")
    b = batch_for(t, date(2029, 7, 14))
    assert b.yield_from_clean(99.0)[1][0]
