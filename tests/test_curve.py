from datetime import date

import numpy as np
import pytest
from hypothesis import given, strategies as st

from bondengine.curve import ZeroCurve, bootstrap
from bondengine.engine import BondEngine
from bondengine.errors import MarketDataError
from bondengine.synth import nelson_siegel
from bondengine.termsheet import TermSheet

S = date(2026, 12, 7)


def benchmarks(ns):
    bonds = []
    for yrs in (1, 2, 3, 5, 7, 10, 15, 20, 30):
        bonds.append(TermSheet.from_dict(dict(
            bond_id=f"G{yrs}", issue_date="2020-06-07", maturity_date=f"{2026 + yrs}-12-07",
            coupon_rate=f"{nelson_siegel(yrs, **ns) * 100:.2f}", frequency=2, day_count="30/360")))
    return bonds


ns_params = st.fixed_dictionaries(dict(
    b0=st.floats(0.03, 0.10), b1=st.floats(-0.03, 0.03), b2=st.floats(-0.03, 0.03), lam=st.floats(0.5, 4.0)))


@given(ns_params)
def test_bootstrap_reprices_every_instrument(ns):
    true = ZeroCurve.from_zero_rates(S, np.linspace(0.05, 40, 300), nelson_siegel(np.linspace(0.05, 40, 300), **ns))
    bonds = benchmarks(ns)
    b = BondEngine(bonds).compile({x.bond_id: S for x in bonds})
    dirty = b.curve_dirty(true)
    insts = [(r.bond_id, [(float(f.tau), float(f.amount)) for f in r.flows], float(dv))
             for r, dv in zip(b.rows, dirty)]
    curve, skipped = bootstrap(S, insts)
    assert not skipped
    assert np.max(np.abs(b.curve_dirty(curve) - dirty)) < 1e-9
    assert np.all(np.isfinite(curve.forward_rates()))


def test_discount_factor_properties():
    c = ZeroCurve.from_zero_rates(S, [0.5, 1, 5, 10], [0.06, 0.065, 0.07, 0.072])
    assert c.discount(np.array([0.0]))[0] == 1.0
    t = np.linspace(0, 50, 1000)
    df = c.discount(t)
    assert np.all(np.diff(df) < 0)                         # positive forwards => decreasing DF
    assert np.allclose(c.zero_rate(np.array([0.5, 1, 5, 10])), [0.06, 0.065, 0.07, 0.072], atol=1e-15)


def test_zspread_roundtrip():
    c = ZeroCurve.from_zero_rates(S, [0.5, 2, 5, 10, 30], [0.065, 0.067, 0.07, 0.071, 0.072])
    t = TermSheet.from_dict(dict(bond_id="C", issue_date="2025-03-15", maturity_date="2033-03-15",
                                 coupon_rate="8.7", frequency=1, day_count="ACT/365L"))
    b = BondEngine([t]).compile({"C": S})
    for s in (-0.002, 0.0, 0.0123, 0.05):
        clean = b.curve_dirty(c, s)[0] - b.packed.accrued[0]
        z, ok = b.zspread(c, clean)
        assert ok[0] and abs(z[0] - s) < 1e-12


@pytest.mark.parametrize("times,rates", [([], []), ([1, 1], [0.05, 0.05]), ([2, 1], [0.05, 0.05]),
                                         ([0, 1], [0.05, 0.05]), ([1], [float("nan")])])
def test_invalid_curve_rejected(times, rates):
    with pytest.raises(MarketDataError):
        ZeroCurve.from_zero_rates(S, times, rates)


def test_bootstrap_skips_duplicate_maturity_and_bad_price():
    insts = [("A", [(1.0, 103.0)], 97.0), ("B", [(1.0, 104.0)], 98.0), ("C", [(2.0, 106.0)], -1.0)]
    curve, skipped = bootstrap(S, insts)
    assert set(skipped) == {"B", "C"} and curve.times.size == 1
