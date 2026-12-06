"""Hypothesis strategies for random-but-valid term sheets."""
from datetime import date, timedelta

from hypothesis import strategies as st

from bondengine.termsheet import TermSheet

DCS = ["30/360", "30E/360", "30U/360", "ACT/ACT-ICMA", "ACT/ACT-ISDA", "ACT/365F", "ACT/365L", "ACT/360"]


@st.composite
def term_sheets(draw, allow_zero=True):
    freq = draw(st.sampled_from([0, 1, 2, 4, 12] if allow_zero else [1, 2, 4, 12]))
    issue = draw(st.dates(min_value=date(1995, 1, 1), max_value=date(2035, 12, 31)))
    tenor = draw(st.integers(min_value=40, max_value=365 * 40))
    mat = issue + timedelta(days=tenor)
    dc = draw(st.sampled_from([d for d in DCS if not (freq == 0 and d == "ACT/ACT-ICMA")]))
    d = dict(bond_id="H", issue_date=issue.isoformat(), maturity_date=mat.isoformat(),
             frequency=freq, day_count=dc,
             coupon_rate="0" if freq == 0 else str(draw(st.decimals(min_value="0", max_value="25", places=3))),
             eom=draw(st.booleans()), stub=draw(st.sampled_from(["SHORT", "LONG"])),
             ex_coupon_days=draw(st.sampled_from([0, 0, 5, 15])) if freq else 0,
             yield_convention=draw(st.sampled_from(["STREET", "ANNUAL_ACT365"])),
             business_day_convention=draw(st.sampled_from(["FOLLOWING", "MODIFIED_FOLLOWING", "PRECEDING"])),
             redemption=str(draw(st.sampled_from(["100", "100", "101.5", "99"]))))
    return TermSheet.from_dict(d)


@st.composite
def bond_and_settlement(draw, allow_zero=True):
    ts = draw(term_sheets(allow_zero=allow_zero))
    span = (ts.maturity_date - ts.issue_date).days
    off = draw(st.integers(min_value=0, max_value=span - 1))
    return ts, ts.issue_date + timedelta(days=off)
