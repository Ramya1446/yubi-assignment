from datetime import date

import pytest

from bondengine.calendar import HolidayCalendar, calendar_from_spec
from bondengine.synth import IN_CAL

IN = calendar_from_spec(IN_CAL)


def test_fixed_rule_holidays_and_weekends():
    assert not IN.is_business_day(date(2027, 1, 26))   # Republic Day (Tue)
    assert not IN.is_business_day(date(2026, 12, 5))   # Saturday
    assert IN.is_business_day(date(2026, 12, 7))


@pytest.mark.parametrize("d,conv,exp", [
    (date(2027, 1, 26), "FOLLOWING", date(2027, 1, 27)),
    (date(2027, 1, 26), "PRECEDING", date(2027, 1, 25)),
    (date(2026, 10, 31), "FOLLOWING", date(2026, 11, 2)),           # Sat -> Mon next month
    (date(2026, 10, 31), "MODIFIED_FOLLOWING", date(2026, 10, 30)),  # stays in October
    (date(2026, 8, 1), "MODIFIED_PRECEDING", date(2026, 8, 3)),      # Sat 1-Aug stays in August
    (date(2026, 8, 1), "UNADJUSTED", date(2026, 8, 1)),
])
def test_adjust(d, conv, exp):
    assert IN.adjust(d, conv) == exp


def test_add_business_days_skips_holidays():
    assert IN.add_business_days(date(2027, 1, 25), 1) == date(2027, 1, 27)
    assert IN.add_business_days(date(2027, 1, 27), -1) == date(2027, 1, 25)
    assert IN.business_days_between(date(2027, 1, 22), date(2027, 1, 27)) == 2


def test_corrupt_calendar_fails_loudly():
    cal = HolidayCalendar("ALLWEEKEND", weekend=frozenset(range(7)))
    with pytest.raises(ValueError):
        cal.adjust(date(2026, 1, 1), "FOLLOWING")
