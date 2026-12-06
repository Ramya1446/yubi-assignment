import os
from datetime import date

import pytest
from hypothesis import HealthCheck, settings

# Deterministic property testing: same examples on every run / machine.
settings.register_profile("ci", derandomize=True, deadline=None, max_examples=120,
                          suppress_health_check=[HealthCheck.too_slow])
settings.register_profile("deep", derandomize=False, deadline=None, max_examples=2000,
                          suppress_health_check=[HealthCheck.too_slow])
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))


@pytest.fixture
def d():
    return lambda s: date.fromisoformat(s)
