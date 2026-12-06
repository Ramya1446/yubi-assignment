import numpy as np
import pytest

from bondengine import demand


def simulate(seed, n_bonds=40, lo=8, hi=120):
    rng = np.random.default_rng(seed)
    obs, true = {}, {}
    for b in range(n_bonds):
        e = rng.uniform(-150, -30)
        n = int(rng.integers(lo, hi))
        p = 100 * (1 + rng.normal(0, 0.003, n))
        qty = 200 * np.exp(e * np.log(p / 100) + rng.normal(0, 0.35, n))
        obs[b], true[b] = (p, qty), e
    return obs, true


def test_recovers_elasticity_with_lots_of_data():
    obs, true = simulate(1, n_bonds=5, lo=3000, hi=3001)
    est = demand.estimate(obs)
    for b, e in true.items():
        assert abs(est[b].elasticity - e) < 4 * est[b].se and est[b].se < 3 and est[b].status == "OK"


def test_ci_coverage_is_calibrated_out_of_sample():
    """Seeds 500-529 were never used during development; nominal 95%."""
    hits = []
    for seed in range(500, 530):
        obs, true = simulate(seed)
        est = demand.estimate(obs)
        hits += [est[b].ci_low <= e <= est[b].ci_high for b, e in true.items()]
    cov = float(np.mean(hits))
    assert 0.925 <= cov <= 0.975, cov


def test_partial_pooling_beats_raw_ols():
    err_pool, err_raw = [], []
    for seed in range(600, 615):
        obs, true = simulate(seed)
        est = demand.estimate(obs)
        for b, e in true.items():
            if np.isfinite(est[b].raw_elasticity):
                err_pool.append(abs(est[b].elasticity - e))
                err_raw.append(abs(est[b].raw_elasticity - e))
    assert np.mean(err_pool) < np.mean(err_raw)


def test_thin_and_degenerate_data():
    obs, _ = simulate(2, n_bonds=10)
    obs["thin"] = (np.array([100.0, 100.1]), np.array([5.0, 4.0]))
    obs["flat"] = (np.full(40, 100.0), np.linspace(1, 9, 40))           # no price variation
    obs["junk"] = (np.array([np.nan, -1, 0] * 10), np.array([1.0] * 30))
    est = demand.estimate(obs)
    for k in ("thin", "flat", "junk"):
        assert est[k].status == "POOLED_ONLY" and np.isfinite(est[k].elasticity)
    assert demand.estimate({"x": obs["thin"]})["x"].status == "INSUFFICIENT"


@pytest.mark.parametrize("e,rule", [(-300.0, "LERNER"), (-50.0, "CAPPED"), (-0.5, "INELASTIC_CAPPED"),
                                    (float("nan"), "INELASTIC_CAPPED")])
def test_optimal_offer(e, rule):
    p, r = demand.optimal_offer(100.0, e)
    assert r == rule and 100.0 < p <= 100.5 + 1e-12
    if rule == "LERNER":
        assert abs(p - 100 * e / (1 + e)) < 1e-12


def test_demand_loss_sign():
    assert demand.demand_loss_per_bp(-50.0, 5.0) == pytest.approx(2.5)  # 50 * 5 * 1bp = 2.5%
