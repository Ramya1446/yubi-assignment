"""Throughput / latency benchmark: vectorised engine vs. a scalar pure-Python baseline."""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import time
from datetime import date

import numpy as np

from .curve import ZeroCurve
from .engine import BondEngine
from .synth import random_termsheets


def _pct(xs, q):
    return float(np.percentile(np.asarray(xs) * 1e3, q))


def scalar_price(rows, ys):
    """Baseline: idiomatic per-bond, per-flow Python loop (what a naive engine does)."""
    out = []
    for r, y in zip(rows, ys):
        k = r.comp_freq
        base = 1.0 + y / k
        pv = 0.0
        for f in r.flows:
            pv += float(f.amount) * math.pow(base, -float(f.t_units))
        out.append(pv - float(r.accrued))
    return np.array(out)


def run(n_bonds: int = 10_000, ticks: int = 30, seed: int = 42, scalar_sample: int = 2000) -> dict:
    rng = np.random.default_rng(seed)
    as_of = date(2026, 12, 7)
    t0 = time.perf_counter()
    bonds = random_termsheets(rng, n_bonds, as_of)
    eng = BondEngine(bonds)
    t_sched = time.perf_counter() - t0
    t0 = time.perf_counter()
    batch = eng.compile({b.bond_id: as_of for b in bonds})
    t_comp = time.perf_counter() - t0
    flows = int(np.count_nonzero(batch.packed.amt))

    y0 = rng.uniform(0.02, 0.12, n_bonds)
    price_lat, yield_lat, z_lat = [], [], []
    curve = ZeroCurve.from_zero_rates(as_of, [0.5, 1, 2, 5, 10, 30], [0.065, 0.066, 0.068, 0.07, 0.071, 0.072])
    for k in range(ticks):
        y = y0 + rng.normal(0, 0.0005, n_bonds)       # a market tick
        s = time.perf_counter()
        res = batch.price_from_yield(y)
        price_lat.append(time.perf_counter() - s)
        s = time.perf_counter()
        yy, conv = batch.yield_from_clean(res["clean"], guess=y0)
        yield_lat.append(time.perf_counter() - s)
        if k < 5:
            s = time.perf_counter()
            batch.zspread(curve, res["clean"])
            z_lat.append(time.perf_counter() - s)
    assert conv.all(), "benchmark yields failed to converge"
    roundtrip = float(np.max(np.abs(yy - y)))

    m = min(scalar_sample, n_bonds)
    s = time.perf_counter()
    sc = scalar_price(batch.rows[:m], y[:m])
    t_scalar = (time.perf_counter() - s) * (n_bonds / m)
    parity = float(np.max(np.abs(sc - res["clean"][:m])))

    # determinism: re-run full pricing and hash the bytes
    h1 = hashlib.sha256(batch.price_from_yield(y)["clean"].tobytes()).hexdigest()
    h2 = hashlib.sha256(batch.price_from_yield(y)["clean"].tobytes()).hexdigest()
    # batch-composition invariance on a random subset
    idx = rng.choice(n_bonds, size=min(200, n_bonds), replace=False)
    sub = eng.compile({bonds[i].bond_id: as_of for i in idx})
    sub_px = sub.price_from_yield(y[idx])["clean"]
    batch_invariant = bool(np.array_equal(sub_px, res["clean"][idx]))

    p50 = _pct(price_lat, 50)
    return {
        "env": {"python": platform.python_version(), "numpy": np.__version__,
                "machine": platform.machine(), "cpus": os.cpu_count(), "threads": "numpy default"},
        "n_bonds": n_bonds, "cash_flows": flows, "ticks": ticks,
        "schedule_build_s": round(t_sched, 3), "compile_s": round(t_comp, 3),
        "price_full_book_ms": {"p50": round(p50, 3), "p99": round(_pct(price_lat, 99), 3)},
        "ytm_solve_full_book_ms": {"p50": round(_pct(yield_lat, 50), 3), "p99": round(_pct(yield_lat, 99), 3)},
        "zspread_solve_full_book_ms": {"p50": round(_pct(z_lat, 50), 3)},
        "pricing_throughput_bonds_per_s": round(n_bonds / (p50 / 1e3)),
        "scalar_baseline_full_book_ms": round(t_scalar * 1e3, 1),
        "speedup_vs_scalar": round(t_scalar * 1e3 / p50, 1),
        "scalar_vs_vector_max_abs_diff": parity,
        "yield_roundtrip_max_abs_err": roundtrip,
        "deterministic_rerun_identical": h1 == h2,
        "batch_composition_bitwise_invariant": batch_invariant,
    }


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps(run(), indent=2))
