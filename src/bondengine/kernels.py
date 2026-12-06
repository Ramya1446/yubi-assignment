"""Vectorised float64 kernels over a flat (CSR) cash-flow layout.

Layout: all flows of all rows are concatenated into 1-D arrays ``amt``, ``t``,
``tau``; ``row[i]`` is the owning row of flow ``i`` and ``offsets[r]`` the index
of row ``r``'s first flow. Per-row reductions use ``np.add.reduceat``.

Why CSR rather than a padded (rows x max_flows) matrix: a 30-year monthly bond
sets the matrix width to 360 while the median bond has ~20 flows, so a padded
layout spends most of its FLOPs on zeros (measured: 3.6M cells for 0.62M real
flows on the 10k benchmark book).

Determinism: each row's reduction runs over exactly that row's flows, in the
schedule's order, independent of which other rows share the batch -- a bond
prices to the same bits alone or inside a 100k-bond book (tested). Root finding
is per lane: every lane is evaluated each iteration, but a lane's update depends
only on its own values and converged lanes are frozen.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .errors import ConvergenceError

BP = 1e-4


@dataclass(frozen=True)
class Packed:
    amt: np.ndarray       # (F,)
    t: np.ndarray         # (F,) exponent in compounding periods
    tau: np.ndarray       # (F,) ACT/365F years (curve time)
    row: np.ndarray       # (F,) int64 owning row
    offsets: np.ndarray   # (n,) int64 first-flow index per row
    k: np.ndarray         # (n,) compounding frequency
    accrued: np.ndarray   # (n,)

    @property
    def n(self) -> int:
        return self.k.size


def seg_sum(p: Packed, v: np.ndarray) -> np.ndarray:
    return np.add.reduceat(v, p.offsets)


def yield_pv(p: Packed, y: np.ndarray, order: int = 0):
    """PV and derivatives of sum_i amt_i * (1 + y/k)^(-t_i), per row."""
    kf = p.k[p.row]
    base = 1.0 + (y / p.k)[p.row]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        df = base ** (-p.t)
        w = p.amt * df
        pv = seg_sum(p, w)
        if order == 0:
            return pv, None, None
        d1 = seg_sum(p, w * (-p.t / kf) / base)
        if order == 1:
            return pv, d1, None
        d2 = seg_sum(p, w * (p.t * (p.t + 1.0)) / (kf * kf * base * base))
    return pv, d1, d2


def curve_pv(p: Packed, df: np.ndarray, s: np.ndarray, order: int = 0):
    """PV at continuously-compounded spread ``s`` over curve discount factors ``df`` (per flow)."""
    with np.errstate(over="ignore"):
        w = p.amt * df * np.exp(-s[p.row] * p.tau)
    pv = seg_sum(p, w)
    if order == 0:
        return pv, None
    return pv, seg_sum(p, -p.tau * w)


def solve_decreasing(fn, target: np.ndarray, lo: np.ndarray, hi: np.ndarray, x0: np.ndarray,
                     *, xtol: float = 1e-15, ftol: float = 1e-13, max_iter: int = 200):
    """Safeguarded Newton for monotone *decreasing* f, independently per lane.

    ``fn(x) -> (f, f')`` for the whole vector. A Newton step leaving the lane's
    current bracket is replaced by bisection, so a bracketed root always converges
    (bisection alone needs < 60 halvings to reach 1e-15 on these brackets).
    Returns ``(x, converged_mask, iterations)``; un-bracketed lanes return NaN.
    """
    lo = lo.astype(np.float64).copy()
    hi = hi.astype(np.float64).copy()
    x = np.clip(np.where(np.isfinite(x0), x0, 0.5 * (lo + hi)).astype(np.float64), lo, hi)
    n = x.size
    flo, _ = fn(lo)
    fhi, _ = fn(hi)
    bad = ~((flo >= target) & (fhi <= target)) | ~np.isfinite(target)
    done = bad.copy()
    iters = np.zeros(n, dtype=np.int64)
    for _ in range(max_iter):
        if done.all():
            break
        f, d = fn(x)
        g = f - target
        act = ~done
        tol_hit = np.abs(g) <= ftol * np.maximum(1.0, np.abs(target))
        lo = np.where(act & (g > 0), x, lo)
        hi = np.where(act & (g < 0), x, hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            newton = x - g / d
        ok = np.isfinite(newton) & (newton > lo) & (newton < hi)
        nxt = np.where(ok, newton, 0.5 * (lo + hi))
        step = np.abs(nxt - x)
        upd = act & ~tol_hit
        x = np.where(upd, nxt, x)
        iters += act
        fin = tol_hit | (step <= xtol * np.maximum(1.0, np.abs(nxt))) | (hi - lo <= xtol)
        done = done | (act & fin)
    conv = done & ~bad
    x = np.where(bad, np.nan, x)
    return x, conv, iters


def price_from_yield(p: Packed, y: np.ndarray) -> dict[str, np.ndarray]:
    y = np.asarray(y, dtype=np.float64)
    if np.any(y <= -p.k):
        raise ConvergenceError("yield at or below -k: discount base non-positive")
    dirty, d1, d2 = yield_pv(p, y, order=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        mod = -d1 / dirty
        conv = d2 / dirty
    return {
        "dirty": dirty,
        "clean": dirty - p.accrued,
        "accrued": p.accrued,
        "modified_duration": mod,
        "macaulay_duration": mod * (1.0 + y / p.k),
        "convexity": conv,
        "dv01": -d1 * BP,               # per 100 face: price gain for a 1bp fall in yield
        "yield_elasticity": -mod * y,   # (dP/P)/(dy/y)
    }


def yield_from_price(p: Packed, clean: np.ndarray, guess: np.ndarray | None = None):
    target = np.asarray(clean, dtype=np.float64) + p.accrued
    lo = -0.5 * p.k          # base 1+y/k >= 0.5: below that a "yield" is a data error
    hi = np.full(p.n, 10.0)  # 1000%: likewise
    x0 = guess if guess is not None else np.full(p.n, 0.07)

    def fn(x):
        pv, d1, _ = yield_pv(p, x, order=1)
        return pv, d1

    return solve_decreasing(fn, target, lo, hi, x0)


def zspread_from_price(p: Packed, df: np.ndarray, clean: np.ndarray):
    target = np.asarray(clean, dtype=np.float64) + p.accrued
    lo = np.full(p.n, -0.5)
    hi = np.full(p.n, 5.0)

    def fn(x):
        return curve_pv(p, df, x, order=1)

    return solve_decreasing(fn, target, lo, hi, np.zeros(p.n))
