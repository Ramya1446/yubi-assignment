"""Zero curve with log-linear discount-factor interpolation, plus bootstrapping.

Interpolating linearly in ``-ln DF(t) = r(t)·t`` gives piecewise-flat
instantaneous forwards: DFs stay positive and monotone whenever pillar zero rates
imply positive forwards, and a bump to one pillar only moves the two adjacent
segments (local, which keeps key-rate risk interpretable). Time axis: ACT/365F
years from the curve date.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from fractions import Fraction

import numpy as np

from .errors import ConvergenceError, MarketDataError


@dataclass(frozen=True)
class ZeroCurve:
    as_of: date
    times: np.ndarray       # strictly increasing, > 0
    log_df: np.ndarray      # ln DF at each pillar (negative for positive rates)

    def __post_init__(self):
        t = np.asarray(self.times, dtype=np.float64)
        if t.ndim != 1 or t.size == 0:
            raise MarketDataError("curve needs at least one pillar")
        if not np.all(np.isfinite(t)) or not np.all(np.isfinite(self.log_df)):
            raise MarketDataError("curve pillars must be finite")
        if t[0] <= 0 or np.any(np.diff(t) <= 0):
            raise MarketDataError("curve pillar times must be positive and strictly increasing")

    @classmethod
    def from_zero_rates(cls, as_of: date, times, rates_cc) -> "ZeroCurve":
        t = np.asarray(times, dtype=np.float64)
        r = np.asarray(rates_cc, dtype=np.float64)
        return cls(as_of, t, -r * t)

    def discount(self, tau: np.ndarray) -> np.ndarray:
        tau = np.asarray(tau, dtype=np.float64)
        t, l = self.times, self.log_df
        x = np.concatenate(([0.0], t))
        y = np.concatenate(([0.0], l))
        out = np.interp(tau, x, y)
        if t.size >= 2:
            fwd = (l[-1] - l[-2]) / (t[-1] - t[-2])
        else:
            fwd = l[-1] / t[-1]
        beyond = tau > t[-1]
        out = np.where(beyond, l[-1] + fwd * (tau - t[-1]), out)
        return np.exp(out)

    def zero_rate(self, tau) -> np.ndarray:
        tau = np.asarray(tau, dtype=np.float64)
        return -np.log(self.discount(tau)) / tau

    def forward_rates(self) -> np.ndarray:
        x = np.concatenate(([0.0], self.times))
        y = np.concatenate(([0.0], self.log_df))
        return -np.diff(y) / np.diff(x)


def bootstrap(as_of: date, instruments: list[tuple[str, list[tuple[float, float]], float]],
              *, tol: float = 1e-13) -> tuple[ZeroCurve, list[str]]:
    """Sequentially bootstrap pillars so every instrument reprices exactly.

    ``instruments``: (id, [(tau, amount), ...], dirty_price) -- flows already
    compiled for the curve date. Each instrument adds a pillar at its last flow;
    flows between the previous pillar and the new one depend on the unknown
    pillar, so each step is a 1-D monotone root find (safeguarded Newton).
    Instruments whose maturity duplicates an existing pillar are skipped and
    reported rather than silently averaged.
    """
    inst = sorted(instruments, key=lambda x: max(t for t, _ in x[1]))
    times: list[float] = []
    logs: list[float] = []
    skipped: list[str] = []
    for iid, flows, dirty in inst:
        if not flows or dirty <= 0 or not np.isfinite(dirty):
            skipped.append(iid)
            continue
        taus = np.array([f[0] for f in flows], dtype=np.float64)
        amts = np.array([f[1] for f in flows], dtype=np.float64)
        T = float(taus.max())
        if times and T <= times[-1] + 1e-9:
            skipped.append(iid)
            continue

        def pv(r: float) -> tuple[float, float]:
            c = ZeroCurve(as_of, np.array(times + [T]), np.array(logs + [-r * T]))
            df = c.discount(taus)
            # d/dr via exact derivative of interpolated log DF w.r.t. the new pillar
            prev_t = times[-1] if times else 0.0
            w = np.where(taus > prev_t, (taus - prev_t) / (T - prev_t), 0.0)
            if len(times) == 0:
                w = taus / T
            beyond = taus > T
            if np.any(beyond):
                w = np.where(beyond, 1.0 + (taus - T) / (T - prev_t), w)
            dlog = -T * w
            return float(np.sum(amts * df)), float(np.sum(amts * df * dlog))

        lo, hi, r = -0.5, 2.0, 0.07
        for _ in range(200):
            f, d = pv(r)
            g = f - dirty
            if abs(g) <= tol * max(1.0, dirty):
                break
            if g > 0:
                lo = r
            else:
                hi = r
            nr = r - g / d if d != 0 else 0.5 * (lo + hi)
            if not (lo < nr < hi):
                nr = 0.5 * (lo + hi)
            if abs(nr - r) < 1e-16:
                r = nr
                break
            r = nr
        else:  # pragma: no cover
            raise ConvergenceError(f"bootstrap failed for {iid}")
        if pv(r)[0] - dirty > 1e-8 * max(1.0, dirty) or pv(r)[0] - dirty < -1e-8 * max(1.0, dirty):
            raise ConvergenceError(f"bootstrap residual too large for {iid}")
        times.append(T)
        logs.append(-r * T)
    if not times:
        raise MarketDataError("no usable curve instruments")
    return ZeroCurve(as_of, np.array(times), np.array(logs)), skipped


def tau(as_of: date, d: date) -> float:
    return float(Fraction((d - as_of).days, 365))
