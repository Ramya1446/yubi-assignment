"""Public engine API: term sheets in, vectorised prices/yields/risk out.

Lifecycle
---------
1. ``BondEngine(bonds, calendars)`` validates term sheets and builds schedules once.
2. ``engine.compile(settlements)`` turns each bond into exact cash flows for its
   settlement date and packs them into float64 matrices (cached per settlement).
3. ``batch.price_from_yield`` / ``batch.yield_from_clean`` / ``batch.zspread``
   run the vectorised kernels. This is the only per-tick cost.

The engine is immutable after construction apart from the compile cache, which
is guarded by a lock, so one instance can serve concurrent requests.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import date
from typing import Iterable, Mapping, Sequence

import numpy as np

from .calendar import WEEKENDS_ONLY, HolidayCalendar
from .curve import ZeroCurve
from .errors import TermSheetError
from .kernels import Packed, curve_pv, price_from_yield, yield_from_price, zspread_from_price
from .schedule import CompiledBond, Schedule, build_schedule, compile_for_settlement, settlement_date
from .termsheet import TermSheet


def pack(rows: Sequence[CompiledBond]) -> Packed:
    sizes = np.array([len(r.flows) for r in rows], dtype=np.int64)
    if np.any(sizes == 0):  # compile_for_settlement guarantees >= 1 flow
        raise ValueError("cannot pack a bond with no remaining cash flows")
    offsets = np.zeros(len(rows), dtype=np.int64)
    if len(rows) > 1:
        offsets[1:] = np.cumsum(sizes)[:-1]
    amt = np.fromiter((float(f.amount) for r in rows for f in r.flows), np.float64)
    t = np.fromiter((float(f.t_units) for r in rows for f in r.flows), np.float64)
    tau = np.fromiter((float(f.tau) for r in rows for f in r.flows), np.float64)
    row = np.repeat(np.arange(len(rows), dtype=np.int64), sizes)
    k = np.array([float(r.comp_freq) for r in rows])
    acc = np.array([float(r.accrued) for r in rows])
    return Packed(amt, t, tau, row, offsets, k, acc)


@dataclass
class Batch:
    rows: list[CompiledBond]
    packed: Packed

    @property
    def ids(self) -> list[str]:
        return [r.bond_id for r in self.rows]

    def price_from_yield(self, y) -> dict[str, np.ndarray]:
        return price_from_yield(self.packed, np.broadcast_to(np.asarray(y, float), (self.packed.n,)))

    def yield_from_clean(self, clean, guess=None) -> tuple[np.ndarray, np.ndarray]:
        y, conv, _ = yield_from_price(self.packed, np.broadcast_to(np.asarray(clean, float),
                                                                    (self.packed.n,)), guess)
        return y, conv

    def discount_factors(self, curve: ZeroCurve) -> np.ndarray:
        return curve.discount(self.packed.tau)

    def curve_dirty(self, curve: ZeroCurve, spread=0.0) -> np.ndarray:
        s = np.broadcast_to(np.asarray(spread, float), (self.packed.n,)).copy()
        pv, _ = curve_pv(self.packed, self.discount_factors(curve), s)
        return pv

    def zspread(self, curve: ZeroCurve, clean) -> tuple[np.ndarray, np.ndarray]:
        z, conv, _ = zspread_from_price(self.packed, self.discount_factors(curve),
                                        np.broadcast_to(np.asarray(clean, float), (self.packed.n,)))
        return z, conv


class BondEngine:
    def __init__(self, bonds: Iterable[TermSheet], calendars: Mapping[str, HolidayCalendar] | None = None):
        self.calendars = dict(calendars or {})
        self.calendars.setdefault(WEEKENDS_ONLY.name, WEEKENDS_ONLY)
        self.bonds: dict[str, TermSheet] = {}
        self.schedules: dict[str, Schedule] = {}
        for b in bonds:
            if b.bond_id in self.bonds:
                raise TermSheetError(f"duplicate bond_id {b.bond_id}", field="bond_id")
            if b.calendar not in self.calendars:
                raise TermSheetError(f"{b.bond_id}: unknown calendar {b.calendar}", field="calendar")
            self.bonds[b.bond_id] = b
            self.schedules[b.bond_id] = build_schedule(b, self.calendars[b.calendar])
        self._cache: dict[tuple, CompiledBond] = {}
        self._lock = threading.Lock()

    def calendar_of(self, bond_id: str) -> HolidayCalendar:
        return self.calendars[self.bonds[bond_id].calendar]

    def settlement(self, bond_id: str, trade_date: date) -> date:
        return settlement_date(self.bonds[bond_id], self.calendar_of(bond_id), trade_date)

    def _compiled(self, bond_id: str, settle: date, scenario: str = "MAT") -> CompiledBond:
        key = (bond_id, settle, scenario)
        with self._lock:
            hit = self._cache.get(key)
        if hit is not None:
            return hit
        sch = self.schedules[bond_id]
        if scenario == "MAT":
            cb = compile_for_settlement(sch, settle)
        else:
            kind, d = scenario.split(":")
            call = next(c for c in self.bonds[bond_id].calls if c.date.isoformat() == d)
            cb = compile_for_settlement(sch, settle, horizon=call.date, horizon_price=call.price,
                                        scenario=scenario)
        with self._lock:
            self._cache[key] = cb
        return cb

    def compile(self, settlements: Mapping[str, date], *, with_calls: bool = False) -> Batch:
        rows: list[CompiledBond] = []
        for bid, s in settlements.items():
            rows.append(self._compiled(bid, s))
            if with_calls:
                for c in self.bonds[bid].calls:
                    if c.date > s:
                        rows.append(self._compiled(bid, s, f"{c.kind}:{c.date.isoformat()}"))
        return Batch(rows, pack(rows))

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
