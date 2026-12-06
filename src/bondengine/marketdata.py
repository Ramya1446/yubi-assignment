"""Market-data ingestion and validation.

Quotes are untrusted. Each one passes structural checks (finite, positive, sane
bounds, uncrossed), freshness checks (not stale, not from the future), then a
cross-source robust outlier test (median / MAD). Survivors are consolidated per
bond into a median mid. Every rejection is kept with a reason code, so the
snapshot is auditable, and the snapshot carries a content hash so a pricing
run can be reproduced byte for byte.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from statistics import median


@dataclass(frozen=True)
class Quote:
    bond_id: str
    source: str
    timestamp: datetime
    bid: float
    ask: float
    quote_type: str = "PRICE"   # PRICE (clean, per 100) or YIELD (decimal, e.g. 0.0735)


@dataclass(frozen=True)
class Consolidated:
    bond_id: str
    quote_type: str
    bid: float
    ask: float
    mid: float
    n_sources: int


@dataclass
class Snapshot:
    as_of: datetime
    quotes: dict[str, Consolidated]
    rejections: list[dict] = field(default_factory=list)

    def content_hash(self) -> str:
        payload = {
            "as_of": self.as_of.isoformat(),
            "quotes": {k: asdict(v) for k, v in sorted(self.quotes.items())},
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


PRICE_BOUNDS = (1.0, 1000.0)
YIELD_BOUNDS = (-0.05, 1.0)


def _reject(rej: list, q: Quote, code: str, detail: str = "") -> None:
    rej.append({"bond_id": q.bond_id, "source": q.source, "timestamp": q.timestamp.isoformat(),
                "reason": code, "detail": detail})


def build_snapshot(quotes: list[Quote], as_of: datetime, *, max_age: timedelta = timedelta(hours=24),
                   mad_k: float = 5.0, abs_floor_price: float = 0.25,
                   abs_floor_yield: float = 0.0010) -> Snapshot:
    rej: list[dict] = []
    latest: dict[tuple[str, str], Quote] = {}
    for q in quotes:
        lo, hi = PRICE_BOUNDS if q.quote_type == "PRICE" else YIELD_BOUNDS
        if q.quote_type not in ("PRICE", "YIELD"):
            _reject(rej, q, "BAD_TYPE", q.quote_type)
            continue
        if not (math.isfinite(q.bid) and math.isfinite(q.ask)):
            _reject(rej, q, "NON_FINITE")
            continue
        if not (lo <= q.bid <= hi and lo <= q.ask <= hi):
            _reject(rej, q, "OUT_OF_BOUNDS", f"[{lo}, {hi}]")
            continue
        # Prices: bid <= ask. Yields invert: bid yield >= ask yield.
        crossed = q.bid > q.ask if q.quote_type == "PRICE" else q.bid < q.ask
        if crossed:
            _reject(rej, q, "CROSSED", f"bid={q.bid} ask={q.ask}")
            continue
        if q.timestamp > as_of:
            _reject(rej, q, "FUTURE_TIMESTAMP")
            continue
        if as_of - q.timestamp > max_age:
            _reject(rej, q, "STALE", str(as_of - q.timestamp))
            continue
        key = (q.bond_id, q.source)
        prev = latest.get(key)
        if prev is not None:
            older = prev if prev.timestamp <= q.timestamp else q
            _reject(rej, older, "SUPERSEDED")
        if prev is None or q.timestamp >= prev.timestamp:
            latest[key] = q

    by_bond: dict[str, list[Quote]] = {}
    for q in latest.values():
        by_bond.setdefault(q.bond_id, []).append(q)

    out: dict[str, Consolidated] = {}
    for bid_, qs in sorted(by_bond.items()):
        types = {q.quote_type for q in qs}
        if len(types) > 1:  # don't mix yield and price quotes silently
            for q in qs:
                _reject(rej, q, "MIXED_QUOTE_TYPES")
            continue
        qt = types.pop()
        mids = [(q.bid + q.ask) / 2 for q in qs]
        if len(qs) >= 3:
            med = median(mids)
            mad = median(abs(m - med) for m in mids)
            floor = abs_floor_price if qt == "PRICE" else abs_floor_yield
            thr = max(mad_k * 1.4826 * mad, floor)
            keep = []
            for q, m in zip(qs, mids):
                if abs(m - med) > thr:
                    _reject(rej, q, "OUTLIER", f"mid={m:.6f} median={med:.6f} thr={thr:.6f}")
                else:
                    keep.append(q)
            qs = keep
        if not qs:
            continue
        mids = [(q.bid + q.ask) / 2 for q in qs]
        out[bid_] = Consolidated(bid_, qt, median(q.bid for q in qs), median(q.ask for q in qs),
                                 median(mids), len(qs))
    return Snapshot(as_of, out, rej)
