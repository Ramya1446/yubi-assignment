"""File loaders. Formats are documented in README §Input formats."""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

from .calendar import HolidayCalendar, load_calendars
from .errors import MarketDataError
from .marketdata import Quote
from .termsheet import TermSheet


def load_bonds(path: Path) -> list[TermSheet]:
    raw = json.loads(Path(path).read_text())
    return [TermSheet.from_dict(d) for d in raw]


def load_quotes(path: Path) -> tuple[list[Quote], list[dict]]:
    """Malformed rows are returned as rejections instead of aborting the run."""
    quotes, bad = [], []
    with open(path, newline="") as fh:
        for i, row in enumerate(csv.DictReader(fh), start=2):
            try:
                quotes.append(Quote(
                    bond_id=row["bond_id"].strip(),
                    source=row["source"].strip(),
                    timestamp=datetime.fromisoformat(row["timestamp"].strip()),
                    bid=float(row["bid"]),
                    ask=float(row["ask"]),
                    quote_type=(row.get("quote_type") or "PRICE").strip().upper(),
                ))
            except (KeyError, ValueError, AttributeError) as exc:
                bad.append({"bond_id": (row.get("bond_id") or "?"), "source": row.get("source") or "?",
                            "timestamp": row.get("timestamp") or "", "reason": "MALFORMED_ROW",
                            "detail": f"line {i}: {exc}"})
    return quotes, bad


def load_rfqs(path: Path) -> dict[str, tuple[list[float], list[float]]]:
    out: dict[str, tuple[list[float], list[float]]] = {}
    if not Path(path).exists():
        return out
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                p, q = float(row["price"]), float(row["quantity"])
            except (KeyError, ValueError):
                continue
            ps, qs = out.setdefault(row["bond_id"].strip(), ([], []))
            ps.append(p)
            qs.append(q)
    return out


def load_config(path: Path) -> dict:
    cfg = json.loads(Path(path).read_text())
    for k in ("as_of", "trade_date"):
        if k not in cfg:
            raise MarketDataError(f"run config missing '{k}'")
    return cfg


def load_inputs(d: Path) -> dict:
    d = Path(d)
    cals: dict[str, HolidayCalendar] = load_calendars(d / "calendars.json") \
        if (d / "calendars.json").exists() else {}
    quotes, bad = load_quotes(d / "quotes.csv")
    return {
        "config": load_config(d / "run.json"),
        "calendars": cals,
        "bonds": load_bonds(d / "bonds.json"),
        "quotes": quotes,
        "malformed": bad,
        "curve": json.loads((d / "curve.json").read_text()),
        "rfqs": load_rfqs(d / "rfq.csv"),
    }
