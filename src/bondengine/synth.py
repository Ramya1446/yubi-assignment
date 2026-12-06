"""Seeded synthetic market generator (out-of-sample data on demand).

Produces a coherent universe: a Nelson–Siegel sovereign curve, sovereign
benchmarks priced off it, corporates priced at rating spreads with randomly
drawn conventions (day counts, frequencies, stubs, step-ups, amortisation,
calls, ex-coupon), multi-source noisy quotes with deliberately injected
corruptions, and RFQ data drawn from a known constant-elasticity demand curve.
The ground truth is written next to the data so the pipeline can score itself.
Nothing in the engine reads the truth file to price.
"""
from __future__ import annotations

import csv
import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from .calendar import calendar_from_spec
from .curve import ZeroCurve
from .dates import add_months
from .engine import BondEngine
from .termsheet import TermSheet

IN_CAL = {
    "name": "IN",
    "weekend": [5, 6],
    # Fixed-date national/bank holidays only. Floating festival holidays (Holi,
    # Diwali, ...) must be loaded from the official RBI/FIMMDA list as explicit dates.
    "fixed_date_rules": [{"month": 1, "day": 26}, {"month": 5, "day": 1},
                         {"month": 8, "day": 15}, {"month": 10, "day": 2},
                         {"month": 12, "day": 25}],
    "rule_years": [2000, 2080],
    "holidays": [],
}
RATING_SPREAD_BP = {"AAA": 60, "AA+": 95, "AA": 135, "A": 230}


def nelson_siegel(t, b0, b1, b2, lam):
    t = np.maximum(np.asarray(t, float), 1e-6)
    x = t / lam
    f = (1 - np.exp(-x)) / x
    return b0 + b1 * f + b2 * (f - np.exp(-x))


def _rnd_date(rng, lo: date, hi: date) -> date:
    return lo + timedelta(days=int(rng.integers(0, max(1, (hi - lo).days))))


def generate(out_dir: Path, seed: int = 7, n_corporates: int = 48,
             trade_date: date = date(2026, 12, 4)) -> dict:
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal = calendar_from_spec(IN_CAL)
    as_of = datetime.combine(trade_date, datetime.min.time()) + timedelta(hours=17)
    settle = cal.add_business_days(trade_date, 1)

    ns = dict(b0=float(rng.uniform(0.066, 0.074)), b1=float(rng.uniform(-0.015, 0.002)),
              b2=float(rng.uniform(-0.01, 0.012)), lam=float(rng.uniform(1.0, 3.0)))
    grid = np.linspace(0.05, 45, 400)
    true_curve = ZeroCurve.from_zero_rates(settle, grid, nelson_siegel(grid, **ns))

    bonds: list[dict] = []
    # ---- sovereign benchmarks (G-Sec style: semi-annual, 30/360, T+1)
    for yrs in (1, 2, 3, 5, 7, 10, 14, 20, 30):
        mat = add_months(settle, 12 * yrs + int(rng.integers(-2, 3)))
        issue = add_months(mat, -12 * (yrs + int(rng.integers(1, 5))))
        par = float(nelson_siegel(yrs, **ns))
        cpn = round(2 * (math.exp(par / 2) - 1) * 100, 2)
        bonds.append(dict(bond_id=f"GS{mat.year}_{yrs:02d}Y", issue_date=issue.isoformat(),
                          maturity_date=mat.isoformat(), coupon_rate=f"{cpn:.2f}", frequency=2,
                          day_count="30/360", calendar="IN", settlement_days=1,
                          business_day_convention="FOLLOWING", issuer="GOI", rating="SOV",
                          sector="SOVEREIGN"))
    bench_ids = [b["bond_id"] for b in bonds]

    # ---- corporates with heterogeneous conventions
    styles = ["IN_ANNUAL", "IN_ANNUAL", "SEMI_ICMA", "QUARTERLY_30E", "ZERO", "MONTHLY_30"]
    for i in range(n_corporates):
        style = styles[int(rng.integers(0, len(styles)))]
        rating = ["AAA", "AA+", "AA", "A"][int(rng.integers(0, 4))]
        tenor_m = int(rng.integers(14, 12 * 15))
        mat = _rnd_date(rng, add_months(trade_date, tenor_m), add_months(trade_date, tenor_m + 1))
        issue = _rnd_date(rng, add_months(trade_date, -60), add_months(trade_date, -1))
        if issue >= mat - timedelta(days=200):
            issue = mat - timedelta(days=400)
        d = dict(bond_id=f"CORP{i:03d}", issue_date=issue.isoformat(), maturity_date=mat.isoformat(),
                 calendar="IN", settlement_days=1, issuer=f"ISSUER{i % 17:02d}", rating=rating,
                 sector=["NBFC", "PSU", "INFRA", "BANK"][i % 4])
        spread = RATING_SPREAD_BP[rating] + float(rng.normal(0, 15))
        base_y = float(nelson_siegel(max(0.5, (mat - trade_date).days / 365), **ns)) + spread * 1e-4
        cpn = round(base_y * 100 + float(rng.normal(0, 0.4)), 2)
        if style == "IN_ANNUAL":
            d.update(frequency=1, day_count="ACT/365L", ex_coupon_days=15,
                     maturity_convention="PRECEDING", yield_convention="ANNUAL_ACT365")
        elif style == "SEMI_ICMA":
            d.update(frequency=2, day_count="ACT/ACT-ICMA", eom=bool(rng.integers(0, 2)))
        elif style == "QUARTERLY_30E":
            d.update(frequency=4, day_count="30E/360", business_day_convention="MODIFIED_FOLLOWING")
        elif style == "MONTHLY_30":
            d.update(frequency=12, day_count="30/360", ex_coupon_days=7)
        else:
            d.update(frequency=0, day_count="ACT/365F", coupon_rate="0", compounding_frequency=1)
        if d["frequency"]:
            d["coupon_rate"] = f"{max(cpn, 0.5):.2f}"
            r = rng.random()
            if r < 0.15:
                d["stub"] = "LONG"
            if rng.random() < 0.12:
                d["coupon_steps"] = [{"effective": add_months(issue, 24).isoformat(),
                                      "rate": f"{float(d['coupon_rate']) + 0.5:.2f}"}]
            ts = TermSheet.from_dict(d)
            sch_dates = [p.accrual_end for p in BondEngine([ts], {"IN": cal}).schedules[d["bond_id"]].periods]
            future = [x for x in sch_dates[:-1] if x > settle + timedelta(days=40)]
            if future and rng.random() < 0.15:
                n_am = min(3, len(future))
                picks = sorted(set(future[-n_am * 2::2][:n_am]))
                d["amortization"] = [{"date": x.isoformat(), "amount": "20"} for x in picks]
            if future and rng.random() < 0.2:
                c = future[len(future) // 2]
                d["calls"] = [{"date": c.isoformat(), "price": "100", "kind": "CALL"}]
        bonds.append(d)

    (out_dir / "bonds.json").write_text(json.dumps(bonds, indent=1))
    (out_dir / "calendars.json").write_text(json.dumps([IN_CAL], indent=1))
    (out_dir / "curve.json").write_text(json.dumps({"method": "bootstrap", "instruments": bench_ids},
                                                   indent=1))
    (out_dir / "run.json").write_text(json.dumps({"as_of": as_of.isoformat(),
                                                  "trade_date": trade_date.isoformat(),
                                                  "max_quote_age_hours": 24}, indent=1))

    # ---- true prices
    ts_all = [TermSheet.from_dict(b) for b in bonds]
    eng = BondEngine(ts_all, {"IN": cal})
    settles = {t.bond_id: eng.settlement(t.bond_id, trade_date) for t in ts_all}
    batch = eng.compile(settles)
    spreads = np.array([0.0 if b.get("rating") == "SOV" else
                        (RATING_SPREAD_BP[b["rating"]] + rng.normal(0, 15)) * 1e-4 for b in bonds])
    dirty = batch.curve_dirty(true_curve, spreads)
    clean = dirty - batch.packed.accrued
    ytm, _ = batch.yield_from_clean(clean)

    # ---- quotes (3-4 sources), some yield-quoted, plus injected corruptions
    rows = []
    sources = ["SRC_A", "SRC_B", "SRC_C", "SRC_D"]
    no_quote = {bonds[-1]["bond_id"], bonds[-2]["bond_id"]}  # force model fallback
    for b, c, y in zip(bonds, clean, ytm):
        if b["bond_id"] in no_quote:
            continue
        yq = b.get("rating") not in ("SOV",) and rng.random() < 0.25
        for s in sources[: int(rng.integers(3, 5))]:
            ts = as_of - timedelta(minutes=int(rng.integers(1, 600)))
            if yq:
                m = y + rng.normal(0, 0.0003)
                h = abs(rng.normal(0.0004, 0.0001))
                rows.append([b["bond_id"], s, ts.isoformat(), f"{m + h:.6f}", f"{m - h:.6f}", "YIELD"])
            else:
                m = c + rng.normal(0, 0.02)
                h = abs(rng.normal(0.06, 0.02))
                rows.append([b["bond_id"], s, ts.isoformat(), f"{m - h:.4f}", f"{m + h:.4f}", "PRICE"])
    corp = [b["bond_id"] for b in bonds if b.get("rating") != "SOV" and b["bond_id"] not in no_quote]
    pick = list(rng.choice(corp, size=6, replace=False))
    rows.append([pick[0], "SRC_X", (as_of - timedelta(hours=60)).isoformat(), "99.0", "99.2", "PRICE"])  # stale
    rows.append([pick[1], "SRC_X", (as_of - timedelta(minutes=5)).isoformat(), "101.5", "100.9", "PRICE"])  # crossed
    rows.append([pick[2], "SRC_X", (as_of + timedelta(hours=2)).isoformat(), "99.0", "99.1", "PRICE"])  # future
    rows.append([pick[3], "SRC_X", (as_of - timedelta(minutes=5)).isoformat(), "nan", "99.1", "PRICE"])  # NaN
    rows.append([pick[4], "SRC_X", (as_of - timedelta(minutes=5)).isoformat(), "not_a_number", "1", "PRICE"])  # malformed
    i5 = [b["bond_id"] for b in bonds].index(pick[5])
    if not any(r[0] == pick[5] and r[5] == "YIELD" for r in rows):
        bad = clean[i5] + 4.0
        rows.append([pick[5], "SRC_X", (as_of - timedelta(minutes=5)).isoformat(), f"{bad - .05:.4f}",
                     f"{bad + .05:.4f}", "PRICE"])  # fat-finger outlier
    with open(out_dir / "quotes.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "source", "timestamp", "bid", "ask", "quote_type"])
        w.writerows(rows)

    # ---- RFQs from a known demand curve
    true_e = {}
    with open(out_dir / "rfq.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "timestamp", "price", "quantity"])
        for b, c in zip(bonds, clean):
            if b.get("rating") == "SOV":
                continue
            e = float(rng.uniform(-600, -100))  # 1% richer price => 1x-6x less size
            true_e[b["bond_id"]] = e
            n = int(rng.integers(8, 120))   # some bonds deliberately too thin to estimate alone
            q0 = float(rng.uniform(50, 500))
            for j in range(n):
                p = c * (1 + rng.normal(0, 0.003))
                q = q0 * math.exp(e * math.log(p / c) + rng.normal(0, 0.35))
                w.writerow([b["bond_id"], (as_of - timedelta(minutes=7 * j)).isoformat(),
                            f"{p:.4f}", f"{q:.2f}"])

    truth = {"seed": seed, "nelson_siegel": ns, "settlement": settle.isoformat(),
             "true_clean": {b["bond_id"]: float(c) for b, c in zip(bonds, clean)},
             "true_spread": {b["bond_id"]: float(s) for b, s in zip(bonds, spreads)},
             "true_elasticity": true_e, "no_quote": sorted(no_quote),
             "corrupted": [str(x) for x in pick]}
    (out_dir / "_truth.json").write_text(json.dumps(truth, indent=1))
    return truth


def random_termsheets(rng: np.random.Generator, n: int, as_of: date) -> list[TermSheet]:
    """Fast random universe for benchmarks / property tests (no market data)."""
    dcs = ["30/360", "30E/360", "ACT/ACT-ICMA", "ACT/365F", "ACT/365L", "ACT/ACT-ISDA", "ACT/360"]
    out = []
    for i in range(n):
        f = [1, 2, 2, 4, 12][int(rng.integers(0, 5))]
        issue = as_of - timedelta(days=int(rng.integers(30, 3650)))
        mat = as_of + timedelta(days=int(rng.integers(60, 365 * 30)))
        out.append(TermSheet.from_dict(dict(
            bond_id=f"B{i:06d}", issue_date=issue.isoformat(), maturity_date=mat.isoformat(),
            coupon_rate=f"{rng.uniform(0.5, 12):.3f}", frequency=f,
            day_count=dcs[int(rng.integers(0, len(dcs)))], eom=bool(rng.integers(0, 2)),
            stub=["SHORT", "LONG"][int(rng.integers(0, 2))],
            ex_coupon_days=int(rng.choice([0, 0, 7, 15])),
            yield_convention=["STREET", "ANNUAL_ACT365"][int(rng.integers(0, 2))])))
    return out
