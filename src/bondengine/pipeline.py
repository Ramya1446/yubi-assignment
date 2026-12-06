"""End-to-end run: inputs directory -> validated snapshot -> curve -> prices,
yields, risk, spreads, demand elasticity -> reports.

Each stage is a pure function of its inputs; the run is deterministic and its
outputs carry content hashes (input snapshot hash + output file hashes).
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import median

import numpy as np

from . import demand
from .curve import ZeroCurve, bootstrap
from .engine import BondEngine
from .io import load_inputs
from .marketdata import build_snapshot


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fmt(x, nd=6):
    if x is None:
        return ""
    if isinstance(x, (float, np.floating)):
        return "" if not np.isfinite(x) else f"{float(x):.{nd}f}"
    return str(x)


def run(input_dir: Path, out_dir: Path, *, verbose: bool = True) -> dict:
    t0 = time.perf_counter()
    timings: dict[str, float] = {}

    def lap(name: str, start: float) -> float:
        now = time.perf_counter()
        timings[name] = round((now - start) * 1e3, 3)
        return now

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    inp = load_inputs(Path(input_dir))
    cfg = inp["config"]
    as_of = datetime.fromisoformat(cfg["as_of"])
    trade_date = date.fromisoformat(cfg["trade_date"])
    t = lap("load_inputs_ms", t0)

    engine = BondEngine(inp["bonds"], inp["calendars"])
    t = lap("build_schedules_ms", t)

    snap = build_snapshot(inp["quotes"], as_of,
                          max_age=timedelta(hours=float(cfg.get("max_quote_age_hours", 24))))
    rejections = inp["malformed"] + snap.rejections
    t = lap("validate_market_data_ms", t)

    ids = list(engine.bonds)
    settles = {b: engine.settlement(b, trade_date) for b in ids}
    batch = engine.compile(settles)
    row_of = {r.bond_id: i for i, r in enumerate(batch.rows)}
    n = len(ids)
    t = lap("compile_cashflows_ms", t)

    # ---- observed clean prices (convert yield quotes with the bond's own convention)
    clean_obs = np.full(n, np.nan)
    n_src = np.zeros(n, dtype=int)
    yq_ids, yq_y = [], []
    for bid, cq in snap.quotes.items():
        if bid not in row_of:
            rejections.append({"bond_id": bid, "source": "*", "timestamp": "", "reason": "UNKNOWN_BOND",
                               "detail": "quote for bond without term sheet"})
            continue
        i = row_of[bid]
        n_src[i] = cq.n_sources
        if cq.quote_type == "PRICE":
            clean_obs[i] = cq.mid
        else:
            yq_ids.append(i)
            yq_y.append(cq.mid)
    if yq_ids:
        y_full = np.full(n, 0.05)
        y_full[yq_ids] = yq_y
        clean_obs[yq_ids] = batch.price_from_yield(y_full)["clean"][yq_ids]

    # ---- curve
    cspec = inp["curve"]
    skipped: list[str] = []
    if cspec.get("method", "bootstrap") == "zero_rates":
        p = np.array(cspec["pillars"], dtype=float)
        anchor = min(settles.values())
        curve = ZeroCurve.from_zero_rates(anchor, p[:, 0], p[:, 1])
    else:
        insts = []
        for bid in cspec["instruments"]:
            i = row_of.get(bid)
            if i is None or not np.isfinite(clean_obs[i]):
                skipped.append(bid)
                continue
            r = batch.rows[i]
            insts.append((bid, [(float(f.tau), float(f.amount)) for f in r.flows],
                          float(clean_obs[i] + float(r.accrued))))
        anchor = settles[cspec["instruments"][0]]
        curve, sk = bootstrap(anchor, insts)
        skipped += sk
    curve_reprice_err = 0.0
    for bid in cspec.get("instruments", []):
        i = row_of.get(bid)
        if i is not None and np.isfinite(clean_obs[i]) and bid not in skipped:
            model = batch.curve_dirty(curve)[i] - batch.packed.accrued[i]
            curve_reprice_err = max(curve_reprice_err, abs(model - clean_obs[i]))
    t = lap("curve_bootstrap_ms", t)

    # ---- yields, spreads, risk
    quoted = np.isfinite(clean_obs)
    ytm, conv = batch.yield_from_clean(np.where(quoted, clean_obs, 100.0))
    z, zconv = batch.zspread(curve, np.where(quoted, clean_obs, 100.0))
    ratings = [engine.bonds[b].meta.get("rating", "NR") for b in ids]
    peer: dict[str, float] = {}
    for rt in set(ratings):
        vals = [z[i] for i in range(n) if ratings[i] == rt and quoted[i] and zconv[i]]
        if vals:
            peer[rt] = float(median(vals))
    all_z = [z[i] for i in range(n) if quoted[i] and zconv[i]]
    peer_z = np.array([peer.get(ratings[i], float(median(all_z)) if all_z else 0.0) for i in range(n)])
    model_dirty = batch.curve_dirty(curve, peer_z)
    model_clean = model_dirty - batch.packed.accrued
    clean_final = np.where(quoted, clean_obs, model_clean)
    source = np.where(quoted, "QUOTE", "MODEL_PEER_SPREAD")
    ytm_m, conv_m = batch.yield_from_clean(clean_final, guess=np.where(np.isfinite(ytm), ytm, 0.07))
    ytm = np.where(quoted, ytm, ytm_m)
    conv = np.where(quoted, conv, conv_m)
    z = np.where(quoted, z, peer_z)
    risk = batch.price_from_yield(np.where(np.isfinite(ytm), ytm, 0.07))
    t = lap("yields_spreads_risk_ms", t)

    # ---- yield to worst over call scenarios
    callable_ids = [b for b in ids if engine.bonds[b].calls]
    ytw = ytm.copy()
    if callable_ids:
        cb = engine.compile({b: settles[b] for b in callable_ids}, with_calls=True)
        px = np.array([clean_final[row_of[r.bond_id]] for r in cb.rows])
        ys, ok = cb.yield_from_clean(px)
        for r, yv, okv in zip(cb.rows, ys, ok):
            i = row_of[r.bond_id]
            if okv and r.scenario.startswith("CALL"):
                ytw[i] = min(ytw[i], yv)
    t = lap("yield_to_worst_ms", t)

    # ---- demand elasticity
    obs = {k: (np.array(v[0]), np.array(v[1])) for k, v in inp["rfqs"].items() if k in row_of}
    est = demand.estimate(obs)
    t = lap("demand_elasticity_ms", t)

    # ---- runtime invariant checks (fail loud in the summary, never silently)
    rt_err = np.abs(batch.price_from_yield(np.where(conv, ytm, 0.07))["clean"] - clean_final)
    inv = {
        "dirty_equals_clean_plus_accrued_max_abs": float(np.max(np.abs(
            risk["dirty"] - risk["clean"] - risk["accrued"]))),
        "yield_roundtrip_max_abs_price_err": float(np.max(rt_err[conv])) if conv.any() else None,
        "unconverged_yields": int(np.sum(~conv)),
        "curve_reprice_max_abs_err": float(curve_reprice_err),
        "curve_forwards_min": float(np.min(curve.forward_rates())),
        "ytw_le_ytm_violations": int(np.sum(ytw > ytm + 1e-15)),
        "negative_dirty_prices": int(np.sum(risk["dirty"] <= 0)),
    }
    inv["all_pass"] = bool(inv["dirty_equals_clean_plus_accrued_max_abs"] < 1e-9
                           and (inv["yield_roundtrip_max_abs_price_err"] or 0) < 1e-9
                           and inv["unconverged_yields"] == 0 and inv["curve_reprice_max_abs_err"] < 1e-8
                           and inv["ytw_le_ytm_violations"] == 0 and inv["negative_dirty_prices"] == 0)

    # ---- write outputs
    pricing_path = out_dir / "pricing.csv"
    with open(pricing_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "rating", "day_count", "freq", "yield_conv", "settlement", "price_source",
                    "n_sources", "clean", "accrued", "dirty", "ytm", "ytw", "mod_duration",
                    "mac_duration", "convexity", "dv01", "price_yield_elasticity", "z_spread_bp",
                    "peer_spread_bp", "rich_cheap_bp", "ex_coupon"])
        for i, bid in enumerate(ids):
            b = engine.bonds[bid]
            w.writerow([bid, ratings[i], b.day_count.value, b.frequency, b.yield_convention.value,
                        settles[bid].isoformat(), source[i], int(n_src[i]),
                        _fmt(clean_final[i]), _fmt(risk["accrued"][i]), _fmt(risk["dirty"][i]),
                        _fmt(ytm[i], 8), _fmt(ytw[i], 8), _fmt(risk["modified_duration"][i]),
                        _fmt(risk["macaulay_duration"][i]), _fmt(risk["convexity"][i]),
                        _fmt(risk["dv01"][i], 8), _fmt(risk["yield_elasticity"][i]),
                        _fmt(z[i] * 1e4, 3), _fmt(peer_z[i] * 1e4, 3), _fmt((z[i] - peer_z[i]) * 1e4, 3),
                        int(batch.rows[i].ex_coupon)])
    demand_path = out_dir / "demand.csv"
    with open(demand_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "n_obs", "elasticity", "raw_ols_elasticity", "se", "ci95_low", "ci95_high",
                    "r2", "status", "mid_clean", "optimal_offer", "markup_bps", "offer_rule",
                    "demand_lost_pct_per_bp_richer"])
        for bid, e in est.items():
            i = row_of[bid]
            offer, rule = demand.optimal_offer(float(clean_final[i]), e.elasticity)
            w.writerow([bid, e.n, _fmt(e.elasticity, 3), _fmt(e.raw_elasticity, 3), _fmt(e.se, 3),
                        _fmt(e.ci_low, 3), _fmt(e.ci_high, 3), _fmt(e.r2, 4), e.status,
                        _fmt(clean_final[i], 4), _fmt(offer, 4),
                        _fmt((offer / clean_final[i] - 1) * 1e4, 2), rule,
                        _fmt(demand.demand_loss_per_bp(e.elasticity, float(risk["modified_duration"][i])), 4)])
    rej_path = out_dir / "rejections.csv"
    with open(rej_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["bond_id", "source", "timestamp", "reason", "detail"])
        w.writeheader()
        for r in sorted(rejections, key=lambda r: (r["bond_id"], r["source"], r["reason"])):
            w.writerow(r)
    curve_path = out_dir / "curve.csv"
    with open(curve_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_years", "zero_rate_cc", "fwd_rate_cc_to_pillar"])
        for tt, zr, fw in zip(curve.times, curve.zero_rate(curve.times), curve.forward_rates()):
            w.writerow([_fmt(tt, 6), _fmt(zr, 8), _fmt(fw, 8)])

    # ---- optional self-scoring against synthetic ground truth (never used to price)
    scoring = None
    truth_p = Path(input_dir) / "_truth.json"
    if truth_p.exists():
        tr = json.loads(truth_p.read_text())
        errs = [abs(clean_final[row_of[b]] - v) for b, v in tr["true_clean"].items() if b in row_of]
        mod_errs = [abs(clean_final[row_of[b]] - tr["true_clean"][b]) for b in tr["no_quote"]]
        cov = [est[b].ci_low <= v <= est[b].ci_high for b, v in tr["true_elasticity"].items()
               if b in est and np.isfinite(est[b].ci_low)]
        both = [b for b in tr["true_elasticity"] if b in est and np.isfinite(est[b].raw_elasticity)]
        ae = [abs(est[b].elasticity - tr["true_elasticity"][b]) for b in both]      # same subset
        raw_ae = [abs(est[b].raw_elasticity - tr["true_elasticity"][b]) for b in both]
        thin = [abs(est[b].elasticity - v) for b, v in tr["true_elasticity"].items()
                if b in est and est[b].status == "POOLED_ONLY"]
        scoring = {
            "price_mae_vs_truth": float(np.mean(errs)),
            "price_max_abs_err_vs_truth": float(np.max(errs)),
            "unquoted_model_price_abs_err": [float(x) for x in mod_errs],
            "elasticity_mae_pooled": float(np.mean(ae)) if ae else None,
            "elasticity_mae_raw_ols": float(np.mean(raw_ae)) if raw_ae else None,
            "elasticity_ci95_coverage": float(np.mean(cov)) if cov else None,
            "elasticity_mae_thin_bonds_pooled_only": float(np.mean(thin)) if thin else None,
            "thin_bonds": len(thin),
            "note": "Scored against _truth.json from the synthetic generator; truth is not an engine input.",
        }

    timings["total_ms"] = round((time.perf_counter() - t0) * 1e3, 3)
    summary = {
        "as_of": cfg["as_of"], "trade_date": cfg["trade_date"],
        "bonds": n, "quoted": int(quoted.sum()), "model_priced": int((~quoted).sum()),
        "callable": len(callable_ids), "ex_coupon": int(sum(r.ex_coupon for r in batch.rows)),
        "quotes_in": len(inp["quotes"]) + len(inp["malformed"]), "rejections": len(rejections),
        "rejection_reasons": {k: sum(1 for r in rejections if r["reason"] == k)
                              for k in sorted({r["reason"] for r in rejections})},
        "curve_pillars": int(curve.times.size), "curve_instruments_skipped": skipped,
        "invariants": inv, "timings_ms": timings, "scoring": scoring,
        "snapshot_sha256": snap.content_hash(),
        "output_sha256": {p.name: _sha(p) for p in (pricing_path, demand_path, rej_path, curve_path)},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if verbose:
        _print(summary, ids, clean_final, ytm, risk, z, source)
    return summary


def _print(s, ids, clean, ytm, risk, z, source):
    print(f"\n== Bond pricing run  as_of={s['as_of']}  bonds={s['bonds']} "
          f"(quoted {s['quoted']}, model {s['model_priced']})")
    print(f"   quotes in={s['quotes_in']}  rejected={s['rejections']}  {s['rejection_reasons']}")
    print(f"   curve pillars={s['curve_pillars']}  reprice err={s['invariants']['curve_reprice_max_abs_err']:.2e}")
    print(f"\n{'bond':<14}{'src':<6}{'clean':>11}{'ytm%':>9}{'modD':>8}{'dv01':>9}{'z(bp)':>9}")
    for i, b in enumerate(ids[:12]):
        print(f"{b:<14}{source[i][:5]:<6}{clean[i]:>11.4f}{ytm[i]*100:>9.4f}"
              f"{risk['modified_duration'][i]:>8.3f}{risk['dv01'][i]:>9.5f}{z[i]*1e4:>9.2f}")
    if len(ids) > 12:
        print(f"... {len(ids) - 12} more rows in out/pricing.csv")
    print(f"\n   invariants all_pass={s['invariants']['all_pass']}  timings_ms={s['timings_ms']}")
    if s["scoring"]:
        sc = s["scoring"]
        print(f"   vs truth: price MAE={sc['price_mae_vs_truth']:.4f}  elasticity MAE pooled="
              f"{sc['elasticity_mae_pooled']:.2f} raw={sc['elasticity_mae_raw_ols']:.2f}  "
              f"CI95 coverage={sc['elasticity_ci95_coverage']:.2%}")
