# Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, high-throughput fixed-income pricing engine. It takes term sheets and a noisy, multi-source
market snapshot and produces clean/dirty prices, accrued interest, yields (YTM / YTW), duration, convexity,
DV01, z-spreads to a bootstrapped curve, and a statistically calibrated **price elasticity of demand** per bond.
Everything runs from one command.

```bash
make run
```

This builds the container (base image pinned by digest, every dependency pinned by version **and** sha256),
then runs, end to end in about 30 s: the full test suite, a pricing run on `data/sample`, a fresh
**out-of-sample** market that is generated, priced and self-scored, and a 10,000-bond benchmark.

Without Docker (Python 3.11–3.13):

```bash
make run-local
```

---

## 1. Architectural execution flow

```
 term sheets (JSON) ──► TermSheet.validate ──► build_schedule ─────────► Schedule (exact, immutable, cached)
                           strict, typed        anchor-rolled dates,       Fractions: coupons, principal,
                           errors w/ field      stubs, EOM, step-ups,      year fractions, period units
                                                amortisation, calls
                                                     │
 trade date ──► settlement (T+n business days) ──────┤
                                                     ▼
                                    compile_for_settlement ──► CompiledBond (exact)
                                    accrued (or negative ex-coupon accrued), entitled flows,
                                    discount exponents t (periods) and tau (ACT/365F years)
                                                     │  pack once
                                                     ▼
 quotes.csv ──► build_snapshot ──► consolidated mids        Packed CSR float64 arrays  (amt, t, tau, row, offsets)
   NaN/bounds/crossed/stale/       (median of sources)               │
   future/superseded/outlier       + rejection log                   │  per market tick: vectorised kernels only
   + content hash                        │                           ▼
                                         ├──► yield quotes → price   price_from_yield  (P, dP/dy, d²P/dy²)
 curve.json (benchmarks) ──► bootstrap ──┘    (bond's own convention) yield_from_price  (safeguarded Newton, per lane)
   log-linear DF, exact reprice                                      zspread_from_price
                                                     │
 rfq.csv ──► demand.estimate (OLS + HC3, DerSimonian–Laird pooling) ──► elasticity, CI, Lerner offer, demand lost/bp
                                                     │
                                                     ▼
          out/run/{pricing.csv, demand.csv, curve.csv, rejections.csv, summary.json}
          summary.json: runtime invariant checks, stage timings, input-snapshot hash, output hashes
```

The key split is **slow and exact** versus **fast and float**. All convention logic (dates, day counts, stubs,
accrual, entitlement) runs once per bond in exact rational arithmetic (`fractions.Fraction`). Each market tick
then runs only numpy kernels over a flat array of pre-compiled cash flows.

### Module map (`src/bondengine/`)

| module | responsibility |
|---|---|
| `dates.py`, `calendar.py` | month rolling (EOM-aware, anchor-based), holiday calendars from data, FOLLOWING / MODIFIED_FOLLOWING / PRECEDING / MODIFIED_PRECEDING / UNADJUSTED |
| `daycount.py` | ACT/360, ACT/365F, ACT/364, ACT/ACT-ISDA, ACT/ACT-ICMA (with notional periods for stubs), ACT/365L, 30/360, 30E/360, 30U/360; exact `Fraction` output |
| `termsheet.py` | validated, immutable term sheet: fixed / zero / step-up coupons, amortisation, calls/puts, ex-coupon (record-date) days, settlement lag, yield convention |
| `schedule.py` | schedule generation and settlement-time compilation (accrued, ex-coupon, entitlement, exponents) |
| `kernels.py` | CSR float64 kernels: PV + analytic 1st/2nd derivatives, safeguarded per-lane Newton/bisection |
| `engine.py` | public API (`BondEngine`, `Batch`), thread-safe compile cache |
| `curve.py` | zero curve (log-linear DF), sequential bootstrap with exact reprice |
| `marketdata.py` | quote validation, robust consolidation, snapshot hashing |
| `demand.py` | price elasticity of demand: OLS + HC3, random-effects partial pooling, Lerner-optimal offer |
| `reference.py` | independent 50-digit `decimal` pricer and an **exact rational** pricer (for integer exponents) |
| `pipeline.py` | end-to-end run, runtime invariant checks, reports |
| `server.py`, `ui.html` | JSON API and calculator UI (stdlib HTTP server, no extra dependency) |
| `synth.py`, `bench.py` | seeded out-of-sample market generator, benchmark harness |

---

## 2. Commands

| command | what it does |
|---|---|
| `make run` | **one command**: docker build + tests + sample run + out-of-sample run + benchmark |
| `make run-local` | same routine in a local venv installed from the hash-locked `requirements.lock` |
| `make test` | 111 tests (unit, edge case, property-based invariants, integration, concurrency) |
| `make test-deep` | same suite with 2,000 random examples per property |
| `make bench` | 10k-bond latency/throughput benchmark |
| `make oos SEED=123` | generate and price a brand-new random market |
| `make serve` | calculator UI and JSON API on http://localhost:8080 |

Evaluate on **your own data** (same formats as `data/sample`):

```bash
docker run --rm -v /abs/path/to/data:/data -e INPUT=/data yubi-bond-engine
```

The run also accepts `-e OOS_SEED=<n>` (a different out-of-sample market) and `-e BENCH_BONDS=<n>` (benchmark size).

Price one bond from the CLI:

```bash
echo '{"term_sheet":{"bond_id":"X","issue_date":"2024-03-15","maturity_date":"2031-03-15","coupon_rate":"8.45","frequency":1,"day_count":"ACT/365L","ex_coupon_days":15},"settlement":"2026-12-07","yield":0.081}' | PYTHONPATH=src python -m bondengine price
```

JSON API: `POST /api/price` takes `{term_sheet, settlement | trade_date, yield | clean_price}` and returns price,
accrued, risk, schedule and cash flows. Errors return `400 {code, field, error}`.

---

## 3. Input formats (`--input DIR`)

| file | content |
|---|---|
| `run.json` | `{"as_of": "2026-12-04T17:00:00", "trade_date": "2026-12-04", "max_quote_age_hours": 24}` |
| `bonds.json` | list of term sheets (fields below) |
| `calendars.json` | `[{"name": "IN", "weekend": [5,6], "holidays": ["2026-11-09", ...], "fixed_date_rules": [{"month":1,"day":26}], "rule_years": [2000,2080]}]` |
| `quotes.csv` | `bond_id,source,timestamp,bid,ask,quote_type` (`PRICE` = clean per 100, `YIELD` = decimal) |
| `curve.json` | `{"method":"bootstrap","instruments":[bond_ids]}` or `{"method":"zero_rates","pillars":[[t_years, cc_rate],...]}` |
| `rfq.csv` | `bond_id,timestamp,price,quantity` (optional; drives demand elasticity) |

Term-sheet fields: `bond_id, issue_date, maturity_date, coupon_rate` (percent, parsed exactly from the decimal
string), `frequency` (0/1/2/4/12), `day_count`, `face_value`, `redemption`, `business_day_convention`,
`maturity_convention`, `calendar`, `eom`, `first_coupon_date`, `stub` (SHORT/LONG),
`settlement_days`, `ex_coupon_days`, `yield_convention` (`STREET` | `ANNUAL_ACT365`), `compounding_frequency`,
`coupon_steps[{effective, rate}]`, `amortization[{date, amount}]`, `calls[{date, price, kind}]`.

## 4. Outputs (`--out DIR`)

* `pricing.csv`: per bond: price source (QUOTE or MODEL_PEER_SPREAD), clean, accrued, dirty, YTM, YTW,
  modified and Macaulay duration, convexity, DV01, price–yield elasticity, z-spread, peer spread, rich/cheap.
* `demand.csv`: elasticity (pooled and raw OLS), robust SE, 95% CI, status, Lerner-optimal offer and markup,
  percentage of demand lost per 1 bp richer quote.
* `curve.csv`, `rejections.csv` (every rejected quote with a reason code).
* `summary.json`: runtime invariant checks (`all_pass`), stage timings, input-snapshot hash, output file hashes.
  When the input directory contains the generator's `_truth.json`, the summary also scores the run against the
  ground truth. That file is never used to price.

The design rationale, formulas, limitations and defense notes are in [`docs/DESIGN.md`](docs/DESIGN.md).
