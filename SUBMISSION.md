**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Ramya Nakshathra  
**Institution & Roll Identifier:** Vellore Institute of Technology, Chennai | 23BCE1611  
**GitHub Repository Link:** https://github.com/Ramya1446/yubi-assignment  
**Target Commit Hash:** see submission form (code commit `33ff7a2`)

## 1. Problem Definition
Turn term sheets (day counts, stubs, EOM, holidays, ex-coupon, amortisation, step-ups, calls) into exact cash flows, and untrusted multi-source quotes into a clean snapshot. Report price, accrued, yield, risk, spread and how demand responds to price, reproducibly and fast.

## 2. Solution Approach with use case
A desk analyst at 17:00:
1. Puts term sheets, quotes, benchmarks and RFQs in a folder; runs `make run`.
2. Bad quotes (stale, crossed, NaN, future, malformed, outliers) are rejected with reason codes; survivors become a median mid.
3. Benchmarks bootstrap a zero curve. Every bond gets clean/dirty/accrued, YTM/YTW, duration, convexity, DV01, z-spread, rich/cheap; unquoted bonds are flagged `MODEL`.
4. RFQs give each bond's demand elasticity, a Lerner-optimal offer, and demand lost per 1 bp.
5. `summary.json` records invariant checks and input/output hashes.

**Trade-offs:** exact rationals for conventions, float64 for discounting (slower cold path, fast ticks); per-bond reductions (reproducible bits over peak SIMD); safeguarded Newton (guaranteed convergence; NaN, never a wrong answer).

## 3. User Interface
CLI (`run`, `price`, `generate`, `bench`, `serve`), JSON API (`POST /api/price`) and a calculator page showing KPIs and cash flows.

## 4. System Architecture & Technical Approach
**Formulation:** `Dirty(y) = Σ CF_j(1+y/k)^(−t_j)`. Here `t_j` counts coupon periods: regular = 1 exactly, stubs via ACT/ACT-ICMA notional periods. Indian corporate bonds use an XIRR form, `(1+y)^(−days/365)`. Duration and convexity come from analytic derivatives. The curve interpolates log-DF linearly (positive, local forwards). Demand is `ln Q = a + ε ln P` with HC3 errors and DerSimonian–Laird pooling.

**Structures:** schedules are immutable `Fraction` objects, compiled per settlement into a flat CSR float64 layout. That layout replaced my padded matrix, which wasted ~6× of its work on zero padding. Per-bond `reduceat` keeps results bit-identical regardless of batch composition. The root-finder is vectorised safeguarded Newton with per-lane freezing.

## 5. Invariants, Concurrency & Edge Conditions
Tested (111 tests; property tests use 120 examples in CI, 2,000 in `make test-deep`):
- exact equality with ISDA/ICMA day-count values; Excel `PRICE`/`YIELD` examples to 8 dp
- par bond = exactly 100 (rational arithmetic); float within 1e-10 of a 50-digit reference
- principal conservation; schedule contiguity; `dirty − accrued == clean` bit-exact
- monotone convex price; analytic = numerical duration; yield round-trip
- ex-coupon: cum − ex dirty = PV(coupon) exactly; YTW ≤ YTM
- bitwise determinism across runs and batch compositions; quote-order-invariant snapshot hash
- 256 concurrent API requests give identical results (stateless handlers)

Edge cases: one-day and 30/360 zero-day stubs, long/short stubs, Feb/EOM rolls, 100-year monthly bonds, negative yields, unbracketable prices, holiday maturity, missing benchmarks, malformed rows.

## 6. Empirical Benchmarks
Environment: 4-vCPU Xeon @ 2.3 GHz, Python 3.12.3, numpy 2.2.6, single thread.

| metric | 10k bonds (0.62M flows) | 100k bonds |
|---|---|---|
| full-book reprice p50 / p99 | 14.4 / 21.2 ms | 243 ms |
| full-book YTM solve p50 | 57 ms | 1.09 s |
| speed-up vs scalar Python | 12.8× | 10.8× |
| float vs scalar max diff | 2.8e-13 | – |

On five fresh synthetic markets (seeds 11–55, never tuned on):
- Price MAE is 0.034 per 100, which equals the quote noise level.
- Curve reprices to ≤ 6.5e-12.
- Elasticity 95% CI coverage is 94.6% over 4,658 Monte-Carlo estimates.
- All injected corruptions were caught.

Data: synthetic Nelson–Siegel curve, rating spreads, known elasticities.

## 7. Trade-Off Analysis & Scalability Limits
At 10× the bottleneck is the **cold path** (Python-rational schedule build, 94 s for 100k bonds), not pricing. Remediation:
1. Persist schedules as CSR arrays at onboarding.
2. Shard compilation across processes.
3. Reprice only changed bonds incrementally.
4. Use a numba or Rust fused kernel for multicore ticks.

Limitations: no OAS/option model, no FRNs, approximate SEBI holiday-maturity accrual.

## 8. AI Assistance Audit Log
Tool: Claude Code (Anthropic) for code, tests and docs. Flaws caught by my tests/benchmarks:
1. **ICMA period distortion:** notional periods were rolled from clamped month-ends (31-Mar → 30-Sep → 30-Mar), so a regular period paid 183/368 instead of ½. Fixed with an explicit reference period plus maturity-anchored rolling; now a property test.
2. **Wrong financial assumption:** the AI-written test assumed the clean price is continuous across the record date. It actually jumps by `c(1−v^w)`. Replaced with an exact same-date identity.
3. **Mis-recalled reference value:** the AI's ISDA long-stub expectation was wrong; hand derivation confirmed the code (153/368).
4. **Under-covering CIs:** HC1 errors gave 93.3% coverage. Switched to HC3 (94.6%).
5. **Performance:** the padded layout gave only 1.7×; CSR gives 12.8×.
6. **Server:** the default listen backlog of 5 dropped burst connections. Raised to 256.
