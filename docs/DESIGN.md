# Design notes and defense prep

## 1. Mathematical formulation

**Cash flows.** For period *i* with accrual dates `[s_i, e_i]`, outstanding notional `N_i`, coupon rate `c_i`
(percent) and day-count year fraction `α_i = DC(s_i, e_i)`:

`coupon_i = N_i · c_i/100 · α_i`

Principal is paid on amortisation dates. At maturity the payment is `N_last · R/100`, where R is the redemption
percentage. Accrual dates are **unadjusted** and rolled back from maturity off a fixed anchor. Payment dates are
business-day adjusted (maturity can use its own convention, for example PRECEDING).

**Accrued interest at settlement S** inside period `[s, e]`: `AI = N·c/100·DC(s, S)`. In the ex-coupon window
(`S ≥ e − ex_days`) the buyer does not receive the next coupon, so `AI = −N·c/100·DC(S, e)` and that coupon is
removed from the entitled flows.

**Street-convention yield (`STREET`).** `Dirty(y) = Σ_j CF_j · (1 + y/k)^(−t_j)`, where k is the coupon frequency
and `t_j` is measured in coupon periods: `t_1 = u_cur · DCdays(S, e)/DCdays(s, e)`, then
`t_{j+1} = t_j + u_{j+1}`. A regular period has `u = 1` exactly. A stub has `u` equal to its ACT/ACT-ICMA
fraction × k, summed over notional periods. This reproduces the ICMA/street price (checked against Excel's
documented `PRICE` and `YIELD` examples to 8 decimal places).

**XIRR-style yield (`ANNUAL_ACT365`).** `Dirty(y) = Σ CF_j · (1 + y)^(−days(S, pay_j)/365)` on actual payment dates.
Indian corporate bond YTMs are quoted this way.

**Risk.** Analytic derivatives of the same sum:
`dP/dy = Σ CF·(−t/k)(1+y/k)^(−t−1)` and `d²P/dy² = Σ CF·t(t+1)/k²·(1+y/k)^(−t−2)`. Modified duration is `−P'/P`,
Macaulay is `ModD·(1+y/k)`, convexity is `P''/P`, DV01 is `−P'·1bp`, and the price–yield elasticity is
`(dP/P)/(dy/y) = −ModD·y`.

**Curve.** The zero curve is interpolated linearly in `−ln DF(t)`, which gives piecewise-flat forwards. DFs are
positive and monotone whenever forwards are positive, and bumping one pillar only moves its two adjacent
segments. The bootstrap adds one pillar per benchmark and solves a 1-D monotone root for it, so every benchmark
reprices to about 1e-12. The z-spread is the constant continuously-compounded `s` with
`Σ CF·DF(τ)·e^(−sτ) = Dirty`.

**Price elasticity of demand.** The model is `ln Q = a_i + ε_i ln P + u`, fitted per bond by OLS with HC3
standard errors. Estimates are then partially pooled across bonds with DerSimonian–Laird random effects:
`ε̂_i ← (ε_i/se_i² + μ/τ²)/(1/se_i² + 1/τ²)`. Thin bonds (fewer than 12 RFQs) receive the predictive
distribution `N(μ, se_μ² + τ²)` rather than a noisy point estimate. Downstream:

* The Lerner-optimal offer is `P* = mid · ε/(1+ε)`, valid only for ε < −1. It is capped at 50 bp and refused when
  demand is inelastic.
* Demand lost per 1 bp richer quote is `−ε·ModD·1bp`. This chains demand elasticity to duration: a
  long-duration bond loses more size for the same yield concession.

## 2. Invariants and how each is proven

| invariant | where enforced | evidence |
|---|---|---|
| day-count parity with ISDA/ICMA published values | `daycount.py` | exact `Fraction` equality, `test_daycount.py` |
| regular ICMA period = exactly 1/f, including month-end clamping | anchor-based rolling | property test over 1950–2090 |
| ACT-family additivity, antisymmetry, ISDA full year = 1 | `daycount.py` | property tests |
| schedule contiguity, first start = issue, last end = maturity, payment on business day | `build_schedule` | property test |
| principal conservation: Σ principal = face × R/100 | `build_schedule` | property test (exact) |
| par bond on a coupon date = **exactly 100** | kernels + `reference.exact_clean_price` | rational arithmetic; float error < 1e-12 |
| `dirty − accrued == clean` bit-exact | kernel | property test |
| price ↔ yield round trip | `solve_decreasing` | property test; runtime check per run |
| float64 engine within 1e-10 of a 50-digit reference | `reference.py` | property test |
| price strictly decreasing and convex in yield; analytic duration = finite difference | kernels | property test |
| ex-coupon: cum − ex dirty = PV(coupon) exactly | `compile_for_settlement` | `test_ex_coupon_detaches_exactly_the_coupon_pv` |
| YTW ≤ YTM | pipeline | runtime check |
| determinism: same inputs → same output bytes | sequential per-bond reductions, per-lane solver | output SHA-256 equality, bitwise batch-composition test |
| curve reprices its instruments | bootstrap | runtime check (< 1e-8) and property test |
| snapshot hash is independent of quote arrival order | `build_snapshot` | permutation test |
| corrupt quotes never reach pricing | `build_snapshot` | each reason code tested; 6 corruptions injected in every synthetic market |
| API is consistent under concurrent load | stateless handlers, backlog 256 | 256 requests over 32 threads, identical results |

## 3. Key trade-offs

1. **Exact `Fraction` for conventions, `float64` for discounting.** Convention bugs are discrete: a wrong day
   count is wrong by a whole day, so exactness makes them testable as equalities. Discounting needs
   transcendental powers, where float64 has about 1e-13 relative error on a price of 100 (verified against a
   50-digit reference). The cost is a slower cold path (about 0.9 ms per bond to build a schedule), paid once
   per bond per day.
2. **CSR layout instead of a padded matrix.** One 30-year monthly bond would set the matrix width to 360 while
   the median bond has about 20 flows. The first padded version spent most of its work on zeros (3.6M cells for
   0.62M flows) and was only 1.7× faster than scalar code. CSR made it 12.7×.
3. **Sequential per-bond reductions (`reduceat`) instead of a global `np.sum`.** Each bond's sum runs over
   exactly its own flows, so a bond prices to identical bits alone or inside a 100k-bond book. This gives up a
   little SIMD reduction speed for reproducibility, which matters for audits and P&L explain.
4. **Safeguarded Newton instead of plain Newton or Brent.** Newton converges quadratically (about 5
   iterations). The bracket and bisection fallback guarantees convergence for any bracketable price, and
   un-bracketable inputs return NaN with `converged=False`, never an exception or a wrong number.
5. **Stdlib HTTP server instead of FastAPI.** There is one less dependency tree to pin. It is fine for the API;
   behind a real gateway it would be swapped for an ASGI server.
6. **Log-linear DF interpolation instead of monotone-convex.** It is local, arbitrage-free for positive forwards
   and easy to explain. The cost is step-shaped forwards. A smooth forward curve (Hagan–West) is a pluggable
   upgrade.

## 4. Scalability: what breaks at 10×

Measured on a 4-vCPU Xeon @ 2.3 GHz with Python 3.12.3 and numpy 2.2.6, single-threaded:

| book | flows | schedule build | compile | full reprice p50 | full YTM solve p50 |
|---|---|---|---|---|---|
| 10k bonds | 0.62M | 9.0 s | 4.1 s | 14.4 ms | 57 ms |
| 100k bonds | 6.4M | 94 s | 38 s | 243 ms | 1.09 s |

The tick path scales linearly. The bottleneck at 10× is the **cold path** (schedule build and compile in pure
Python rationals), not the pricing kernel. Remediation, in order:

1. **Persist schedules.** They depend only on the term sheet. Build them once at instrument onboarding, store
   the CSR arrays (Arrow/Parquet), and memory-map them at start-up. Daily cost then becomes O(new bonds).
2. **Shard the compile** across a process pool, which is embarrassingly parallel, then concatenate the CSR
   arrays.
3. **Incremental ticks.** Only bonds whose quote or curve changed need repricing; keep a dirty set.
4. **Kernel.** Move `price_from_yield` and `yield_from_price` to numba or Rust (PyO3) with fused PV and
   derivative loops. That removes about 4 temporaries per flow and enables multicore over lanes, with an
   expected 5–10× gain on the tick path.
5. **Serving.** Run stateless API workers behind a load balancer that share the read-only CSR snapshot.

## 5. Known limitations (stated, not hidden)

* There is no option model. Calls are handled as deterministic yield-to-call / yield-to-worst scenarios. An OAS
  model needs a rate-tree or LMM and is out of scope.
* Floating-rate notes, inflation-linked bonds and back (final) stubs are not supported. Calls and amortisation
  must fall on coupon dates; this is validated, not silently assumed.
* SEBI's rule that interest on a holiday maturity accrues only to the previous business day is approximated:
  the payment date moves, but accrual runs to the unadjusted maturity.
* The `IN` calendar ships only fixed-date national holidays. Floating festival holidays must be loaded as
  explicit dates from the official list.
* Quotes with yield and price mixed for the same bond are rejected, not reconciled.

## 6. Likely defense questions

* *Why is clean not continuous across the record date?* The buyer gives up the full coupon, but accrued is
  quoted undiscounted. Clean therefore jumps by `c·(1 − v^w)`, the coupon's time value over the ex window.
  The test proves the exact identity on the same settlement date.
* *Why can a 30/360 stub accrue zero?* 30-Jul to 31-Jul is 0 days under 30/360 because the 31st counts as the
  30th. Discounting still uses real elapsed time; Hypothesis found this case.
* *Why does pooling barely help in some runs?* When per-bond data is strong (se ≪ τ), the shrinkage weight
  goes to zero and pooling reduces to OLS. It earns its keep on thin bonds.
* *What if the root is not bracketed?* The lane returns `NaN` and `converged=False`, the run's
  `unconverged_yields` invariant fails loudly, and nothing is silently clamped.
