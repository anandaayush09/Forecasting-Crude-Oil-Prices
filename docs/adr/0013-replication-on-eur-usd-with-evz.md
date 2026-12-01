# 0013. Out-of-domain replication of the headline on EUR per USD with the EVZ index, fixed before the run

- Status: accepted (Aayush, 2026-12-01: "do everything", including the replication proposed in the status plan)
- Date: 2026-12-01

## Context

The headline (`lhar_ovx_bc_lag1`) was refined after the development results for Brent and WTI were seen, so its development result is not a pre-registered test. A replication on a different series, with nothing re-tuned, answers part of that objection now instead of waiting for the live test. The only other series in the repository with a free spot price and a free implied-volatility index is EUR per USD (FRED `DEXUSEU`, Fed H.10) with the euro currency volatility index EVZ (FRED `EVZCLS`), both already downloaded for Stage B of ADR 0004. EVZ runs from 2007-11-01 to 2025-03-11. Gold (GVZ) and equities (VIX) also have free indices but need a new price series, so they are left for a later note.

## Design (nothing is tuned)

- **Model and benchmarks:** exactly the headline and the five comparators of the volatility protocol (naive, HAR, leverage HAR, GARCH-t, GJR-t), computed by the same code as for Brent and WTI (`experiments/vol_ovx_timing.forecasts`), with EVZ in the place of OVX and the EUR per USD rate in the place of the spot price.
- **Timing:** EVZ of the previous trading day at origin t, as for OVX, because the index is computed at the New York close and the H.10 rate is a noon rate. The development data end at 2025-06-30 as everywhere, so the test origins end when EVZ ends (2025-03-11 plus the horizon).
- **Sample:** test origins from 2012-01-01, expanding window, monthly refits, a gap of h plus 1 rows, horizons 5, 22 and 66 trading days, QLIKE loss. About 4.2 years of EVZ history precede the first test origin.
- **Tests:** one-sided gains are reported, and the Diebold-Mariano test (Harvey correction, rectangular kernel, two-sided, as in protocol v1) is applied to each of the 15 comparisons (5 comparators, 3 horizons), Holm-adjusted together.
- **What counts as a replication of the 5-day result (stated now):** the headline has a lower mean QLIKE than all five comparators at 5 days and a Holm-adjusted p below 0.05 against all five. The 22 and 66-day cells are reported and carry no claim, because the Brent and WTI results there are partial.
- **Outputs:** `results/tables/replication_eur.csv`, a section in `SUMMARY.md`. The run is made once.

## Stated limits

- The series was chosen after the oil results were seen, as the only free second series, so this replicates the design out of domain, not the oil result.
- EVZ is much lower and smoother than OVX, so a failure may reflect that the index adds little for currencies and not a flaw in the design.
- The sample ends in March 2025 and does not include the clean holdout.
- A pass supports the design as a method. It says nothing about oil.

## Consequences

- Every cell is reported, including failures.
- Departures from this note are recorded as dated amendments here.

## Outcome (2026-12-01)

The run was made once (`results/tables/replication_eur.csv`). Each cell has 3,268 origins, because the end of the EVZ series (2025-03-11) limits the test origins at every horizon.

| horizon | naive | HAR | leverage HAR | GARCH-t | GJR-t |
|---|---|---|---|---|---|
| 5 days | +16.3% (Holm p 0.005) | +8.6% (0.034) | +8.1% (0.037) | +8.0% (0.045) | +7.9% (0.046) |
| 22 days | +33.2% (0.008) | +11.5% (0.34) | +9.3% (0.54) | +11.8% (0.34) | +11.0% (0.36) |
| 66 days | +40.7% (0.11) | +1.7% (1.0) | -1.8% (1.0) | -0.1% (1.0) | -1.8% (1.0) |

The 5-day rule is met: the headline has a lower QLIKE than all five comparators and every Holm-adjusted p-value is below 0.05. The margins are thin, with four of the five Holm p-values between 0.034 and 0.046 after correcting over 15 tests. The pattern matches Brent and WTI: a clear gain over naive at every horizon up to 22 days, gains over the other four benchmarks at 5 days only, nothing beyond naive at 66 days (and there not significant after Holm). The 22 and 66-day cells carried no claim.

Reading: the design, an OLS regression of log volatility on HAR terms, leverage terms and the previous day's implied-volatility index, with the variance correction and strict timing, transfers to a currency series with a different implied-volatility index and nothing re-tuned. This supports the design as a method. It does not add evidence about oil, because the series was chosen after the oil results were seen and EVZ behaves differently from OVX.
