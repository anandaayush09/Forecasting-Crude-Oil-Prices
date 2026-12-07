# 0014. Protocol v3: a price study, volatility sensitivity re-runs and a live price track

- Status: **accepted by Aayush on 2026-12-07.** The `protocol-v3-frozen` tag marks the commit that carries this status. Nothing described here had been run at acceptance.
- Date: 2026-12-07

## Context

Protocols v1 and v2 cover volatility and tail risk. Price forecasting is declared in v1 (daily and monthly horizons) and was never evaluated. A literature survey was then done to settle how a price study should be designed. Separately, an audit found three defects that affect some volatility robustness and deep learning tables: degenerate rolling GARCH fits, no floor on short-window forecasts, and a variance correction counted inconsistently in the deep residual composition.

## Decision

`configs/protocol_v3.yaml` fixes, before any run:

1. **A price study** on Brent (primary) and WTI at 1, 5, 22, 66 and 130 trading days. The benchmark to beat is the last observed close. One primary system (mean of ridge and LightGBM corrections), 10 tests, Holm.
2. **Sensitivity re-runs** of the volatility tables with the three fixes, written to new files.
3. **A secondary live price track**, because it is the only clean confirmation available for price.

v1 and v2 are unchanged and identified by SHA-256.

## Why these choices

- **No-change on point-sampled prices.** Against a monthly-average no-change forecast, a random walk looks beatable; against the end-of-period price, published one-month models do not beat it (Ellwanger and Snudden 2023).
- **Fixed-smoothing DM test.** With overlapping targets the usual rectangular variance can be negative and the test is oversized. Harvey, Leybourne and Whitehouse (2017) recommend the Coroneo and Iacone version. Their simulations use small samples, so a size check on our own sample sizes comes first.
- **No decomposition in the primary study.** Decomposing the whole series before splitting manufactures skill. On weekly oil futures, one step ahead, the error ratio to the random walk went from about 0.3 (whole series) to about 1.7 (past data only) (Xu and Niu 2022). Jeon et al. (2026) find the same on energy load.
- **No text, search-trend or LLM features.** No documented gain over the random walk, and their timing cannot be reconstructed from free sources. They may enter the live track later under a new version.
- **No revised macro series.** Without real-time vintages they would leak revisions. Stock, geopolitical risk and policy uncertainty series are used with release lags and labelled latest vintage.
- **No holdout claim for price.** The period from 2025-07-01 is not clean for price: it has been seen in aggregate for these series (ADR 0003) and used by earlier work outside this repository.
- **A null is a valid result.** No study read in the survey beats the last close at 1 to 5 days.

## What is not built yet

The fixed-smoothing test and its size check, the price pipeline and its leakage tests, the trial ledger and the live price runner. The three volatility fixes exist as opt-in options with unchanged defaults.

## Consequences

- A later change to a rule in `configs/protocol_v3.yaml` needs protocol v4 and a dated note in ADR 0003.
- The price study is a development study. Its results are evidence about design choices, not a pre-registered confirmation. Only the live track is.
