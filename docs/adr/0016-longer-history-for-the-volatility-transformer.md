# 0016. Does a longer training history help the volatility transformer? Design and success rule, fixed before any fit

- Status: accepted (Aayush, 2026-12-27)
- Date: 2026-12-27

## Context

No deep-learning correction has improved on the headline volatility model, `lhar_ovx_bc_lag1` (ADR 0004, ADR 0007). One explanation not yet tested is too little data: OVX starts in May 2007, so those nets saw about 1,150 training days at the first test origin. Brent and WTI spot prices start in May 1987, which adds about 4,100 days for Brent and 3,500 for WTI. Stage B of ADR 0004 added years before 2007 from other series, not from crude oil itself, and no net has been run as a volatility forecaster of its own.

This note fixes the design before any fit. It concerns development data only (test origins 2012-01 to 2025-06). The holdout is not evaluated.

## Design

**Model.** The patch transformer of ADR 0004 with the same settings: a 22-day window, patches of 2 days, width 32, 4 heads, 2 layers, AdamW (learning rate 3e-3, weight decay 1e-2), batches of 256, at most 80 epochs with patience 15, 5 seeds averaged, net refit every 12th monthly split. Nothing is tuned.

**Arms.** Brent and WTI, each on its own history, at 5, 22 and 66 trading days.

| arm | what it forecasts | trains from |
|---|---|---|
| `corr_short` | a correction to the headline | 2007 |
| `corr_long` | a correction to the headline | 1987 |
| `own_short` | volatility by itself | 2007 |
| `own_long` | volatility by itself | 1987 |

**Inputs**, nine per day: return, absolute return, log realised volatility over 5, 22 and 63 days, log(OVX/100) minus the 22-day log volatility, log(VIX/20), a flag for "no OVX" and a flag for "no VIX" (VIX starts in 1990). OVX and VIX are lagged one trading day, as in the headline. A missing value is 0 with its flag set; dividing VIX by 20 puts that 0 near its usual level.

**Earlier rows.** Days before the first origin with OVX (2007-05-11) form a second training series. Alpha is always chosen, and forecasts are always scored, on the days that have OVX.

**Correction arms.** Forecast = headline × exp(alpha × correction), correction bounded to ±0.5. The earlier days use leverage HAR without OVX, fitted on themselves, as their base.

**Own arms.** No regression base: forecast = training mean of log volatility (per series, refit monthly) + alpha × net output, output bounded to ±3.0.

**Alpha and stopping.** Alpha is chosen on the last 20% of the days with OVX by QLIKE of the composed forecast, with the fit rows purged by the horizon (the clean composition). Early stopping holds out the latest 15% of the days with OVX. The short and the long twin therefore use the same validation and stopping days, and differ only by the added earlier rows.

**One change to the earlier composition.** In the correction arms the net is trained on the residual of the base minus that residual's variance, that is, on what the variance-corrected base misses. In earlier runs the net was trained on the residual of the uncorrected regression. Under QLIKE the best constant correction to that residual is about its variance, so the net learned the headline's variance correction and it was added a second time. The own arms are not adjusted: there the net has to supply that correction itself.

**Linear control.** The headline regression fitted on all days from 1987, with OVX set to 0 and the flag set where there is none, refit monthly, its variance correction taken from the errors of the days with OVX. It shows whether a gain comes from the data alone.

## Tests

All are one-sided Diebold-Mariano tests with the Harvey correction on QLIKE.

1. **Main family (12 tests).** `corr_long` and `own_long` against the headline in 6 cells, Holm-adjusted together, with Hansen's SPA per cell over the two arms (block length h, 1,000 repetitions, seed 0). An arm helps in a cell only if its Holm p and the cell's SPA p are both below 0.05.
2. **Longer history (12 tests).** `corr_long` against `corr_short` and `own_long` against `own_short`, Holm-adjusted together.
3. Reported outside both families: the short arms and the linear control against the headline.

Scoring happens once, when all 24 prediction files (4 arms × 6 cells) exist, and only if the headline forecasts equal those in the clean re-run of ADR 0004.

## Reading the result

| outcome | conclusion |
|---|---|
| a long arm helps against the headline | an exploratory lead for the live track; the headline does not change |
| long beats short, but not the headline | too little data was part of the reason, not all of it |
| neither | 20 more years of crude prices do not rescue this transformer |

It cannot show what a model trained on thousands of series would do.

## Consequences

- No setting changes after the first main run. Departures are recorded as dated amendments here.
- This is the last deep-learning experiment on these development years.
- Results from earlier runs are not like for like with these arms, because of the change to the composition.
