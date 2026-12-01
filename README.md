# Crude Oil Volatility and Risk Forecasting

This project asks which forecasts of **crude oil volatility** and **tail risk** beat the standard benchmarks, tested out of sample and without look-ahead. It covers Brent and WTI at **5, 22 and 66 trading days**, scores forecasts with **QLIKE** and formal tests, and reports negative results as plainly as positive ones.

Status: research in progress (release `v0.2.0`). The headline result so far is that a **leverage HAR regression with the OVX implied-volatility index** (OVX lagged one day) beats naive, HAR and GARCH forecasts for Brent at 5 days and for most benchmarks at 22 days. No learned model (ridge, LightGBM, neural network, transformer) beats a well-specified HAR + OVX regression yet. The research plan is in [ROADMAP.md](ROADMAP.md).

## Research problem

Price forecasts for oil are hard to improve on the no-change forecast, and a published gain is often a data leak. An earlier thesis in this archive (see Prior work) reported a 26% error reduction at 7 days that disappeared once three features computed from the whole series were removed. This project therefore moves to targets with more predictable structure:

- **Volatility:** the annualised realised volatility over the next 5, 22 and 66 trading days.
- **Risk:** 1-day and 10-day Value at Risk (VaR) and Expected Shortfall (ES) at 1% and 5%.
- **Price:** reported as a secondary result, with a null result allowed.

## Data and provenance

Every series is free and needs no key. Each is aligned to its **release date** so that a value is used only once it was public (`src/oilfc/data/align.py`, lags in `configs/data.yaml`).

| Series | Source | Release lag used |
|---|---|---|
| Brent, WTI spot | EIA (daily, from 1987 and 1986) | 0 days |
| OVX, VIX, 10Y-2Y spread | FRED | 0 days |
| Broad dollar index | FRED | 5 business days |
| NYMEX futures, contracts 1 and 4 | EIA | 0 days, **ends 2024-04-05** |
| US crude stocks | EIA weekly | 6 days |
| Geopolitical risk (GPR), policy uncertainty (EPU) | authors' sites, newspaper-based | 7 and 2 days |

The panel also holds the S&P 500 (FRED keeps about ten years) and CPI (45-day lag). They are not used in the experiments. The built panel has 9,102 rows from 1987-05-20 to 2026-10-06. OVX starts in 2007-05, so every OVX-based test starts in 2012-01.

Data quality handling covered by code and tests: release-date alignment (`tests/test_alignment.py`), the WTI price below zero on 2020-04-20 (removed before taking returns), futures values older than 10 days masked and non-positive futures prices set to missing (`src/oilfc/features/exog.py`), and parsers tested on small fixtures (`tests/test_parsers.py`). There is no exploratory notebook yet. GPR and EPU are the current published files, not real-time vintages, and the downloads are not versioned, so a rebuild can pick up revisions.

**A timing caveat that matters.** OVX for day t is computed at the New York close of t, after the Brent assessment (London) and after the WTI settlement. Using OVX(t) at origin t is therefore slightly more favourable than a forecaster could have had. The headline results use **OVX(t-1)**, and the same-day numbers are kept as the optimistic alignment.

## Method

- **Target:** forward realised volatility, `sqrt(252 * mean(r^2))` over the next `h` returns (`src/oilfc/eval/targets.py`).
- **Evaluation:** expanding window with monthly refits. Training origins stop `h + 1` trading days before the first test origin, so every training target (which looks `h` days ahead) is fully realised before the first test origin and no training target overlaps the test block. There is no further embargo beyond that (`src/oilfc/eval/rolling.py`). Test period 2012-01 to 2025-06 for volatility, 2010-01 to 2025-06 for the price-only risk backtests.
- **Clean holdout:** data from 2025-07-01 are not used in development. Helper functions (`src/oilfc/eval/holdout.py`, unit-tested) trim and check the data, and each experiment script calls them. Nothing forces a new script to do so, and the date comes from `configs/protocol.yaml`, which is still a draft.
- **Loss:** **QLIKE** is primary, because it ranks volatility forecasts correctly even when the realised-volatility proxy is noisy (Patton 2011). MSE of log volatility is reported next to it.
- **Tests:** Diebold-Mariano (p-values in the tables and findings are two-sided, so they are conservative for the claim that one forecast is better, and a gain with two-sided p = 0.066 has a one-sided p of 0.033; only the pre-registered deep-learning addendum uses one-sided tests) with the Harvey-Leybourne-Newbold correction (a rectangular window of `h` autocovariances, standard for h-step forecasts), and the 90% Model Confidence Set.
- **Risk backtests:** Kupiec coverage, Christoffersen independence and conditional coverage, an Expected Shortfall exceedance test, and the FZ0 joint loss.

## Models compared

| Family | Models |
|---|---|
| Naive and smoothing | last-window volatility, EWMA |
| HAR family | HAR on log volatility (5, 22, 63 days), leverage HAR |
| Implied volatility | raw OVX, OVX regression, HAR + OVX, leverage HAR + OVX |
| GARCH family | GARCH(1,1)-t, GJR-GARCH(1,1)-t |
| Learned residuals | ridge, LightGBM, a small MLP and a patch transformer, each predicting a shrunk correction on top of HAR + OVX |
| Risk | GARCH and GJR with t errors and with filtered historical simulation, EWMA-normal, plain historical simulation |

Log-linear forecasts use a variance correction (training residual variance only) so they are consistent with QLIKE. It was added after the uncorrected forecasts looked worse on QLIKE than on MSE, so both versions are reported in the tables.

## Findings (development data)

**Brent, leverage HAR + OVX(t-1), QLIKE:**

| | 5 days | 22 days | 66 days |
|---|---|---|---|
| Gain over naive | 16.1% (p < 0.001) | 32.4% (p < 0.001) | 26.3% (p = 0.001) |
| Better than HAR (corrected) | p = 0.002 | p = 0.066 | tied |
| Better than leverage HAR | p < 0.001 | p = 0.011 | tied |
| Better than GARCH-t / GJR-t | p < 0.001 / < 0.001 | p = 0.002 / 0.007 | tied |

- **WTI** shows the same direction at 5 days (22.8% over naive, p < 0.001, better than HAR, leverage HAR and GARCH with p <= 0.001) and a weaker 22-day result (42.3% over naive, p = 0.032, but HAR p = 0.073). At 66 days no model is separable. The Brent result does not replicate cleanly at longer horizons.
- **The OVX-only regression is weaker under strict timing:** 11.9% over naive at 5 days (p = 0.089) and 28.8% at 22 days (p = 0.002, not significantly better than GJR-t).
- **Robustness of the headline** (sub-periods, Holm correction, calibration; `results/tables/robustness_*.csv`). The 5-day result holds in 2012-2019, in 2020-2025 and without 2020 for both assets, and all 10 comparisons survive Holm correction across the 30 headline comparisons (5 benchmarks, 2 assets, 3 horizons). The 22-day Brent result is weaker after 2020: it still beats naive (p = 0.001) but not the other benchmarks (p = 0.065 to 0.19), while without 2020 every p is below 0.001. After Holm correction only the comparisons with naive (adjusted p = 0.0007) and GARCH-t (0.035) survive; WTI at 22 days survives none (smallest adjusted p = 0.26). At 66 days only the comparison with naive separates (Brent adjusted p = 0.02). The forecasts sit above realised volatility on average (the headline by 5% to 19%, as the QLIKE variance correction implies), calibration slopes are 0.67 to 0.90, and a joint test of slope 1 and intercept 0 rejects in every cell. They rank volatility well but are not calibrated in level. As a sensitivity analysis (added after seeing the results, so not the primary test) a Bartlett-weighted variance for the Diebold-Mariano test, which is less noisy at long horizons, gives smaller p-values at 22 days: for Brent, GJR-t now also survives Holm correction (adjusted p = 0.032) while HAR still does not (0.30), and at 66 days nothing changes except the comparison with naive (Brent adjusted p = 0.009).
- **Estimation window (`experiments/vol_window.py`).** Published work that finds no OVX gain (Haukvik et al. 2024) uses a 504-day rolling window, so the headline was refitted with rolling windows of 1,000, 504 and 252 days. At 5 days, HAR + OVX(t-1) still beats HAR on both assets with 1,000 and 504 days (p from 0.005 to 0.032 in all four cells), so the window does not explain a null at short horizons. At 22 and 66 days no rolling window gives a significant gain over HAR and the 90% confidence set keeps HAR in 11 of 12 cells, which is the pattern of a low-power test, not evidence of no gain. The wider claim is weaker with rolling windows: 13 of the 30 headline comparisons survive Holm correction with the expanding window, against 2, 1 and 1 with 1,000, 504 and 252 days. With 252 days and 66-day targets a few origins with very low forecasts dominate the mean QLIKE (Brent, headline 49.2 against naive 0.84), so those cells say nothing about the model. Refitting the log-linear models weekly instead of monthly (`experiments/vol_refit.py`, following Audrino and Chassot 2024) changes no result: gains move by less than 0.5 points and 11 of 18 comparisons are significant at 5% in both settings (8 after Holm).
- **Economic value, exploratory (volatility targeting, `experiments/vol_targeting.py`).** Sizing a spot position to a 25% annual risk target (cap 2, fixed before running) with each model's forecast, the headline model delivers a volatility closest to the target in all four cells (24.5% to 25.0%, against 27% to 28% for the naive forecast, 23% to 25% for the others, and 44% to 49% unmanaged). How much the rolling volatility wanders around the target is lowest for the headline in three cells (2% to 9% below naive) and level with naive on Brent at 5 days. Sharpe ratios are negative for every variant, because spot returns were negative over the period, and carry no information here. This is a risk-management test with no return forecast and no significance test, so it is descriptive only.
- **The loss matters.** QLIKE favours upward-biased forecasts, and OVX typically sits above realised volatility. At 5 days GARCH has a positive QLIKE gain and a negative MSE(log volatility) gain, and the ranking of corrected and uncorrected HAR flips between the two. Both are reported in the tables.
- Unadjusted OVX already beats naive at 22 and 66 days. The edge is the information in OVX, which earlier literature points to, so the contribution is not "OVX helps". See [the literature note](literature/notes/ovx_volatility_check_2026-11-23.md).
- **Risk (Brent):** at 1 day, GARCH and GJR with filtered simulation pass Kupiec and Christoffersen at 1% and 5%. The t versions also pass at 1% and miss the 5% coverage (hit rates about 6.0%). On the joint FZ0 loss, GJR with simulation is not significantly different from GJR with t errors (p = 0.69 at 1%, 0.64 at 5%). At 10 days GJR with simulation passes at 5% and fails at 1%, while plain historical simulation passes 10-day 1% coverage but has by far the worst FZ0. **WTI (`risk_backtests_wti.csv`):** the same backtests are cleaner than for Brent. At 1 day all four GARCH-type models (t errors and filtered simulation, GARCH and GJR) pass Kupiec and Christoffersen at 1% and 5% (all p above 0.10), including the t versions that miss the 5% coverage on Brent. The EWMA normal model and plain historical simulation fail at 1 day. At 10 days the filtered-simulation models pass at both levels, while the t versions pass Christoffersen but miss 5% coverage on Kupiec (p = 0.046). On FZ0, GJR with simulation is not significantly different from the t models (p from 0.11 to 0.83) and beats EWMA normal at all four horizon and level pairs (p from 0.001 to 0.035).
- **Deep-learning addendum (pre-registered in ADR 0004, run 2026-11-25):** with QLIKE-trained, bounded, zero-start corrections to the headline benchmark, ridge, an MLP, a GRU and a patch transformer, an equal-weight combination and an OVX-gated combination (6 variants, 6 cells, 5 seeds) give no gain: no variant helps in any cell (Holm over 36 tests, SPA p between 0.22 and 0.83 per cell). The best raw gain is a GRU at Brent 66 days (+6.5% QLIKE, one-sided p = 0.23), while the shuffled-OVX placebo reaches +3.1% in the same cell, which shows how large noise gains are here. A foundation-model live track is not run yet.
- **Pooled deep-learning panel, Stage B (pre-registered in ADR 0004, run 2026-11-27):** one MLP and one patch transformer trained on 8 free daily series (Brent, WTI, four NY Harbor and Gulf Coast products, Henry Hub gas and EUR per USD) and tested on Brent and WTI do not help: all 12 Holm-adjusted p-values against the per-asset nets are 0.44 or higher, and no cell has both a Holm p and an SPA p under 0.05. The largest gains are at Brent 22 days (+9.3% and +7.8% over the per-asset nets, raw p 0.046 and 0.044), but the per-asset nets were themselves worse than the headline, and against the headline the pooled models gain +0.8% to +9.9% at Brent (p 0.16 to 0.20) and nothing at WTI. Eight series is well below the roughly 40 where pooling has paid off in published work, so this is a null for a small panel.
- **Clean holdout (run once, 2026-11-27):** the headline has a lower QLIKE than all five comparators in all 30 comparisons on the 15 months from 2025-07-01 (gains 1.6% to 72%), but no test is significant: two-sided Diebold-Mariano p between 0.17 and 0.97, and Holm over 30 tests gives 1.0 everywhere. The point estimates favour the headline everywhere, but the data cannot confirm it: 276 to 347 origins per cell, overlapping targets, and the 66-day cells hold only about four independent blocks. The record is `results/holdout/holdout_v1.json` and it cannot be rerun.
- **Research assistant (ADR 0011 and 0012):** `python experiments/ask.py "question"` searches the project's public documents (ADRs, README, roadmaps, the live-test note, configs, the literature matrix) with TF-IDF combined with a small local embedding model, and prints the best passages with their file and heading. On new held-out questions the right file is in the top 3 for 11 of 12 and the mean reciprocal rank is 0.75 (TF-IDF alone 0.64), but it refuses only 7 of 10 off-topic questions, and the ones it answers are close to the subject, so a missing answer is not proof that the documents have none. The pure TF-IDF version needs no download.
- **Replication on EUR per USD with the EVZ index (pre-registered in ADR 0013):** the headline design, with nothing re-tuned, has a lower QLIKE than naive, HAR, leverage HAR, GARCH-t and GJR-t at 5 days (gains of 7.9% to 16.3%) and all five Holm-adjusted p-values are below 0.05 (0.005 to 0.046, thin margins over 15 tests). At 22 days only the gain over naive survives and at 66 days nothing does, the same pattern as for oil. It supports the design as a method and adds no evidence about oil.
- **Headline-improvement candidates (pre-registered in ADR 0005):** QLIKE estimation, weighted least squares, OVX-dynamics inputs, both together, and an equal-weight combination with GJR-t and the leverage HAR do not improve the headline in any of the six cells (Holm over 30 tests, SPA p between 0.25 and 0.94 per cell). Weighted least squares, the combination and the OVX-dynamics inputs are each significantly worse in at least one cell. The largest raw gains are at Brent 66 days (combination +5.2%, OVX dynamics +3.7%, one-sided p 0.26 and 0.18). The headline is therefore at the ceiling of the HAR family with these free inputs.
- **Range-based inputs (pre-registered in ADR 0006):** adding or substituting Parkinson or Garman-Klass past volatility from daily futures highs and lows (free Yahoo data, known through the previous day) does not improve the headline under the rule: every Holm p is 1.0 and the SPA p per cell is between 0.08 and 0.43. The point gains are mostly positive and largest at long horizons (Brent 22 days +4% to +9%, Brent 66 days +10% to +18%, smallest one-sided p about 0.10), which is suggestive of a noisy volatility measure holding the headline back, but the sample cannot confirm it.
- **Combining the headline with the range and OVX-dynamics models (pre-registered in ADR 0008):** the three equal-weight combinations do not improve the headline under the rule: every Holm p over 18 tests is at least 0.26. The headline averaged with the Parkinson-range model has a positive gain in all six cells (+0.8% to +6.1%, largest at Brent 66 days, smallest one-sided p 0.015 at Brent 5 days with a SPA p of 0.009 in that cell), but only the raw p at Brent 5 days is below 0.05 and it does not survive the correction. Adding the OVX-dynamics model never helps and is significantly worse at WTI 5 days. These two components were picked after the earlier results were seen, so even a pass would have needed confirmation on the holdout.
- **Tuned deep-learning architectures (pre-registered in ADR 0007, run 2026-11-27):** N-HiTS, TiDE, iTransformer, TCN, TFT and Informer, each with hyperparameters tuned on pre-2012 rows only and 12 input channels, give no gain over the headline: no architecture helps in any cell (Holm over 36 tests, SPA p between 0.15 and 0.67 per cell). 27 of the 36 raw gains are positive, the largest is TiDE at Brent 66 days (+14.3% QLIKE), and the smallest one-sided p is 0.16 (TFT, Brent 66 days). The Informer had the best validation loss in tuning and the worst test result, so the tuning gains did not carry over to the test period. The ridge control on the same inputs is also null (largest gain +9.3% at WTI 22 days, p = 0.12, outside the family). This is a second controlled null for deep learning, after the one in ADR 0004.
- **Intraday realised volatility for WTI (pre-registered in ADR 0009):** 5-minute realised variance from the free VOLARE archive, WTI only (it has no Brent), does not improve the headline: every Holm p over 9 tests is 1.0, the SPA p per cell is 0.32 to 0.85, and two of the three candidates are significantly worse at 66 days. The headline fitted on the same shorter training sample is 2.5% to 9.8% worse than the headline, so the short history of the intraday data (from 2009-09) explains much of the gap. On equal samples the realised-volatility models gain 3% to 8% over it at 5 and 22 days (raw p 0.04 to 0.09, outside the family), and they do no better than the daily-range model at any horizon.
- **Negative results:** learned residual models do not beat HAR + OVX. The one nominal transformer gain (Brent, 5 days, +2.5% against its own anchor, p = 0.014) does not survive a correction for nine comparisons (Holm-adjusted p = 0.13), and added to the monthly HAR + OVX benchmark it is +1.6% (p = 0.13). Adding futures slope, crude stocks, GPR, EPU or VIX improves QLIKE in none of 12 cells, and makes it significantly worse in some (for example VIX for Brent at 22 days). Small MSE gains appear for WTI at 5 days (policy uncertainty and all groups together). The exchange-rate channel (the broad dollar index, its 22-day change and its 22-day volatility, added to the strict-timing headline) also adds nothing: no QLIKE improvement is significant, none survives Holm correction, and at 5 days the volatility input is significantly worse on MSE(log volatility) (p <= 0.019 in four cells). Its large QLIKE changes at 66 days (+11% to +16%, p > 0.3) come with worse MSE and are not credible. The S&P 500 could not be tested because FRED holds it only from 2016.

Full tables: [results/tables/SUMMARY.md](results/tables/SUMMARY.md). Decisions and caveats: [ROADMAP.md](ROADMAP.md), [docs/adr/](docs/adr/).

## Limitations

- **Multiple testing is corrected only for the 30 headline comparisons** (Holm). The wider model ladder, the new-data and residual tables are not corrected, so treat p-values near 0.05 there as suggestive.
- **No intraday data.** Realised volatility here is built from squared daily returns, a noisy measure; most oil volatility studies use 5-minute realised volatility, which usually helps and may explain part of the gap to published gains. No free multi-year intraday oil series was found (Dukascopy's free export could not be reached and its terms for research use are unclear), so this is left as a limitation. The free VOLARE archive later gave 5-minute realised variance for WTI only, from 2009-09, and it did not help (see Findings). Brent has no intraday measure. Daily futures ranges are a partial substitute and were tested (see Findings): suggestive at long horizons, not significant.
- **Few independent windows at long horizons.** At 66 days the 3,350 origins contain about 50 non-overlapping windows, and the Diebold-Mariano variance uses 66 unweighted autocovariances, which is noisy.
- **One development window of 13.5 years,** a few regimes. Sub-period and ex-2020 results exist for the headline model only. The first 2012 refit has about 1,150 OVX rows.
- **The evidence depends on the expanding window.** With rolling estimation windows (1,000, 504, 252 days) the 5-day gain remains but most other comparisons lose significance after Holm correction (see Findings). The expanding window uses all history since 1987, which is also how the live test is fitted.
- **The headline specification was refined after seeing results** (variance correction, leverage terms, strict OVX timing). All versions are in the tables, but the choice is a forking path.
- **The holdout from 2025-07 was seen in aggregate** by an early run, so only the planned live forward test is a pristine test.
- **Association, not causation.** OVX is a forward-looking market measure, so its link to later volatility is mechanical. The only economic-value check is the exploratory volatility-targeting exercise above, and hedging cost has not been measured.
- **10-day backtests have 391 non-overlapping periods,** which gives low power at the 1% level.
- Futures data end in April 2024, and GPR and EPU are not real-time vintages.

## Repository layout

```
src/oilfc/data/        downloaders and release-date alignment
src/oilfc/features/    daily channels, exogenous features
src/oilfc/eval/        targets, losses, tests, rolling splits, risk, holdout, calibration, Holm
src/oilfc/models/      HAR, OVX and GARCH baselines, residual models
src/oilfc/live/        frozen live forecasts and the scorer
src/oilfc/api/         read-only FastAPI over the live forecasts (docs/api_spec.md)
experiments/           scripts that write results/tables/*.csv
live/                  frozen live forecasts, manifest and scores (see live/README.md)
notebooks/, kaggle/    Kaggle GPU notebook and bundle builder
results/tables/        generated tables (SUMMARY.md is the readable one)
configs/               series and release lags, protocol draft
docs/, literature/     decisions, task cards, free-resource register, literature matrix
tests/                 unit tests (174 pass, 22 are expected failures for unfinished task cards)
prior_work/            reference notes on the earlier thesis
```

## Reproduce

Python 3.12 (the development environment used 3.12.0rc3).

```bash
python -m venv .venv
.venv/Scripts/activate                       # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dl.txt -r requirements-dev.txt
PYTHONPATH=src python -m oilfc.data.build    # add --offline to reuse cached raw files
python -m pytest -q
python experiments/vol_risk_brent.py ladder-only   # Brent ladders (about 10 minutes)
python experiments/vol_risk_brent.py wti ladder-only
python experiments/vol_risk_brent.py wti risk-only        # WTI VaR and ES backtests
python experiments/vol_risk_brent.py risk-only
python experiments/vol_residual_brent.py     # ridge, LightGBM, MLP residuals
python experiments/vol_exog.py               # new data groups
python experiments/vol_ovx_timing.py         # OVX(t) versus OVX(t-1)
python experiments/vol_robustness.py         # sub-periods, Holm correction, calibration (about 10 minutes)
python experiments/vol_window.py             # rolling-window check (about 15 minutes)
python experiments/vol_refit.py              # weekly versus monthly refit (a few minutes)
python experiments/vol_targeting.py          # exploratory volatility targeting
python experiments/vol_fx.py                 # dollar-index channel
python experiments/residual_vs_monthly.py kaggle_residual_monthly   # needs results/kaggle_residual_monthly/ (committed)
python experiments/summarise_vol.py          # writes results/tables/SUMMARY.md
python experiments/live_run.py && python experiments/live_score.py   # the daily workflow does this: run by hand only if you commit live/forecasts at once
python experiments/holdout_final.py         # dry run only: checks the freeze, evaluates nothing (the one real run is done)
```

The transformer experiment runs on a free Kaggle GPU: see [docs/kaggle_transformer_residual.md](docs/kaggle_transformer_residual.md). Its outputs are committed: `results/kaggle_residual_monthly/` (monthly anchor, the reported run) and `results/kaggle_residual/` (the first run with a yearly anchor). Seeds: ridge is deterministic, LightGBM and the MLP use `random_state=0`, the transformer averages seeds 0 to 4. Lint with `python -m ruff check . && python -m ruff format --check .`.

Verified on Windows: the test suite, lint, the offline data build and every experiment script. A fresh install of all three requirement files into a clean Python 3.12 environment on Windows (CPU torch) also passes the suite (179 passed, 22 expected failures, 2026-11-25). Verified on GitHub Actions (Ubuntu, Python 3.12, 2026-11-24, run 45411467186): a fresh install of `requirements.txt` and `requirements-dev.txt`, lint, the format check and the test suite (the torch tests are skipped there because CI installs no deep-learning packages). Not verified: a macOS run, a fresh install of `requirements-dl.txt`, and the data build and experiment scripts on Linux (CI does not run them, they need the network).

## Project stages

- `v0.1.0`: first working volatility and risk benchmark (Brent and WTI ladders, filtered-simulation VaR/ES, residual models, evaluation library with holdout helpers).
- `v0.2.0`: the headline result stated under strict OVX timing and checked for robustness (sub-periods, Holm correction, Bartlett variance, calibration, volatility targeting), a monthly-anchor rerun of the learned residuals (null), more data tests (futures, inventories, GPR, EPU, VIX, dollar index: null), leakage guards for every feature builder, the live forward test with a daily GitHub Actions run, a read-only API, and a green CI run.
- `protocol-frozen` (tag): the evaluation protocol in `configs/protocol.yaml` and ADR 0003, fixed before the holdout run and the live forward test.
- The earlier thesis work this project grew out of is kept outside the repository as a reference, so there is no separate original-code checkpoint: the first tag is `v0.1.0`.

## Live forward test

Because the clean holdout was seen in aggregate by an early run, the only pristine test of the headline is a forward one. Since 2026-11-24, `experiments/live_run.py` writes frozen, SHA-256-stamped forecasts of volatility at 5, 22 and 66 days for Brent and WTI from six models, and `experiments/live_score.py` scores them once the windows have ended. The first forecasts have origin 2026-11-17, and a GitHub Actions workflow now writes and commits new ones automatically. Nothing is scored yet, and a significance test is not meaningful before roughly 60 origins per horizon. How it works and what it can and cannot show: [live/README.md](live/README.md). A read-only API serves the frozen forecasts and scores (`python -m uvicorn oilfc.api.app:app`, spec in [docs/api_spec.md](docs/api_spec.md)).

## Prior work

The earlier thesis on WTI price forecasting at 1, 7, 90 and 180 days is archived with notes in `prior_work/`. It is reference only: its 7-day gain came from look-ahead features, and nothing from it is used here except lessons. The free-resource policy is in [docs/FREE_RESOURCES.md](docs/FREE_RESOURCES.md).

## Licence

MIT, see [LICENSE](LICENSE).
