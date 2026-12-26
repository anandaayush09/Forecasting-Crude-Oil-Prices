# 0015. Protocol v4: three free inputs for the price study

- Status: **accepted by Aayush on 2026-12-26.** Nothing described here had been run at acceptance.
- Date: 2026-12-26

## Context

In the v3 price study no model beat the last close. v3 left three inputs out: revised macro series (no real-time vintages were available then), most weekly petroleum data, and news articles. All three have free sources, so the question can be asked without paying for data.

## Decision

`configs/protocol_v4.yaml` adds each block to the v3 features on its own, for ridge and LightGBM, and tests the result against no-change with one Holm family of 26 tests.

## Why these choices

- **Exploratory, not confirmatory.** The v3 results are known, so a positive result here would be chosen after looking. It could only justify a new live track.
- **One block at a time.** Adding all inputs together would not say which one mattered.
- **No deep models.** They did not help in v3, and ridge and LightGBM run without a GPU.
- **First releases for macro data.** A revised series contains information that did not exist at the forecast date.
- **News from tone and volume only.** Article text would need downloaded language models, and a model trained on later text can know the outcome.

## Recorded before the freeze

- The six weekly series ids were confirmed against EIA.
- Crude net imports are negative in some weeks, so they enter as a four-week difference, not a log change.
- GDELT refused requests from the development machine (rate limit), so its start date is not yet confirmed.

## Limits

- The weekly files are current versions, not real-time vintages.
- News history is short, so the news comparison has its own, later sample and little power.

## After the freeze (2026-12-26)

- GDELT returned daily values from 2017-01-01, so the start in `history_from` holds. It has no value on 21 days (eight of them in June 2025); the last known value is used.
- The first news run trained the base on four more rows than the news model, against the plan. The code was fixed before any news result was committed. The news forecasts did not change.
