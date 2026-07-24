# Model Card

## Purpose

The models estimate whether each crypto asset is entering a higher-risk market condition based on hourly OHLCV features.

The output is a risk signal, not a trading command.

## Assets

Current local sample:

- `BTCUSDT`
- `ETHUSDT`
- `SOLUSDT`
- `BNBUSDT`

## Targets

## `target_volatility_regime`

Meaning:

```text
The next hour's absolute return is above a rolling 7-day volatility threshold.
```

Purpose:

```text
Detect whether the market may be entering a more volatile regime.
```

## `target_spike_risk`

Meaning:

```text
The next hour's absolute return is above a rolling 30-day 90th percentile threshold.
```

Purpose:

```text
Detect risk of an unusually large next-hour move.
```

## Features

The model uses:

- OHLCV values
- 1-hour return
- 24-hour return
- 7-day return
- log return
- 24-hour rolling volatility
- 7-day rolling volatility
- 30-day rolling volatility
- lagged 24-hour volatility
- 24-hour volume moving average
- volume ratio
- 50-hour moving average
- distance from 50-hour moving average
- hour-of-day cyclic encoding

## Candidate Models

The training pipeline compares:

- majority-class baseline
- logistic regression with scaling and class balancing
- XGBoost classifier

## Validation Method

The project uses chronological train, validation, and test splits.

Reason:

```text
Market data has time order. The model should train on older data and be evaluated on newer data.
```

## Current Test Metrics

From the current generated report:

| Target | Selected model | ROC-AUC | PR-AUC | F1 | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Volatility regime | XGBoost | 0.684 | 0.429 | 0.454 | 0.374 | 0.580 |
| Spike risk | XGBoost | 0.729 | 0.280 | 0.333 | 0.230 | 0.603 |

## How To Interpret The Metrics

The model has signal, but it is not highly precise.

Good:

- ROC-AUC is above random.
- XGBoost beats the majority baseline.
- The pipeline measures false positives and false negatives.

Weak:

- Precision is limited.
- Many warnings can be false positives.
- Some risky events are missed.
- One chronological split is weaker than walk-forward validation.

## Thresholds

The training code chooses thresholds with an alert-rate constraint. This prevents the model from warning all the time.

This is useful for a dashboard because an alert system with too many alerts becomes ignored.

## Intended Use

Use the model for:

- market-risk demo
- educational ML pipeline
- portfolio/internship interview discussion
- local dashboard prototype

Do not use the model for:

- real trading decisions
- financial advice
- automated execution
- production risk management

## Main Risks

- Market behavior changes over time.
- OHLCV-only data may miss important causes of price movement.
- Crypto data can be noisy and regime-dependent.
- Labels are based on a chosen definition of risk, not an objective universal truth.
- The model is trained on a bounded historical sample.

## Interview Explanation

Say:

```text
The model is useful as a risk classifier with measurable but limited signal. I would not claim it predicts prices accurately. I would use the results to discuss the tradeoff between recall, precision, and alert usefulness.
```
