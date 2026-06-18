# Crypto Market Risk Monitor - Model Report

This report evaluates alert-rate-constrained classifiers for market risk monitoring. It is not a trading backtest and should not be read as financial advice.

## Volatility Regime

- Selected model: `xgboost`
- Selected threshold: `0.52`
- Test precision: `0.370`
- Test recall: `0.569`
- Test F1: `0.449`
- Test PR-AUC: `0.426`
- Test ROC-AUC: `0.684`
- Positive class rate: `0.250`
- Confusion matrix `[tn, fp], [fn, tp]`: `[[3272, 1564], [696, 919]]`

### Model Leaderboard

- majority_class: precision `0.000`, recall `0.000`, F1 `0.000`
- logistic_regression: precision `0.361`, recall `0.526`, F1 `0.429`
- xgboost: precision `0.370`, recall `0.569`, F1 `0.449`

## Spike Risk

- Selected model: `xgboost`
- Selected threshold: `0.57`
- Test precision: `0.257`
- Test recall: `0.490`
- Test F1: `0.337`
- Test PR-AUC: `0.274`
- Test ROC-AUC: `0.725`
- Positive class rate: `0.123`
- Confusion matrix `[tn, fp], [fn, tp]`: `[[4526, 1129], [406, 390]]`

### Model Leaderboard

- majority_class: precision `0.000`, recall `0.000`, F1 `0.000`
- logistic_regression: precision `0.228`, recall `0.545`, F1 `0.322`
- xgboost: precision `0.257`, recall `0.490`, F1 `0.337`
