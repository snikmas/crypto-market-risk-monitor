# Crypto Market Risk Monitor - Model Report

This report evaluates alert-rate-constrained classifiers for market risk monitoring. It is not a trading backtest and should not be read as financial advice.

## Volatility Regime

- Selected model: `xgboost`
- Selected threshold: `0.52`
- Test precision: `0.374`
- Test recall: `0.580`
- Test F1: `0.454`
- Test PR-AUC: `0.429`
- Test ROC-AUC: `0.684`
- Positive class rate: `0.250`
- Confusion matrix `[tn, fp], [fn, tp]`: `[[3266, 1570], [679, 936]]`

### Model Leaderboard

- majority_class: precision `0.000`, recall `0.000`, F1 `0.000`
- logistic_regression: precision `0.361`, recall `0.526`, F1 `0.429`
- xgboost: precision `0.374`, recall `0.580`, F1 `0.454`

## Spike Risk

- Selected model: `xgboost`
- Selected threshold: `0.52`
- Test precision: `0.230`
- Test recall: `0.603`
- Test F1: `0.333`
- Test PR-AUC: `0.280`
- Test ROC-AUC: `0.729`
- Positive class rate: `0.123`
- Confusion matrix `[tn, fp], [fn, tp]`: `[[4049, 1606], [316, 480]]`

### Model Leaderboard

- majority_class: precision `0.000`, recall `0.000`, F1 `0.000`
- logistic_regression: precision `0.228`, recall `0.545`, F1 `0.322`
- xgboost: precision `0.230`, recall `0.603`, F1 `0.333`
