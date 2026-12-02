# Methodology

## Market data

The project uses daily observations for eight ETFs,
VIX and the 3-month US Treasury rate.

Market returns, volatility, momentum and other
financial indicators are used as model features.

## Classical machine learning

Linear regression, logistic regression, Random Forest
and XGBoost are compared with simple benchmarks.
Chronological splits, hyperparameter tuning and SHAP
are included in the experiments.

## Volatility and risk

GARCH, EGARCH and GJR-GARCH models are compared
using information criteria and forecasting losses.
Value at Risk and Expected Shortfall are evaluated
using historical out-of-sample observations.

## Deep learning

Stacked LSTM and Transformer models use sequences
of market features to forecast daily returns.
Evaluation includes MAE, RMSE, R-squared,
directional accuracy and prediction variability.

Separate classical and deep learning test tables
should not be treated as one matched experiment.

## Statistical comparison

Paired tests, Wilcoxon tests and bootstrap intervals
are used to compare forecasting errors.
Serial dependence may affect statistical inference.

## Trading and derivative pricing

Forecast-based trading strategies are compared
with buy and hold. Transaction costs are examined.

Black-Scholes prices and Greeks are studied
alongside Monte Carlo pricing and convergence.

## Portfolio allocation

Mean-variance optimization, walk-forward testing
and PPO reinforcement learning are compared
with conventional portfolio benchmarks.

## Reproducibility

The section scripts preserve the original experiment
code and depend on earlier notebook steps.
The complete notebooks and trained models are
maintained separately.
