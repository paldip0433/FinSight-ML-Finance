# FinSight

### Machine Learning and Quantitative Finance

FinSight is a research project on financial markets.
The project covers return prediction, volatility
modelling, risk estimation, option pricing,
portfolio optimization and reinforcement learning.

The main aim is to study how different statistical
and machine learning models perform on financial data.

The models are compared with simple benchmarks.
The project also studies whether better predictions
lead to better trading and portfolio results.

<p align="center">
  <img src="figures/portfolio_returns.png" alt="Portfolio returns on unseen market data" width="85%">
</p>

*Portfolio returns on unseen market data*

---

## Contents

- [Data](#1-data)
- [Classical machine learning](#2-classical-machine-learning)
- [Volatility and risk](#3-volatility-and-risk)
- [LSTM](#4-lstm)
- [Transformer](#5-transformer)
- [Statistical comparison](#6-statistical-comparison)
- [Trading strategies](#7-trading-strategies)
- [Option pricing](#8-option-pricing)
- [Portfolio optimization](#9-portfolio-optimization)
- [Reinforcement learning](#10-reinforcement-learning)
- [Main findings](#11-main-findings)
- [Repository structure](#12-repository-structure)
- [Running the project](#13-running-the-project)

---

## 1. Data

The project uses daily market data from
January 2010 to July 2026.

Eight ETFs are used along with the VIX index.

| Symbol | Description |
|---|---|
| SPY | S&P 500 |
| QQQ | Nasdaq-100 |
| IWM | Russell 2000 |
| TLT | Long-term US Treasury bonds |
| GLD | Gold |
| USO | Crude oil |
| EFA | Developed international markets |
| EEM | Emerging markets |
| VIX | Market volatility index |

The data preparation includes simple returns,
log returns, rolling statistics, lagged returns,
technical indicators and volatility features.

The observations are split in time order.
Future observations are not used to train
the earlier models.

[Raw data](data/raw/) |
[Processed data](data/processed/) |
[Data analysis results](results/01_data_eda/)

### Asset performance

| Ticker | Final Wealth | Total Return | CAGR | Annualized Return | Annualized Volatility | Sharpe Ratio | Best Day | Worst Day | Positive Day % | Maximum Drawdown | Peak Date | Trough Date | Recovery Date | Recovery Calendar Days | Current Drawdown | Calmar Ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SPY | 8.5438 | 7.5438 | 0.1382 | 0.1297 | 0.1715 | 0.7566 | 0.099863 | -0.1159 | 55.2436 | -0.3372 | 2020-02-19 | 2020-03-23 | 2020-08-10 | 140.0000 | -0.016509 | 0.4100 |
| QQQ | 16.9895 | 15.9895 | 0.1864 | 0.1713 | 0.2071 | 0.8273 | 0.1134 | -0.1276 | 55.8435 | -0.3512 | 2021-11-19 | 2022-11-03 | 2023-12-13 | 405.0000 | -0.077959 | 0.5309 |
| IWM | 5.3565 | 4.3565 | 0.1066 | 0.1015 | 0.2228 | 0.4554 | 0.087561 | -0.1423 | 53.5157 | -0.4113 | 2018-08-31 | 2020-03-23 | 2020-11-09 | 231.0000 | -0.030787 | 0.2592 |
| TLT | 1.4058 | 0.4058 | 0.020768 | 0.020597 | 0.1497 | 0.1376 | 0.072534 | -0.069019 | 51.9558 | -0.4835 | 2020-08-04 | 2023-10-19 | — | — | -0.4319 | 0.042953 |
| GLD | 3.3838 | 2.3838 | 0.076343 | 0.073719 | 0.1673 | 0.4408 | 0.061647 | -0.1084 | 52.8198 | -0.4556 | 2011-08-22 | 2015-12-17 | 2020-07-29 | 1686.0000 | -0.2508 | 0.1676 |
| USO | 0.4009 | -0.5991 | -0.053663 | -0.055269 | 0.3673 | -0.1505 | 0.1542 | -0.2919 | 51.4039 | -0.9528 | 2011-04-08 | 2020-04-28 | — | — | -0.6424 | -0.056320 |
| EFA | 2.5726 | 1.5726 | 0.058684 | 0.057143 | 0.1850 | 0.3089 | 0.081348 | -0.1164 | 52.9878 | -0.3419 | 2018-01-26 | 2020-03-23 | 2020-11-16 | 238.0000 | -0.006212 | 0.1716 |
| EEM | 2.0077 | 1.0077 | 0.042961 | 0.042150 | 0.2172 | 0.1941 | 0.077450 | -0.1333 | 52.2198 | -0.3982 | 2021-02-17 | 2022-10-24 | 2025-09-16 | 1058.0000 | -0.099986 | 0.1079 |

[Full results](results/01_data_eda/01_7_performance_risk_summary.csv)

<p align="center">
  <img src="figures/01_data_eda/return_correlation_heatmap.png" alt="Asset correlations" width="48%">
  <img src="figures/01_data_eda/01_5_EEM_return_distribution.png" alt="Return distributions" width="48%">
</p>

Asset correlations | Return distributions

<p align="center">
  <img src="figures/01_data_eda/normalized_cumulative_wealth.png" alt="Asset performance" width="48%">
  <img src="figures/01_data_eda/historical_drawdowns.png" alt="Market drawdowns" width="48%">
</p>

Asset performance | Market drawdowns

---

## 2. Classical Machine Learning

The first set of models uses linear regression,
logistic regression, Random Forest and XGBoost.

Regression models predict daily returns.
Classification models predict the direction
of the next return.

The models are compared with simple baselines.
Hyperparameter tuning and SHAP analysis
are also included.

### Regression results

| Model | MAE | RMSE | R2 | Correlation |
| --- | --- | --- | --- | --- |
| Training Mean | 0.006723 | 0.010175 | -7.716e-05 | — |
| Zero Return | 0.006785 | 0.010195 | -0.003975 | — |
| Linear Regression | 0.006996 | 0.010460 | -0.056828 | 0.074296 |
| Random Forest | 0.006720 | 0.010116 | 0.011408 | 0.1079 |
| Tuned Random Forest | 0.006692 | 0.010134 | 0.008001 | 0.091658 |
| XGBoost | 0.007064 | 0.010666 | -0.098892 | 0.005220 |
| Tuned XGBoost | 0.006763 | 0.010107 | 0.013210 | 0.1175 |

[Full results](results/02_classical_ml/02_9_final_regression_test_comparison.csv)

### Classification results

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | Average Precision | Log Loss | Brier Score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Majority Class Baseline | 0.5731 | 0.5731 | 1.0000 | 0.7286 | — | — | — | — |
| Logistic Regression | 0.5629 | 0.5837 | 0.8279 | 0.6847 | 0.5106 | 0.5729 | 0.6999 | 0.2521 |
| Tuned Logistic Regression | 0.5629 | 0.5837 | 0.8279 | 0.6847 | 0.5106 | 0.5729 | 0.6999 | 0.2521 |
| Random Forest | 0.5204 | 0.5644 | 0.7151 | 0.6309 | 0.4886 | 0.5618 | 0.6925 | 0.2497 |
| Tuned Random Forest | 0.5425 | 0.5691 | 0.8309 | 0.6755 | 0.4774 | 0.5493 | 0.6953 | 0.2509 |
| XGBoost | 0.5204 | 0.5591 | 0.7715 | 0.6484 | 0.4803 | 0.5521 | 0.7264 | 0.2640 |
| Tuned XGBoost | 0.5340 | 0.5705 | 0.7567 | 0.6505 | 0.4721 | 0.5488 | 0.7530 | 0.2738 |

[Full results](results/02_classical_ml/02_9_final_classification_test_comparison.csv)

<p align="center">
  <img src="figures/02_classical_ml/02_12_logistic_ROC_curve.png" alt="Classification comparison" width="48%">
</p>

Classification comparison

<p align="center">
  <img src="figures/02_classical_ml/02_11_logistic_SHAP_summary.png" alt="SHAP analysis" width="48%">
  <img src="figures/02_classical_ml/02_10_random_forest_regression_feature_importance.png" alt="Feature importance" width="48%">
</p>

SHAP analysis | Feature importance

The return prediction results are close
to those of the simple baselines.

The classification models do not beat the
majority-class baseline in test accuracy.

[All classical ML results](results/02_classical_ml/)

---

## 3. Volatility and Risk

Daily financial returns often have periods
of high and low volatility.

The project uses GARCH models to study
these changes.

The models include GARCH, EGARCH and
GJR-GARCH with Student-t errors.

Value at Risk (VaR) and Expected Shortfall (ES)
are used to study large losses.

### Volatility model comparison

| Model | Log Likelihood | AIC | BIC | Forecast MSE | Forecast MAE | Forecast QLIKE | AIC Rank | BIC Rank | MSE Rank | MAE Rank | QLIKE Rank | Overall Rank Score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Student-t EGARCH(1,1) | -5131.6064 | 10275.2129 | 10313.2226 | 15.6558 | 1.0332 | 0.9170 | 1.0000 | 1.0000 | 1.0000 | 2.0000 | 3.0000 | 1.6000 |
| Student-t GJR-GARCH(1,1) | -5146.8664 | 10305.7327 | 10343.7425 | 15.6738 | 1.0376 | 0.8515 | 2.0000 | 2.0000 | 2.0000 | 3.0000 | 1.0000 | 2.0000 |
| Student-t GARCH(1,1) | -5224.5855 | 10459.1709 | 10490.8457 | 15.8163 | 1.0297 | 0.8536 | 3.0000 | 3.0000 | 3.0000 | 1.0000 | 2.0000 | 2.4000 |

[Full results](results/03_volatility_risk/03_9_final_volatility_model_selection.csv)

<p align="center">
  <img src="figures/03_volatility_risk/03_6_out_of_sample_volatility_forecasts.png" alt="Volatility forecasts" width="48%">
  <img src="figures/03_volatility_risk/03_5_volatility_model_comparison.png" alt="GARCH model comparison" width="48%">
</p>

Volatility forecasts | GARCH model comparison

### VaR coverage

| Confidence Level | Expected Rate | Observed Rate | Violations | Observations | Rate Error |
| --- | --- | --- | --- | --- | --- |
| 95% | 0.050000 | 0.056355 | 47 | 834 | 0.006355 |
| 99% | 0.010000 | 0.017986 | 15 | 834 | 0.007986 |

[Full results](results/03_volatility_risk/03_10_final_VaR_coverage.csv)

### Expected Shortfall

| Confidence Level | Observed Average Tail Loss | Model Expected Shortfall | Tail Observations |
| --- | --- | --- | --- |
| 95% | 1.8977 | 1.6171 | 47 |
| 99% | 2.7314 | 2.2505 | 15 |

[Full results](results/03_volatility_risk/03_10_final_ES_validation.csv)

<p align="center">
  <img src="figures/03_volatility_risk/03_8_SPY_VaR_backtest.png" alt="Value at Risk" width="48%">
  <img src="figures/03_volatility_risk/03_7_Qlike_by_VIX_regime.png" alt="Risk across market regimes" width="48%">
</p>

Value at Risk | Risk across market regimes

EGARCH gives the lowest AIC in the final
volatility model comparison.

GJR-GARCH gives the lowest QLIKE loss.

The VaR violation rates are higher than
expected, especially during high VIX periods.

[All volatility and risk results](results/03_volatility_risk/)

---

## 4. LSTM

LSTM is used to predict daily SPY returns
from past market observations.

Different sequence lengths, model sizes
and training settings are tested.

The final locked LSTM uses 60 time steps
and 44 input features.

<p align="center">
  <img src="figures/04_lstm/04_3_baseline_LSTM_loss.png" alt="LSTM training loss" width="48%">
  <img src="figures/04_lstm/04_7_final_LSTM_actual_vs_predicted.png" alt="Actual and predicted returns" width="48%">
</p>

LSTM training loss | Actual and predicted returns

<p align="center">
  <img src="figures/04_lstm/04_8_LSTM_error_distribution.png" alt="Prediction errors" width="48%">
  <img src="figures/04_lstm/04_6_sequence_length_comparison.png" alt="Sequence length experiment" width="48%">
</p>

Prediction errors | Sequence length experiment

### Locked LSTM results

| Model | Sequence Length | Features | Parameters | MAE | RMSE | R2 | Correlation | Directional Accuracy | Prediction Std Ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Zero Return | — | — | — | 0.006786 | 0.010204 | -0.003473 | — | — | — |
| Final Stacked LSTM | 60.0000 | 44.0000 | 40865.0000 | 0.006723 | 0.010182 | 0.000960 | 0.031929 | 0.5719 | 0.033738 |

[Full results](results/04_lstm/04_8_FINAL_LSTM_LOCKED_RESULTS.csv)

The LSTM predictions have much less variation
than the actual daily returns.

[All LSTM results](results/04_lstm/)

---

## 5. Transformer

The Transformer model uses attention
to study past market observations.

The model includes positional encoding,
multi-head attention and feed-forward layers.

The experiments study different model settings
and compare the forecasts with LSTM
and the zero-return baseline.

### Deep learning comparison

| Model | MAE | RMSE | R2 | Correlation | Directional Accuracy | Prediction Std | Prediction Std Ratio | MAE Improvement Pct | RMSE Improvement Pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Zero Return | 0.006786 | 0.010204 | -0.003473 | — | — | — | — | — | — |
| Final Stacked LSTM | 0.006761 | 0.010193 | -0.001240 | 0.032101 | 0.5514 | 0.000127 | 0.012464 | 0.3693 | 0.1113 |
| Final Transformer | 0.006708 | 0.010174 | 0.002366 | 0.064662 | 0.5702 | 0.000675 | 0.066223 | 1.1476 | 0.2914 |

[Full results](results/06_statistical_comparison/final_deep_learning_performance.csv)

<p align="center">
  <img src="figures/forecast_comparison.png" alt="Forecast errors of the baseline, LSTM and Transformer" width="85%">
</p>

*Forecast errors of the baseline, LSTM and Transformer*

The Transformer has slightly lower forecast
errors in the paired model comparison.

However, both deep learning models have
R-squared values close to zero.

The LSTM in this comparison comes from
an earlier experiment. Its results differ
from the separate locked LSTM experiment.

[All Transformer results](results/05_transformer/)

---

## 6. Statistical Comparison

A small difference in prediction error
does not always mean that one model
is better than another.

The LSTM and Transformer forecast errors
are compared using statistical tests.

The tests include a paired t-test,
Wilcoxon signed-rank test, bootstrap
confidence intervals and Cohen's d.

### Statistical test results

| Comparison | Mean MAE Difference | Std MAE Difference | Paired t Statistic | Paired t pvalue | Wilcoxon Statistic | Wilcoxon pvalue | Cohens d | Bootstrap CI Lower | Bootstrap CI Upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LSTM vs Transformer | 5.282e-05 | 0.001054 | 1.2105 | 0.2266 | 80289.0000 | 0.2093 | 0.050090 | -3.315e-05 | 0.000140 |

[Full results](results/06_statistical_comparison/lstm_vs_transformer_statistical_comparison.csv)

<p align="center">
  <img src="figures/06_statistical_comparison/06_8_absolute_error_comparison.png" alt="Forecast error comparison" width="48%">
  <img src="figures/06_statistical_comparison/06_8_rolling_mae_comparison.png" alt="Bootstrap comparison" width="48%">
</p>

Forecast error comparison | Bootstrap comparison

The paired tests do not show a significant
difference at the 5% level.

This does not prove that the two models
are equally good.

[All statistical comparisons](results/06_statistical_comparison/)

---

## 7. Trading Strategies

The return forecasts are also used
to construct trading strategies.

The strategies include:

- SPY buy and hold
- Transformer long-only
- Transformer long-short

The results are compared using returns,
volatility, Sharpe ratio and maximum drawdown.
Transaction costs are studied separately.

### Trading strategy comparison

| Strategy | Threshold | Transaction Cost | Total Return | Annualized Return | Annualized Volatility | Sharpe Ratio | Maximum Drawdown | Win Rate | Trades |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Buy_Hold | — | — | 0.3776 | 0.1482 | 0.1618 | 0.9159 | -0.1921 | 0.5702 | — |
| Transformer_Long_Only | 0.000500 | 0.000000 | 0.1244 | 0.051901 | 0.060186 | 0.8623 | -0.074618 | 0.1387 | 6.0000 |
| Transformer_Long_Short | 0.000500 | 0.000000 | -0.2923 | -0.1386 | 0.1621 | -0.8550 | -0.3361 | 0.4726 | 11.0000 |

[Full results](results/07_trading_evaluation/07_7_final_trading_strategy_comparison.csv)

<p align="center">
  <img src="figures/07_trading_evaluation/07_1_cumulative_strategy_performance.png" alt="Strategy returns" width="48%">
  <img src="figures/07_trading_evaluation/07_1_strategy_drawdown.png" alt="Strategy drawdowns" width="48%">
</p>

Strategy returns | Strategy drawdowns

### Effect of transaction costs

| Transaction Cost | Total Return | Annualized Return | Sharpe Ratio | Maximum Drawdown | Trades |
| --- | --- | --- | --- | --- | --- |
| 0.000000 | 0.1244 | 0.051901 | 0.8623 | -0.074618 | 6 |
| 0.000500 | 0.1211 | 0.050543 | 0.8402 | -0.075542 | 6 |
| 0.001000 | 0.1177 | 0.049185 | 0.8180 | -0.076465 | 6 |
| 0.002000 | 0.1110 | 0.046474 | 0.7731 | -0.078310 | 6 |

[Full results](results/07_trading_evaluation/07_7_transaction_cost_robustness.csv)

<p align="center">
  <img src="figures/07_trading_evaluation/07_2_transaction_cost_sensitivity.png" alt="Transaction cost experiment" width="48%">
  <img src="figures/07_trading_evaluation/07_2_sharpe_threshold_robustness.png" alt="Strategy performance" width="48%">
</p>

Transaction cost experiment | Strategy performance

The long-only strategy has a smaller drawdown
than buy and hold in the final comparison.

However, its return is also lower.

The long-short strategy gives a negative return.

[All trading results](results/07_trading_evaluation/)

---

## 8. Option Pricing

European call and put options are priced
using the Black-Scholes formula.

Monte Carlo simulation is used to estimate
the same option prices.

The project also studies option Greeks,
price changes and simulation errors.

The stock price under the risk-neutral model is

$$
S_T = S_0 \exp\left[
(r-\frac{\sigma^2}{2})T
+\sigma\sqrt{T}Z
\right],
\qquad Z \sim N(0,1).
$$

The Monte Carlo call price is estimated by

$$
\widehat{C}
$$
=
$$
e^{-rT}\frac{1}{N}
\sum_{i=1}^{N}
\max(S_T^{(i)}-K,0).
$$

### Black-Scholes and Monte Carlo prices

| Option | Black Scholes Price | Monte Carlo Price | Standard Error | CI Lower | CI Upper | Difference | Absolute Error Pct | BS Inside 95CI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Call | 70.1043 | 70.1507 | 0.1897 | 69.7788 | 70.5225 | 0.046335 | 0.066094 | True |
| Put | 33.6712 | 33.6691 | 0.1095 | 33.4545 | 33.8837 | -0.002158 | 0.006410 | True |

[Full results](results/08_derivative_pricing/08_7_monte_carlo_final_validation.csv)

<p align="center">
  <img src="figures/08_derivative_pricing/08_3_black_scholes_scenario_analysis.png" alt="Black-Scholes option prices" width="48%">
  <img src="figures/08_derivative_pricing/08_5_monte_carlo_call_convergence.png" alt="Monte Carlo convergence" width="48%">
</p>

Black-Scholes option prices | Monte Carlo convergence

<p align="center">
  <img src="figures/08_derivative_pricing/08_2_maturity_sensitivity.png" alt="Option price sensitivity" width="48%">
</p>

Option price sensitivity

The Black-Scholes prices lie inside the
Monte Carlo 95% confidence intervals
for both call and put options.

This checks the simulation against the
analytical model, not against market option prices.

[All option pricing results](results/08_derivative_pricing/)

---

## 9. Portfolio Optimization

The portfolio section compares different
ways of allocating money across the eight ETFs.

The methods include equal weight,
maximum Sharpe and minimum volatility.

Walk-forward testing is used to update
the portfolios using past observations.

Transaction costs are included in
the final portfolio results.

For portfolio weights $w$, expected returns $\mu$
and covariance matrix $\Sigma$,

$$
R_p = w^\top\mu,
\qquad
\sigma_p = \sqrt{w^\top\Sigma w}.
$$

The minimum volatility portfolio solves

$$
\min_w \quad w^\top\Sigma w
$$

subject to

$$
\sum_i w_i=1,\qquad w_i\geq 0.
$$

<p align="center">
  <img src="figures/09_portfolio_rl/09_3_efficient_frontier.png" alt="Efficient frontier" width="85%">
</p>

*Efficient frontier*

### Walk-forward portfolio results

| Strategy | Gross Total Return | Net Total Return | Gross Annualized Return | Net Annualized Return | Gross Volatility | Net Volatility | Gross Sharpe | Net Sharpe | Gross Maximum Drawdown | Net Maximum Drawdown | Mean Rebalance Turnover | Total Transaction Cost | Return Impact | Sharpe Impact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SPY_Buy_Hold | 5.3560 | 5.3560 | 0.1464 | 0.1464 | 0.1681 | 0.1681 | 0.6070 | 0.6070 | -0.3372 | -0.3372 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Equal_Weight | 2.0258 | 2.0192 | 0.085234 | 0.085059 | 0.1328 | 0.1328 | 0.3153 | 0.3140 | -0.2898 | -0.2898 | 0.077963 | 0.002183 | 0.000175 | 0.001214 |
| Maximum_Sharpe | 4.7563 | 4.6710 | 0.1380 | 0.1368 | 0.1468 | 0.1468 | 0.6223 | 0.6148 | -0.2921 | -0.2928 | 0.5331 | 0.014928 | 0.001255 | 0.007518 |
| Minimum_Volatility | 1.8601 | 1.8440 | 0.080728 | 0.080277 | 0.092555 | 0.092551 | 0.3580 | 0.3535 | -0.2615 | -0.2616 | 0.2018 | 0.005649 | 0.000451 | 0.004500 |

[Full results](results/09_portfolio_rl/09_8_final_portfolio_results.csv)

<p align="center">
  <img src="figures/09_portfolio_rl/09_5_corrected_walk_forward_performance.png" alt="Walk-forward portfolio returns" width="48%">
</p>

Walk-forward portfolio returns

The maximum Sharpe portfolio has a slightly
higher Sharpe ratio than SPY in the long
walk-forward experiment.

The minimum volatility portfolio has
lower risk but also lower returns.

---

## 10. Reinforcement Learning

Proximal Policy Optimization (PPO) is used
to learn portfolio weights.

The agent is trained using historical market data.
Its performance is then checked on unseen data.

The final experiment compares PPO with
four portfolio benchmarks.

### Final out-of-sample portfolio comparison

| Strategy | Total Return | Annualized Return | Annualized Volatility | Sharpe Ratio | Maximum Drawdown | Mean Turnover | Total Transaction Cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SPY_Buy_Hold | 0.8676 | 0.2077 | 0.1499 | 1.0522 | -0.1876 | 0.000000 | 0.000000 |
| Equal_Weight | 0.7155 | 0.1771 | 0.1216 | 1.0453 | -0.1339 | 0.007111 | 0.005931 |
| Maximum_Sharpe | 0.7218 | 0.1784 | 0.1549 | 0.8291 | -0.1697 | 0.006035 | 0.005033 |
| Minimum_Volatility | 0.3556 | 0.096288 | 0.099987 | 0.4629 | -0.1116 | 0.006763 | 0.005641 |
| PPO | -0.4038 | -0.1447 | 0.1919 | -1.0147 | -0.4860 | 1.4021 | 1.1694 |

[Full results](results/09_portfolio_rl/09_9_8_final_rl_oos_results.csv)

<p align="center">
  <img src="figures/portfolio_returns.png" alt="Final portfolio return comparison" width="85%">
</p>

*Final portfolio return comparison*

<p align="center">
  <img src="figures/portfolio_sharpe.png" alt="Final portfolio Sharpe ratio comparison" width="85%">
</p>

*Final portfolio Sharpe ratio comparison*

<p align="center">
  <img src="figures/09_portfolio_rl/09_9_7_ppo_sharpe_comparison.png" alt="PPO out-of-sample performance" width="48%">
</p>

PPO out-of-sample performance

PPO does not beat the simple portfolio
benchmarks on unseen data.

It has a negative return, a large drawdown
and high portfolio turnover.

The high turnover also leads to higher
transaction costs.

[All portfolio and PPO results](results/09_portfolio_rl/)

---

## 11. Main Findings

- Daily returns are difficult to predict.
- Random Forest and XGBoost give only small
  improvements over simple return baselines.
- The classification models do not beat
  the majority-class baseline in test accuracy.
- LSTM and Transformer have similar forecast errors.
- GARCH models help describe changes in volatility.
- Risk estimates are less accurate during
  high volatility periods.
- Monte Carlo prices are close to Black-Scholes prices.
- Portfolio diversification reduces risk.
- PPO performs poorly on unseen market data.

More complex models do not always give
better financial results.

---

## 12. Repository Structure

| Folder | Description |
|---|---|
| [data/raw/](data/raw/) | Original market data |
| [data/processed/](data/processed/) | Processed datasets |
| [models/](models/) | Saved models and weights |
| [figures/](figures/) | Research plots |
| [results/](results/) | Experimental results |
| [notebooks/](notebooks/) | Research notebooks |
| [src/](src/) | Python functions and model code |
| [scripts/](scripts/) | Experiment scripts |
| [configs/](configs/) | Experiment settings |
| [reports/](reports/) | Research and validation reports |
| [_runtime_backup/](_runtime_backup/) | Original runtime files |
| [tests/](tests/) | Test directory |

### Saved Models

The repository contains saved classical ML models,
GARCH models, LSTM and Transformer models,
scalers and PPO model files.

The model files are saved in different formats,
including Joblib, JSON, Keras, H5, Pickle and ZIP.

| File format | Number of files |
|---|---:|
| `.csv` | 19 |
| `.joblib` | 16 |
| `.json` | 6 |
| `.keras` | 8 |
| `.pkl` | 11 |
| `.weights.h5` | 8 |
| `.zip` | 2 |

[Saved model inventory](models/model_manifest.csv)

[Model loading checks](reports/model_reload_validation.csv)

[Saved model prediction checks](reports/model_equivalence_validation.csv)

[Weight file checks](reports/weight_file_validation.csv)

---

## 13. Running the Project

Clone the repository:

```bash
git clone https://github.com/paldip0433/FinSight-ML-Finance.git
cd FinSight-ML-Finance
```

The package versions used in the experiments
are listed in `requirements.txt`.

The experiments were run in Google Colab.
Some package versions may need changes
when running on another system.

### Notebooks

- [FinSight_ML_Finance.ipynb](notebooks/FinSight_ML_Finance.ipynb)

- [FinSight_Portable.ipynb](notebooks/FinSight_Portable.ipynb)

The original notebook contains the saved
experiment outputs.

The portable notebook contains updated paths
and tools for saving experiment results.

The portable notebook has not yet been tested
through a complete fresh run.

The scripts are exported from the original
notebook. Some scripts depend on variables
created in earlier sections.

Only load saved Pickle and Joblib files
from a source you trust.

### Libraries Used

NumPy, Pandas, Matplotlib, SciPy,
Scikit-learn, XGBoost, SHAP, ARCH,
Statsmodels, TensorFlow, Keras,
PyTorch, Gymnasium and Stable-Baselines3.

### Limitations

The experiments use historical daily data.
The results may change across time periods
and market conditions.

The statistical tests do not fully account
for possible dependence between daily errors.

The PPO results are based on the saved
experiment and do not cover every possible
training setting.

Some notes in the original notebook may
refer to earlier experiment results.
The comparison tables in this README use
the saved result files.

This project is for research and learning.
It is not investment advice.

---

## Research Files

[Datasets](data/) |
[Models](models/) |
[Results](results/) |
[Figures](figures/) |
[Notebooks](notebooks/) |
[Reports](reports/)
