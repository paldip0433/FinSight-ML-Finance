# FinSight — Machine Learning in Finance

FinSight studies daily market returns, volatility,
option prices and portfolio allocation. The main
goal is to check whether machine learning models
improve on simple financial benchmarks.

## Data

- SPY, QQQ, IWM, TLT, GLD, USO, EFA and EEM.
- VIX and the 3-month US Treasury rate.
- 4 January 2010 to 31 July 2026.
- 4,168 common market observations.

## Experiments

| Section | Methods |
|---|---|
| Market analysis | Returns, drawdowns, correlations, market regimes |
| Classical ML | Linear and logistic regression, Random Forest, XGBoost, SHAP |
| Volatility | GARCH, EGARCH, GJR-GARCH, VaR, Expected Shortfall |
| Deep learning | LSTM, Transformer |
| Model comparison | Paired tests, Wilcoxon test, bootstrap |
| Trading | Long-only, long-short, transaction costs |
| Option pricing | Black-Scholes, Greeks, Monte Carlo |
| Portfolio | Mean-variance optimization, walk-forward testing, PPO |

## Main results

### Return prediction

| Model | MAE | RMSE |
|---|---:|---:|
| Zero return | 0.006786 | 0.010204 |
| LSTM | 0.006761 | 0.010193 |
| Transformer | 0.006708 | 0.010174 |

The Transformer had the lowest error in the paired
comparison, but the improvement was not statistically
significant (paired t-test p = 0.227).

None of the classical classifiers beat the
majority-class accuracy of 57.31%.

[Forecast results](results/06_statistical_comparison/final_deep_learning_performance.csv)

[Statistical tests](results/06_statistical_comparison/lstm_vs_transformer_statistical_comparison.csv)

![Forecast comparison](figures/forecast_comparison.png)

### Volatility and option pricing

EGARCH had the lowest AIC, while GJR-GARCH
had the lowest forecast QLIKE.

The 95% and 99% VaR violation rates were
5.64% and 1.80%, above their target rates.

Monte Carlo call and put prices differed from
Black-Scholes prices by 0.066% and 0.006%.
Both analytical prices were inside the simulated
95% confidence intervals.

### Portfolio and reinforcement learning

Results from the final PPO out-of-sample comparison:

| Strategy | Annualized return | Sharpe ratio | Max drawdown |
|---|---:|---:|---:|
| SPY buy and hold | 20.77% | 1.052 | -18.76% |
| Equal weight | 17.71% | 1.045 | -13.39% |
| Maximum Sharpe | 17.84% | 0.829 | -16.97% |
| Minimum volatility | 9.63% | 0.463 | -11.16% |
| PPO | -14.47% | -1.015 | -48.60% |

PPO performed poorly outside training.
High turnover and trading costs were major concerns.

The Transformer trading strategy also failed
to beat buy and hold in total return.

[Portfolio results](results/09_portfolio_rl/09_9_8_final_rl_oos_results.csv)

![Portfolio returns](figures/portfolio_returns.png)

![Portfolio Sharpe ratios](figures/portfolio_sharpe.png)

## Project structure

| Directory | Contents |
|---|---|
| data/raw/ | Original market datasets |
| data/processed/ | Processed market data and returns |
| models/ | Trained models, weights, scalers and histories |
| results/ | Complete experimental results |
| figures/ | Research plots and visualizations |
| notebooks/ | Original and portable research notebooks |
| src/ | Model implementations and research utilities |
| scripts/ | Original experiment code by section |
| configs/ | Experiment and environment configurations |
| reports/ | Research findings and validation reports |
| _runtime_backup/ | Original runtime artifacts and backups |

The repository preserves the complete research project,
including trained models and experimental outputs.

## Code and reproducibility

The section scripts preserve the original
experiment code and depend on earlier notebook steps.

The requirements file records the original Colab
environment. Some packages may need platform-specific
installation.

The portable notebook has passed syntax checks
but has not been tested in a complete fresh run.

## Notes

The results are historical, not live trading results.
Small prediction gains do not establish profitability.
The PPO result represents one preserved run.

See [methodology](reports/methodology.md) and
[findings](reports/findings.md) for further details.
