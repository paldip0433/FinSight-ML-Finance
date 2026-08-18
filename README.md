# FinSight - Machine Learning, Risk Modeling & Portfolio Optimization

> An end-to-end quantitative finance and machine-learning research framework combining classical ML, XGBoost, GARCH-family volatility modeling, deep learning, derivative pricing, portfolio optimization, and reinforcement learning.

## Overview

**FinSight** is an academic quantitative-finance project designed to study the complete pipeline from financial data and forecasting to risk analysis, trading decisions, portfolio construction, and reinforcement-learning-based allocation.

The project deliberately emphasizes **chronological validation and economic evaluation** rather than relying only on predictive accuracy. Models are evaluated using out-of-sample data, risk metrics, transaction costs, turnover, drawdown, and portfolio performance.

The central research question is:

> **Does increasing model complexity necessarily lead to better out-of-sample financial performance?**

The final experiments provide a useful answer: sophisticated models can be informative, but strong in-sample performance does not guarantee robust out-of-sample investment performance.

---

## What is implemented

The current notebook contains the following major components:

### 01 - Financial Data & Exploratory Analysis
- Multi-asset ETF data preparation and common-date alignment
- Return statistics
- Drawdown and risk analysis
- Market-regime analysis
- Financial feature engineering

### 02 - Classical Machine Learning
- Regression and classification modeling
- Logistic Regression
- Random Forest
- XGBoost
- Hyperparameter tuning
- Time-series cross-validation
- Train/validation/test comparison
- Feature importance
- Permutation importance
- SHAP explainability
- Residual and classification diagnostics

### 03 - Volatility & Risk Modeling
- GARCH(1,1)
- Student-t GARCH
- Student-t EGARCH
- Student-t GJR-GARCH
- Volatility persistence and asymmetry
- Rolling out-of-sample volatility forecasting
- VIX regime analysis
- Value at Risk (VaR)
- Expected Shortfall (ES)
- VaR backtesting
- Dynamic VaR / ES evaluation

The final volatility-model analysis identifies different winners depending on the evaluation criterion. Student-t EGARCH provides the best in-sample AIC, while Student-t GJR-GARCH provides the best out-of-sample QLIKE.

### 04 - LSTM Forecasting
- Leakage-aware chronological sequence construction
- Train-only scaling
- Stacked LSTM architecture
- Validation and test evaluation
- Hyperparameter/architecture experiments
- Prediction diagnostics
- Directional accuracy
- VIX-regime analysis
- Zero-return benchmark comparison

The final LSTM model shows limited out-of-sample explanatory power for daily SPY returns.

### 05 - Transformer Forecasting
- Transformer sequence construction
- Positional encoding
- Transformer encoder architecture
- Training and validation
- Architecture experiments
- Test prediction
- Residual diagnostics
- Directional analysis
- LSTM vs Transformer comparison

The final Transformer provides a small improvement over the zero-return benchmark in the recorded prediction metrics, but the predictive signal remains weak.

### 06 - Statistical Comparison of Deep-Learning Models
- Common test-period alignment
- LSTM vs Transformer error comparison
- Paired error analysis
- Paired t-test
- Wilcoxon signed-rank test
- Effect-size analysis
- Bootstrap confidence intervals
- Final model-selection analysis

### 07 - Economic Trading Evaluation
Forecasts are translated into trading signals and evaluated economically rather than only statistically.

Includes:
- Long-only strategy
- Long-short strategy
- Buy & Hold benchmark
- Transaction-cost sensitivity
- Cumulative wealth
- Drawdown
- Sharpe ratio
- VIX-regime performance
- Statistical comparison of trading strategies

One important result is that predictive improvement does not automatically translate into superior trading performance.

### 08 - Derivative Pricing
- Black-Scholes option pricing
- Greeks
- Strike/maturity/underlying-price sensitivity
- Scenario analysis
- Monte Carlo option pricing
- Monte Carlo convergence
- Sensitivity analysis
- Confidence-interval validation
- Monte Carlo vs Black-Scholes comparison
- Put-call parity validation

The final Monte Carlo experiment uses 250,000 simulations and validates the simulated call and put prices against Black-Scholes reference values.

### 09 - Portfolio Optimization & Reinforcement Learning
Classical portfolio strategies:
- SPY Buy & Hold
- Equal Weight
- Maximum Sharpe
- Minimum Volatility

Portfolio analysis includes:
- Mean-variance optimization
- Efficient frontier
- Walk-forward evaluation
- Actual turnover measurement
- Transaction-cost adjustment
- Gross vs net performance
- Portfolio validation

The section then introduces a custom portfolio environment and a **PPO reinforcement-learning agent**, followed by:
- Environment validation
- PPO training
- Training-period evaluation
- Strict out-of-sample evaluation
- PPO vs classical baselines
- Generalization analysis
- Final validation

---

# Data

The main asset universe contains:

| Ticker | Exposure |
|---|---|
| SPY | U.S. large-cap equities |
| QQQ | Nasdaq-100 |
| IWM | U.S. small-cap equities |
| TLT | Long-term U.S. Treasuries |
| GLD | Gold |
| USO | Crude oil |
| EFA | Developed international equities |
| EEM | Emerging-market equities |

Additional market information includes **VIX** and engineered technical/market features.

The feature-engineering dataset contains **4,168 observations and 87 columns** before the modeling splits.

The predictive-model split is chronological:

| Split | Observations | Period |
|---|---:|---|
| Train | 2,739 | 2011-01-04 → 2021-11-19 |
| Validation | 587 | 2021-11-22 → 2024-03-25 |
| Test | 588 | 2024-03-26 → 2026-07-30 |

The notebook explicitly checks chronological ordering and look-ahead/data leakage.

---

# Project Architecture

```text
                    Financial Market Data
                             │
                             ▼
                  Data Cleaning & Alignment
                             │
                             ▼
                  Exploratory Data Analysis
                             │
                             ▼
                     Feature Engineering
                             │
          ┌──────────────────┼──────────────────┐
          ▼                  ▼                  ▼
     Classical ML       Volatility/Risk     Deep Learning
          │                  │              ┌────┴────┐
          │                  │              ▼         ▼
  RF / Logistic /      GARCH Family       LSTM   Transformer
      XGBoost           VaR / ES
          │                  │                  │
          └──────────────────┼──────────────────┘
                             ▼
                  Statistical Comparison
                             │
                             ▼
                    Economic Trading Tests
                             │
                             ▼
                Black-Scholes / Monte Carlo
                             │
                             ▼
                  Portfolio Optimization
                             │
                  ┌──────────┴──────────┐
                  ▼                     ▼
          Classical Portfolios         PPO
                  │                     │
                  └──────────┬──────────┘
                             ▼
                  Strict Out-of-Sample
                       Comparison
                             │
                             ▼
                   Final Interpretation
```

---

# Key Portfolio Results

The corrected out-of-sample portfolio experiment compares five strategies.

| Strategy | Total Return | Annualized Return | Annualized Volatility | Sharpe | Max Drawdown |
|---|---:|---:|---:|---:|---:|
| **SPY Buy & Hold** | 86.76% | **20.77%** | 14.99% | **1.0522** | -18.76% |
| Equal Weight | 71.55% | 17.71% | 12.16% | 1.0453 | -13.39% |
| Maximum Sharpe | 72.18% | 17.84% | 15.49% | 0.8291 | -16.97% |
| Minimum Volatility | 35.56% | 9.63% | **10.00%** | 0.4629 | **-11.16%** |
| **PPO** | -41.50% | -14.96% | 16.84% | **-1.1847** | **-51.56%** |

Transaction costs are included for the actively rebalanced strategies.

### Portfolio winners

- **Highest Sharpe:** SPY Buy & Hold — 1.0522
- **Highest annualized return:** SPY Buy & Hold — 20.77%
- **Lowest volatility:** Minimum Volatility — 10.00%
- **Lowest maximum drawdown:** Minimum Volatility — -11.16%

The PPO agent did not outperform the classical baselines in the final out-of-sample experiment.

---

# PPO Generalization Result

One of the most important experiments in the project compares PPO training performance with previously unseen data.

During training:

- Annualized return: **26.65%**
- Sharpe ratio: **1.2126**

Out of sample:

- Annualized return: **-14.96%**
- Sharpe ratio: **-1.1847**
- Maximum drawdown: **-51.56%**
- Mean turnover: **1.4375**

This represents a substantial deterioration when the learned policy is exposed to unseen market observations.

The result supports the project's central research question:

> **Greater model complexity does not necessarily produce better out-of-sample investment performance.**

This is particularly important in financial machine learning because a model can learn patterns that are useful in the training environment but fail to generalize to future market conditions.

---

# Deep-Learning Findings

The notebook records limited predictive explanatory power for daily SPY returns.

The final consolidated comparison reports approximately:

| Model | MAE | RMSE | R² | Correlation | Directional Accuracy |
|---|---:|---:|---:|---:|---:|
| Zero Return | 0.006786 | 0.010204 | -0.003473 | — | — |
| Final Stacked LSTM | 0.006723 | 0.010186 | 0.000137 | 0.0218 | 57.02% |
| Final Transformer | **0.006714** | **0.010185** | 0.000224 | 0.0569 | 57.02% |

The Transformer achieves the lowest MAE and RMSE in the consolidated predictive comparison, while the LSTM and Transformer both show very limited explanatory power.

This reinforces an important principle:

**Better prediction metrics do not automatically imply better trading performance.**

---

# Volatility & Risk Findings

The GARCH-family analysis compares:

- Student-t GARCH(1,1)
- Student-t EGARCH(1,1)
- Student-t GJR-GARCH(1,1)

Recorded model-selection results include:

| Criterion | Selected Model |
|---|---|
| Best in-sample AIC | Student-t EGARCH(1,1) |
| Best out-of-sample QLIKE | Student-t GJR-GARCH(1,1) |
| Best out-of-sample MSE | Student-t EGARCH(1,1) |
| Best out-of-sample MAE | Student-t GARCH(1,1) |

The risk section also evaluates VaR and Expected Shortfall across VIX regimes.

The final 95% VaR violation rate is approximately **5.64%**, compared with the expected 5%, while the 99% violation rate is approximately **1.80%**, compared with the expected 1%.

---

# Derivative Pricing Validation

The Black-Scholes and Monte Carlo section provides an independent quantitative-finance component.

Using 250,000 Monte Carlo simulations:

| Option | Black-Scholes | Monte Carlo | Absolute Error |
|---|---:|---:|---:|
| Call | $70.1043 | $70.1507 | 0.0661% |
| Put | $33.6712 | $33.6691 | 0.0064% |

Both Black-Scholes prices fall inside the corresponding Monte Carlo 95% confidence intervals.

The notebook also performs a Monte Carlo put-call parity consistency check.

---

# Transaction Costs

Transaction costs are explicitly incorporated into the portfolio analysis.

The project measures:

- Portfolio turnover
- Rebalancing turnover
- Transaction cost
- Gross return
- Net return
- Gross Sharpe
- Net Sharpe

This is important because an allocation strategy with high theoretical returns can become unattractive after realistic trading costs.

The PPO experiment demonstrates this particularly clearly because the learned policy exhibits substantially higher turnover than the classical portfolio strategies.

---

# Validation Philosophy

The project contains explicit validation checks throughout the notebook.

Examples include:

- Chronological train/validation/test splitting
- Look-ahead bias checks
- Train-only scaling
- Sequence-date validation
- Portfolio weight constraints
- Weight-sum validation
- Non-negative allocation checks
- Test-period alignment
- NaN/infinite-value checks
- Positive portfolio-value checks
- Non-negative turnover
- Non-negative transaction costs
- VaR coverage checks
- Monte Carlo confidence-interval checks
- Put-call parity checks
- PPO out-of-sample length validation

The final PPO portfolio validation status is **PASS**.

---

# Technologies

The notebook uses:

- Python
- NumPy
- Pandas
- Matplotlib
- SciPy
- scikit-learn
- XGBoost
- statsmodels
- ARCH
- TensorFlow / Keras
- SHAP
- Gymnasium
- Stable-Baselines3
- PPO reinforcement learning

---

# Repository Structure

```text
FinSight-ML-Finance/
│
├── README.md
├── requirements.txt
│
├── FinSight_ML_Finance.ipynb
│
├── master_market_dataset_common_etf_dates.csv
├── VIX_History.csv
│
├── spy_us_d (1).csv
├── qqq_us_d (1).csv
├── iwm_us_d.csv
├── tlt_us_d.csv
├── gld_us_d.csv
├── uso_us_d.csv
├── efa_us_d.csv
└── eem_us_d.csv
```

---

# Reproducibility

Clone the repository:

```bash
git clone https://github.com/paldip0433/FinSight-ML-Finance.git
cd FinSight-ML-Finance
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Open:

```text
FinSight_ML_Finance.ipynb
```

The notebook was developed primarily in a Google Colab-style environment. The notebook's data directory may therefore need to be adjusted if it is run locally.

---

# Limitations

This is an academic/research project and **not financial advice**.

Important limitations include:

1. Financial relationships are non-stationary.
2. The asset universe is limited.
3. Transaction costs are simplified relative to real execution.
4. PPO results depend on training configuration and random initialization.
5. The PPO experiment currently uses a single main out-of-sample evaluation period.
6. Market impact, bid-ask spreads and slippage are not fully modeled.
7. Historical performance does not guarantee future performance.
8. Deep-learning return forecasts show limited explanatory power for daily SPY returns.

---

# Future Work

Potential extensions include:

- Multiple rolling PPO out-of-sample periods
- Multiple PPO random seeds
- SAC / TD3 / A2C comparisons
- More realistic execution costs
- Turnover and maximum-weight constraints
- Regime-aware reinforcement learning
- Integration of forecasting models into portfolio allocation
- Larger asset universes
- Bootstrap and statistical significance testing
- Additional historical market regimes
- More sophisticated risk-aware reward functions

---

# Final Conclusion

FinSight demonstrates a complete research workflow for financial machine learning:

**data → forecasting → volatility/risk modeling → derivative pricing → trading → portfolio optimization → reinforcement learning → out-of-sample validation.**

The most important conclusion is not that one particular model is universally superior.

Instead:

> **Financial machine learning must be judged by robust out-of-sample economic performance, not by model complexity or in-sample performance alone.**

The PPO experiment provides a particularly clear example: despite strong training-period performance, the policy deteriorated substantially on unseen data, while simple classical strategies remained profitable.

This makes **chronological validation, realistic transaction-cost modeling, risk analysis, and benchmark comparison** central components of the FinSight framework.

---

## Author

**Dipendu Pal**

FinSight — Machine Learning, Risk Modeling & Portfolio Optimization
