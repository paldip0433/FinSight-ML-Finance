"""FinSight experiment: 09_portfolio_rl.
Exported from the executed research notebook.
Requires the original sequential experiment context.
"""


# Notebook cell 634
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 80)
print("09.1 -- PORTFOLIO DATA SETUP AND BASELINE PORTFOLIOS")
print("=" * 80)

# ==============================================================================
# 1. ASSET UNIVERSE
# ==============================================================================

assets = [
    "SPY",
    "QQQ",
    "IWM",
    "TLT",
    "GLD",
    "USO",
    "EFA",
    "EEM"
]

print("\nAsset universe:")
print(assets)

# ==============================================================================
# 2. IDENTIFY PRICE COLUMNS
# ==============================================================================

price_columns = {}

for asset in assets:

    candidates = [
        f"{asset}_Price",
        f"{asset}_close",
        f"{asset}_Close",
        asset
    ]

    found = None


    if 'prices' in globals() and isinstance(globals()['prices'], pd.DataFrame):
        for col in candidates:
            if col in globals()['prices'].columns:
                found = col
                break
    else:

        for col in candidates:
            if col in globals().get('df', pd.DataFrame()).columns:
                found = col
                break

    if found is not None:
        price_columns[asset] = found

print("\nPrice columns detected:")
for asset, col in price_columns.items():
    print(f"{asset}: {col}")

# ==============================================================================
# 3. CONSTRUCT PRICE DATA
# ==============================================================================


if 'prices' in globals() and isinstance(globals()['prices'], pd.DataFrame):

    valid_price_keys = [asset for asset in assets if asset in price_columns]
    if valid_price_keys:
        portfolio_prices = globals()['prices'][valid_price_keys].copy()
    else:
        raise ValueError("No valid price columns found in the 'prices' DataFrame for the given assets.")
else:
    raise NameError("The 'prices' DataFrame from section 01.5 was not found. Please ensure previous sections are run.")

portfolio_prices = portfolio_prices.sort_index()


portfolio_prices = portfolio_prices.dropna(how="all")

print("\nPortfolio price observations:", len(portfolio_prices))

print("\nFirst observations:")
print(portfolio_prices.head())

# ==============================================================================
# 4. DAILY RETURNS
# ==============================================================================

portfolio_returns = portfolio_prices.pct_change()

portfolio_returns = portfolio_returns.replace(
    [np.inf, -np.inf],
    np.nan
)

portfolio_returns = portfolio_returns.dropna(how="all")

print("\nDaily return observations:", len(portfolio_returns))

print("\nReturn summary:")
print(portfolio_returns.describe())

# ==============================================================================
# 5. ANNUALIZED RETURN AND COVARIANCE
# ==============================================================================

TRADING_DAYS = 252

annualized_mean_returns = portfolio_returns.mean() * TRADING_DAYS

annualized_covariance = (
    portfolio_returns.cov() * TRADING_DAYS
)

annualized_volatility = np.sqrt(
    np.diag(annualized_covariance)
)

annualized_volatility = pd.Series(
    annualized_volatility,
    index=portfolio_returns.columns
)

# ==============================================================================
# 6. ASSET STATISTICS
# ==============================================================================

asset_statistics = pd.DataFrame({
    "Annualized_Return": annualized_mean_returns,
    "Annualized_Volatility": annualized_volatility
})

print("\n" + "=" * 80)
print("ASSET-LEVEL RISK AND RETURN")
print("=" * 80)

print(asset_statistics)

# ==============================================================================
# 7. CORRELATION MATRIX
# ==============================================================================

correlation_matrix = portfolio_returns.corr()

print("\n" + "=" * 80)
print("ASSET RETURN CORRELATION MATRIX")
print("=" * 80)

print(correlation_matrix.round(4))

# ==============================================================================
# 8. BASELINE PORTFOLIOS
# ==============================================================================

n_assets = len(portfolio_returns.columns)

# Equal-weight portfolio
equal_weights = np.ones(n_assets) / n_assets

# SPY-only portfolio
spy_weights = np.zeros(n_assets)
spy_index = list(portfolio_returns.columns).index("SPY")
spy_weights[spy_index] = 1.0

# ==============================================================================
# 9. PORTFOLIO PERFORMANCE FUNCTION
# ==============================================================================

def portfolio_performance(weights, returns, covariance):

    expected_return = np.dot(
        weights,
        returns
    )

    volatility = np.sqrt(
        np.dot(
            weights.T,
            np.dot(covariance, weights)
        )
    )

    sharpe = (
        expected_return / volatility
        if volatility > 0
        else np.nan
    )

    return expected_return, volatility, sharpe


# ==============================================================================
# 10. EQUAL-WEIGHT PERFORMANCE
# ==============================================================================

equal_return, equal_vol, equal_sharpe = portfolio_performance(
    equal_weights,
    annualized_mean_returns.values,
    annualized_covariance.values
)

# ==============================================================================
# 11. SPY PERFORMANCE
# ==============================================================================

spy_return, spy_vol, spy_sharpe = portfolio_performance(
    spy_weights,
    annualized_mean_returns.values,
    annualized_covariance.values
)

# ==============================================================================
# 12. BASELINE COMPARISON
# ==============================================================================

baseline_portfolios = pd.DataFrame({
    "Portfolio": [
        "SPY Buy & Hold",
        "Equal Weight"
    ],
    "Annualized_Return": [
        spy_return,
        equal_return
    ],
    "Annualized_Volatility": [
        spy_vol,
        equal_vol
    ],
    "Sharpe_Ratio": [
        spy_sharpe,
        equal_sharpe
    ]
})

print("\n" + "=" * 80)
print("BASELINE PORTFOLIO PERFORMANCE")
print("=" * 80)

print(baseline_portfolios)

# ==============================================================================
# 13. WEIGHT TABLE
# ==============================================================================

weight_table = pd.DataFrame(
    {
        "SPY": spy_weights,
        "Equal_Weight": equal_weights
    },
    index=portfolio_returns.columns
)

print("\n" + "=" * 80)
print("BASELINE PORTFOLIO WEIGHTS")
print("=" * 80)

print(weight_table)

# ==============================================================================
# 14. SAVE RESULTS
# ==============================================================================

asset_statistics.to_csv(
    "09_1_asset_statistics.csv"
)

correlation_matrix.to_csv(
    "09_1_asset_correlation_matrix.csv"
)

baseline_portfolios.to_csv(
    "09_1_baseline_portfolios.csv",
    index=False
)

weight_table.to_csv(
    "09_1_baseline_portfolio_weights.csv"
)

print("\nSaved:")
print("09_1_asset_statistics.csv")
print("09_1_asset_correlation_matrix.csv")
print("09_1_baseline_portfolios.csv")
print("09_1_baseline_portfolio_weights.csv")

# ==============================================================================
# 15. CORRELATION HEATMAP
# ==============================================================================

plt.figure(figsize=(10, 7))

plt.imshow(
    correlation_matrix,
    aspect="auto"
)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns,
    rotation=45
)

plt.yticks(
    range(len(correlation_matrix.index)),
    correlation_matrix.index
)

plt.title("Asset Return Correlation Matrix")
plt.tight_layout()

plt.savefig(
    "09_1_asset_correlation_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nSaved:")
print("09_1_asset_correlation_matrix.png")

print("\n" + "=" * 80)
print("09.1 COMPLETE")
print("=" * 80)


# Notebook cell 635
# ================================================================================
# 09.2 -- MEAN-VARIANCE PORTFOLIO OPTIMIZATION
# ================================================================================

import numpy as np
import pandas as pd
from scipy.optimize import minimize

print("=" * 80)
print("09.2 -- MEAN-VARIANCE PORTFOLIO OPTIMIZATION")
print("=" * 80)

# ==============================================================================
# 1. INPUTS
# ==============================================================================

assets = portfolio_returns.columns.tolist()
n_assets = len(assets)

mu = annualized_mean_returns.values
cov_matrix = annualized_covariance.values

risk_free_rate = 0.05

print("\nAssets:")
print(assets)

print("\nRisk-free rate:", f"{risk_free_rate:.2%}")

# ==============================================================================
# 2. PORTFOLIO FUNCTIONS
# ==============================================================================

def portfolio_return(weights):
    return np.dot(weights, mu)


def portfolio_volatility(weights):
    return np.sqrt(
        np.dot(
            weights.T,
            np.dot(cov_matrix, weights)
        )
    )


def portfolio_sharpe(weights):
    vol = portfolio_volatility(weights)

    if vol <= 0:
        return -999

    return (
        portfolio_return(weights) - risk_free_rate
    ) / vol


# ==============================================================================
# 3. CONSTRAINTS
# ==============================================================================

constraints = [
    {
        "type": "eq",
        "fun": lambda w: np.sum(w) - 1
    }
]

bounds = [
    (0.0, 1.0)
    for _ in range(n_assets)
]

initial_weights = np.ones(n_assets) / n_assets

# ==============================================================================
# 4. MAXIMUM-SHARPE OPTIMIZATION
# ==============================================================================

result_sharpe = minimize(
    lambda w: -portfolio_sharpe(w),
    initial_weights,
    method="SLSQP",
    bounds=bounds,
    constraints=constraints,
    options={
        "maxiter": 2000,
        "ftol": 1e-12
    }
)

if not result_sharpe.success:
    print("\nWARNING:")
    print(result_sharpe.message)

optimal_sharpe_weights = result_sharpe.x

# ==============================================================================
# 5. MINIMUM-VOLATILITY OPTIMIZATION
# ==============================================================================

result_minvol = minimize(
    portfolio_volatility,
    initial_weights,
    method="SLSQP",
    bounds=bounds,
    constraints=constraints,
    options={
        "maxiter": 2000,
        "ftol": 1e-12
    }
)

if not result_minvol.success:
    print("\nWARNING:")
    print(result_minvol.message)

minimum_volatility_weights = result_minvol.x

# ==============================================================================
# 6. CALCULATE PERFORMANCE
# ==============================================================================

max_sharpe_return = portfolio_return(
    optimal_sharpe_weights
)

max_sharpe_volatility = portfolio_volatility(
    optimal_sharpe_weights
)

max_sharpe_ratio = portfolio_sharpe(
    optimal_sharpe_weights
)

minvol_return = portfolio_return(
    minimum_volatility_weights
)

minvol_volatility = portfolio_volatility(
    minimum_volatility_weights
)

minvol_sharpe = (
    (minvol_return - risk_free_rate)
    / minvol_volatility
)

# ==============================================================================
# 7. WEIGHT TABLE
# ==============================================================================

optimization_weights = pd.DataFrame({
    "Asset": assets,
    "Maximum_Sharpe_Weight": optimal_sharpe_weights,
    "Minimum_Volatility_Weight": minimum_volatility_weights
})

print("\n" + "=" * 80)
print("OPTIMIZED PORTFOLIO WEIGHTS")
print("=" * 80)

print(
    optimization_weights.to_string(
        index=False,
        formatters={
            "Maximum_Sharpe_Weight": "{:.4f}".format,
            "Minimum_Volatility_Weight": "{:.4f}".format
        }
    )
)

# ==============================================================================
# 8. PORTFOLIO PERFORMANCE
# ==============================================================================

optimized_portfolios = pd.DataFrame({
    "Portfolio": [
        "SPY Buy & Hold",
        "Equal Weight",
        "Maximum Sharpe",
        "Minimum Volatility"
    ],
    "Annualized_Return": [
        spy_return,
        equal_return,
        max_sharpe_return,
        minvol_return
    ],
    "Annualized_Volatility": [
        spy_vol,
        equal_vol,
        max_sharpe_volatility,
        minvol_volatility
    ],
    "Sharpe_Ratio": [
        spy_sharpe,
        equal_sharpe,
        max_sharpe_ratio,
        minvol_sharpe
    ]
})

print("\n" + "=" * 80)
print("OPTIMIZED PORTFOLIO PERFORMANCE")
print("=" * 80)

print(
    optimized_portfolios.to_string(
        index=False,
        formatters={
            "Annualized_Return": "{:.6f}".format,
            "Annualized_Volatility": "{:.6f}".format,
            "Sharpe_Ratio": "{:.6f}".format
        }
    )
)

# ==============================================================================
# 9. VALIDATION
# ==============================================================================

print("\n" + "=" * 80)
print("OPTIMIZATION VALIDATION")
print("=" * 80)

print(
    "Maximum-Sharpe weights sum:",
    f"{optimal_sharpe_weights.sum():.10f}"
)

print(
    "Minimum-volatility weights sum:",
    f"{minimum_volatility_weights.sum():.10f}"
)

print(
    "Maximum-Sharpe minimum weight:",
    f"{optimal_sharpe_weights.min():.10f}"
)

print(
    "Minimum-volatility minimum weight:",
    f"{minimum_volatility_weights.min():.10f}"
)

# ==============================================================================
# 10. SAVE RESULTS
# ==============================================================================

optimization_weights.to_csv(
    "09_2_optimized_portfolio_weights.csv",
    index=False
)

optimized_portfolios.to_csv(
    "09_2_optimized_portfolio_performance.csv",
    index=False
)

print("\nSaved:")
print("09_2_optimized_portfolio_weights.csv")
print("09_2_optimized_portfolio_performance.csv")

print("\n" + "=" * 80)
print("09.2 COMPLETE")
print("=" * 80)


# Notebook cell 636
# ================================================================================
# 09.3 -- EFFICIENT FRONTIER AND PORTFOLIO RISK–RETURN ANALYSIS
# ================================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 80)
print("09.3 -- EFFICIENT FRONTIER AND PORTFOLIO RISK–RETURN ANALYSIS")
print("=" * 80)

# ==============================================================================
# 1. GENERATE RANDOM LONG-ONLY PORTFOLIOS
# ==============================================================================

np.random.seed(42)

n_random_portfolios = 10000

random_weights = np.random.dirichlet(
    np.ones(n_assets),
    size=n_random_portfolios
)

random_returns = np.zeros(n_random_portfolios)
random_volatilities = np.zeros(n_random_portfolios)
random_sharpes = np.zeros(n_random_portfolios)

for i in range(n_random_portfolios):

    w = random_weights[i]

    random_returns[i] = portfolio_return(w)

    random_volatilities[i] = portfolio_volatility(w)

    random_sharpes[i] = portfolio_sharpe(w)


# ==============================================================================
# 2. RANDOM PORTFOLIO SUMMARY
# ==============================================================================

random_portfolios = pd.DataFrame({
    "Return": random_returns,
    "Volatility": random_volatilities,
    "Sharpe": random_sharpes
})

print("\n" + "=" * 80)
print("RANDOM PORTFOLIO ANALYSIS")
print("=" * 80)

print("Number of random portfolios:", n_random_portfolios)

print(
    "Maximum random Sharpe:",
    f"{random_portfolios['Sharpe'].max():.6f}"
)

print(
    "Minimum random volatility:",
    f"{random_portfolios['Volatility'].min():.6f}"
)


# ==============================================================================
# 3. IDENTIFY BEST RANDOM PORTFOLIOS
# ==============================================================================

best_random_sharpe_idx = random_portfolios["Sharpe"].idxmax()

best_random_sharpe = random_portfolios.loc[
    best_random_sharpe_idx
]

best_random_minvol_idx = random_portfolios[
    "Volatility"
].idxmin()

best_random_minvol = random_portfolios.loc[
    best_random_minvol_idx
]

print("\nBest random portfolio by Sharpe:")
print(
    best_random_sharpe.to_string()
)

print("\nBest random portfolio by minimum volatility:")
print(
    best_random_minvol.to_string()
)


# ==============================================================================
# 4. SELECT THE BEST RANDOM PORTFOLIO RETURN
# ==============================================================================

max_return_idx = random_portfolios["Return"].idxmax()

max_return_random = random_portfolios.loc[
    max_return_idx
]

print("\nHighest-return random portfolio:")
print(
    max_return_random.to_string()
)


# ==============================================================================
# 5. COMPARISON PORTFOLIOS
# ==============================================================================

comparison_portfolios = pd.DataFrame({
    "Portfolio": [
        "SPY Buy & Hold",
        "Equal Weight",
        "Maximum Sharpe",
        "Minimum Volatility"
    ],
    "Return": [
        spy_return,
        equal_return,
        max_sharpe_return,
        minvol_return
    ],
    "Volatility": [
        spy_vol,
        equal_vol,
        max_sharpe_volatility,
        minvol_volatility
    ],
    "Sharpe": [
        spy_sharpe,
        equal_sharpe,
        max_sharpe_ratio,
        minvol_sharpe
    ]
})

print("\n" + "=" * 80)
print("KEY PORTFOLIO COMPARISON")
print("=" * 80)

print(
    comparison_portfolios.to_string(
        index=False,
        formatters={
            "Return": "{:.6f}".format,
            "Volatility": "{:.6f}".format,
            "Sharpe": "{:.6f}".format
        }
    )
)


# ==============================================================================
# 6. EFFICIENT FRONTIER APPROXIMATION
# ==============================================================================

# Divide the return range into bins and retain the
# lowest-volatility portfolio in each return region.

return_bins = np.linspace(
    random_returns.min(),
    random_returns.max(),
    100
)

frontier_points = []

for j in range(len(return_bins) - 1):

    mask = (
        (random_returns >= return_bins[j]) &
        (random_returns < return_bins[j + 1])
    )

    if mask.sum() > 0:

        candidate_indices = np.where(mask)[0]

        best_idx = candidate_indices[
            np.argmin(random_volatilities[candidate_indices])
        ]

        frontier_points.append({
            "Return": random_returns[best_idx],
            "Volatility": random_volatilities[best_idx]
        })

frontier_df = pd.DataFrame(frontier_points)

frontier_df = frontier_df.sort_values(
    "Return"
).reset_index(drop=True)


# ==============================================================================
# 7. EFFICIENT FRONTIER PLOT
# ==============================================================================

plt.figure(figsize=(12, 8))

scatter = plt.scatter(
    random_volatilities,
    random_returns,
    c=random_sharpes,
    cmap="viridis",
    s=8,
    alpha=0.35
)

plt.colorbar(
    scatter,
    label="Sharpe Ratio"
)

plt.plot(
    frontier_df["Volatility"],
    frontier_df["Return"],
    linewidth=3,
    label="Approximate Efficient Frontier"
)

# Key portfolios
plt.scatter(
    spy_vol,
    spy_return,
    s=120,
    marker="*",
    label="SPY Buy & Hold"
)

plt.scatter(
    equal_vol,
    equal_return,
    s=120,
    marker="D",
    label="Equal Weight"
)

plt.scatter(
    max_sharpe_volatility,
    max_sharpe_return,
    s=150,
    marker="X",
    label="Maximum Sharpe"
)

plt.scatter(
    minvol_volatility,
    minvol_return,
    s=150,
    marker="P",
    label="Minimum Volatility"
)

plt.xlabel("Annualized Volatility")
plt.ylabel("Annualized Return")

plt.title(
    "Portfolio Risk-Return Space and Approximate Efficient Frontier"
)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "09_3_efficient_frontier.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==============================================================================
# 8. SHARPE RATIO COMPARISON
# ==============================================================================

plt.figure(figsize=(10, 6))

plt.bar(
    comparison_portfolios["Portfolio"],
    comparison_portfolios["Sharpe"]
)

plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)

plt.ylabel("Sharpe Ratio")

plt.xlabel("Portfolio")

plt.title(
    "Sharpe Ratio Comparison Across Portfolio Strategies"
)

plt.xticks(
    rotation=20,
    ha="right"
)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "09_3_sharpe_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==============================================================================
# 9. SAVE RESULTS
# ==============================================================================

random_portfolios.to_csv(
    "09_3_random_portfolios.csv",
    index=False
)

frontier_df.to_csv(
    "09_3_efficient_frontier.csv",
    index=False
)

comparison_portfolios.to_csv(
    "09_3_portfolio_comparison.csv",
    index=False
)

print("\n" + "=" * 80)
print("09.3 COMPLETE")
print("=" * 80)

print("\nSaved:")
print("09_3_random_portfolios.csv")
print("09_3_efficient_frontier.csv")
print("09_3_portfolio_comparison.csv")
print("09_3_efficient_frontier.png")
print("09_3_sharpe_comparison.png")


# Notebook cell 637
# =============================================================================
# 09.4 -- OUT-OF-SAMPLE PORTFOLIO BACKTESTING
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

print("=" * 80)
print("09.4 -- OUT-OF-SAMPLE PORTFOLIO BACKTESTING")
print("=" * 80)

# -------------------------------------------------------------------------
# 1. ASSET UNIVERSE
# -------------------------------------------------------------------------

assets = ['SPY', 'QQQ', 'IWM', 'TLT', 'GLD', 'USO', 'EFA', 'EEM']

print("\nAssets:")
print(assets)

# -------------------------------------------------------------------------
# 2. IDENTIFY DAILY RETURNS
# -------------------------------------------------------------------------


if 'portfolio_prices' in globals() and not globals()['portfolio_prices'].empty:

    portfolio_returns = globals()['portfolio_prices'][assets].pct_change().dropna()
elif 'returns' in globals() and isinstance(globals()['returns'], pd.DataFrame) and not globals()['returns'].empty:
    portfolio_returns = globals()['returns'][assets].copy()
elif 'daily_returns' in globals() and isinstance(globals()['daily_returns'], pd.DataFrame) and not globals()['daily_returns'].empty:
    portfolio_returns = globals()['daily_returns'][assets].copy()
else:

    if 'prices' in globals() and not globals()['prices'].empty:
        price_data = globals()['prices'][assets].copy()
    elif 'df' in globals() and not globals()['df'].empty:
        price_data = globals()['df'][assets].copy()
    else:
        raise NameError(
            "Could not find a price/return dataframe. "
            "Expected 'portfolio_prices', 'returns', 'daily_returns', 'prices', "
            "or 'df'."
        )

    portfolio_returns = price_data.pct_change().dropna()

portfolio_returns = portfolio_returns.dropna()

print("\nReturn observations:", len(portfolio_returns))
print("Date range:")
print("Start:", portfolio_returns.index.min())
print("End  :", portfolio_returns.index.max())

# -------------------------------------------------------------------------
# 3. CHRONOLOGICAL TRAIN / TEST SPLIT
# -------------------------------------------------------------------------

split_ratio = 0.80
split_index = int(len(portfolio_returns) * split_ratio)

train_returns = portfolio_returns.iloc[:split_index].copy()
test_returns = portfolio_returns.iloc[split_index:].copy()

print("\n" + "=" * 80)
print("TRAIN / TEST SPLIT")
print("=" * 80)

print(f"\nTraining observations: {len(train_returns)}")
print(f"Training period: {train_returns.index.min()} → {train_returns.index.max()}")

print(f"\nTesting observations:  {len(test_returns)}")
print(f"Testing period:  {test_returns.index.min()} → {test_returns.index.max()}")

# -------------------------------------------------------------------------
# 4. TRAINING PARAMETERS
# -------------------------------------------------------------------------

TRADING_DAYS = 252
RF = 0.05

mu_train = train_returns.mean() * TRADING_DAYS
cov_train = train_returns.cov() * TRADING_DAYS

n_assets = len(assets)

# -------------------------------------------------------------------------
# 5. PORTFOLIO PERFORMANCE FUNCTION
# -------------------------------------------------------------------------

def portfolio_return(weights, mu):
    return np.dot(weights, mu)


def portfolio_volatility(weights, cov):
    return np.sqrt(np.dot(weights.T, np.dot(cov, weights)))


def portfolio_sharpe(weights, mu, cov, rf=RF):
    vol = portfolio_volatility(weights, cov)

    if vol == 0:
        return -999

    return (portfolio_return(weights, mu) - rf) / vol


# -------------------------------------------------------------------------
# 6. MAXIMUM-SHARPE OPTIMIZATION
# -------------------------------------------------------------------------

initial_weights = np.ones(n_assets) / n_assets

constraints = ({
    'type': 'eq',
    'fun': lambda w: np.sum(w) - 1
})

bounds = [(0, 1) for _ in range(n_assets)]

max_sharpe_result = minimize(
    lambda w: -portfolio_sharpe(w, mu_train, cov_train, RF),
    initial_weights,
    method='SLSQP',
    bounds=bounds,
    constraints=constraints,
    options={'maxiter': 1000, 'ftol': 1e-12}
)

if not max_sharpe_result.success:
    print("\nWARNING: Maximum-Sharpe optimization did not fully converge.")

max_sharpe_weights_oos = max_sharpe_result.x

# -------------------------------------------------------------------------
# 7. MINIMUM-VOLATILITY OPTIMIZATION
# -------------------------------------------------------------------------

min_vol_result = minimize(
    lambda w: portfolio_volatility(w, cov_train),
    initial_weights,
    method='SLSQP',
    bounds=bounds,
    constraints=constraints,
    options={'maxiter': 1000, 'ftol': 1e-12}
)

if not min_vol_result.success:
    print("\nWARNING: Minimum-volatility optimization did not fully converge.")

min_vol_weights_oos = min_vol_result.x

# -------------------------------------------------------------------------
# 8. EQUAL-WEIGHT PORTFOLIO
# -------------------------------------------------------------------------

equal_weights = np.ones(n_assets) / n_assets

# -------------------------------------------------------------------------
# 9. DISPLAY TRAINING WEIGHTS
# -------------------------------------------------------------------------

weights_table = pd.DataFrame({
    'Asset': assets,
    'Maximum_Sharpe': max_sharpe_weights_oos,
    'Minimum_Volatility': min_vol_weights_oos,
    'Equal_Weight': equal_weights
})

print("\n" + "=" * 80)
print("TRAINING-PERIOD OPTIMIZED WEIGHTS")
print("=" * 80)

print(weights_table.to_string(index=False))

# -------------------------------------------------------------------------
# 10. TEST-PERIOD PORTFOLIO RETURNS
# -------------------------------------------------------------------------

test_portfolio_returns = pd.DataFrame(index=test_returns.index)

# Buy & Hold
test_portfolio_returns['SPY_Buy_Hold'] = test_returns['SPY']

# Equal Weight
test_portfolio_returns['Equal_Weight'] = (
    test_returns[assets] @ equal_weights
)

# Maximum Sharpe
test_portfolio_returns['Maximum_Sharpe'] = (
    test_returns[assets] @ max_sharpe_weights_oos
)

# Minimum Volatility
test_portfolio_returns['Minimum_Volatility'] = (
    test_returns[assets] @ min_vol_weights_oos
)

# -------------------------------------------------------------------------
# 11. PERFORMANCE METRICS
# -------------------------------------------------------------------------

def calculate_max_drawdown(returns_series):

    wealth = (1 + returns_series).cumprod()

    running_max = wealth.cummax()

    drawdown = wealth / running_max - 1

    return drawdown.min()


def calculate_metrics(returns_series):

    total_return = (1 + returns_series).prod() - 1

    annualized_return = (
        (1 + total_return)
        ** (TRADING_DAYS / len(returns_series))
        - 1
    )

    annualized_volatility = (
        returns_series.std() * np.sqrt(TRADING_DAYS)
    )

    sharpe = (
        (annualized_return - RF) / annualized_volatility
        if annualized_volatility > 0
        else np.nan
    )

    maximum_drawdown = calculate_max_drawdown(returns_series)

    return {
        'Total_Return': total_return,
        'Annualized_Return': annualized_return,
        'Annualized_Volatility': annualized_volatility,
        'Sharpe_Ratio': sharpe,
        'Maximum_Drawdown': maximum_drawdown
    }


# -------------------------------------------------------------------------
# 12. CALCULATE OUT-OF-SAMPLE RESULTS
# -------------------------------------------------------------------------

oos_results = []

for strategy in test_portfolio_returns.columns:

    metrics = calculate_metrics(
        test_portfolio_returns[strategy]
    )

    metrics['Portfolio'] = strategy

    oos_results.append(metrics)

oos_results = pd.DataFrame(oos_results)

oos_results = oos_results[
    [
        'Portfolio',
        'Total_Return',
        'Annualized_Return',
        'Annualized_Volatility',
        'Sharpe_Ratio',
        'Maximum_Drawdown'
    ]
]

print("\n" + "=" * 80)
print("OUT-OF-SAMPLE TEST PERFORMANCE")
print("=" * 80)

print(
    oos_results.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

# -------------------------------------------------------------------------
# 13. FIND BEST OUT-OF-SAMPLE PORTFOLIO
# -------------------------------------------------------------------------

best_oos_sharpe = oos_results.loc[
    oos_results['Sharpe_Ratio'].idxmax()
]

best_oos_return = oos_results.loc[
    oos_results['Annualized_Return'].idxmax()
]

print("\n" + "=" * 80)
print("OUT-OF-SAMPLE WINNERS")
print("=" * 80)

print("\nBest portfolio by Sharpe ratio:")
print("Portfolio:", best_oos_sharpe['Portfolio'])
print("Sharpe:", f"{best_oos_sharpe['Sharpe_Ratio']:.6f}")

print("\nBest portfolio by annualized return:")
print("Portfolio:", best_oos_return['Portfolio'])
print("Annualized return:",
      f"{best_oos_return['Annualized_Return']:.6f}")

# -------------------------------------------------------------------------
# 14. CUMULATIVE PERFORMANCE
# -------------------------------------------------------------------------

cumulative_returns = (
    1 + test_portfolio_returns
).cumprod()

plt.figure(figsize=(13, 7))

for column in cumulative_returns.columns:
    plt.plot(
        cumulative_returns.index,
        cumulative_returns[column],
        label=column
    )

plt.title(
    "Out-of-Sample Portfolio Performance"
)

plt.xlabel("Date")
plt.ylabel("Growth of $1")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "09_4_out_of_sample_cumulative_performance.png",
    dpi=200,
    bbox_inches='tight'
)

plt.show()

# -------------------------------------------------------------------------
# 15. OUT-OF-SAMPLE SHARPE COMPARISON
# -------------------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.bar(
    oos_results['Portfolio'],
    oos_results['Sharpe_Ratio']
)

plt.axhline(
    0,
    linestyle='--',
    linewidth=1
)

plt.title(
    "Out-of-Sample Sharpe Ratio Comparison"
)

plt.xlabel("Portfolio")
plt.ylabel("Sharpe Ratio")

plt.xticks(rotation=20)

plt.grid(
    axis='y',
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "09_4_out_of_sample_sharpe_comparison.png",
    dpi=200,
    bbox_inches='tight'
)

plt.show()

# -------------------------------------------------------------------------
# 16. VALIDATION CHECKS
# -------------------------------------------------------------------------

print("\n" + "=" * 80)
print("OUT-OF-SAMPLE VALIDATION")
print("=" * 80)

print(
    "\nMaximum-Sharpe weight sum:",
    f"{max_sharpe_weights_oos.sum():.10f}"
)

print(
    "Minimum-Volatility weight sum:",
    f"{min_vol_weights_oos.sum():.10f}"
)

print(
    "Maximum-Sharpe minimum weight:",
    f"{max_sharpe_weights_oos.min():.10f}"
)

print(
    "Minimum-Volatility minimum weight:",
    f"{min_vol_weights_oos.min():.10f}"
)

# -------------------------------------------------------------------------
# 17. SAVE RESULTS
# -------------------------------------------------------------------------

oos_results.to_csv(
    "09_4_out_of_sample_portfolio_results.csv",
    index=False
)

weights_table.to_csv(
    "09_4_out_of_sample_portfolio_weights.csv",
    index=False
)

test_portfolio_returns.to_csv(
    "09_4_out_of_sample_daily_returns.csv"
)

print("\n" + "=" * 80)
print("09.4 COMPLETE")
print("=" * 80)

print("\nSaved:")
print("09_4_out_of_sample_portfolio_results.csv")
print("09_4_out_of_sample_portfolio_weights.csv")
print("09_4_out_of_sample_daily_returns.csv")

print("\nSaved plots:")
print("09_4_out_of_sample_cumulative_performance.png")
print("09_4_out_of_sample_sharpe_comparison.png")

print("\nOut-of-sample portfolio evaluation is complete.")


# Notebook cell 638
# =============================================================================
# 09.5 -- CORRECTED WALK-FORWARD PORTFOLIO ROBUSTNESS ANALYSIS
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

print("=" * 80)
print("09.5 -- CORRECTED WALK-FORWARD PORTFOLIO ROBUSTNESS ANALYSIS")
print("=" * 80)


# =============================================================================
# 1. PARAMETERS
# =============================================================================

TRADING_DAYS = 252
RF = 0.05

TRAIN_DAYS = 756       # approximately 3 years
TEST_DAYS = 126        # approximately 6 months

print("\nWalk-forward settings:")
print(f"Training window : {TRAIN_DAYS} trading days")
print(f"Testing window  : {TEST_DAYS} trading days")
print(f"Risk-free rate  : {RF:.2%}")


# =============================================================================
# 2. INPUT DATA
# =============================================================================

if "portfolio_returns" not in globals():
    raise NameError(
        "portfolio_returns not found. "
        "Run Sections 09.1-09.4 first."
    )

portfolio_returns = (
    portfolio_returns[
        assets
    ]
    .dropna()
    .copy()
)

portfolio_returns = (
    portfolio_returns
    .sort_index()
)


print("\nPortfolio observations:")
print(len(portfolio_returns))

print(
    "Date range:",
    portfolio_returns.index.min(),
    "-->",
    portfolio_returns.index.max()
)


# =============================================================================
# 3. PORTFOLIO FUNCTIONS
# =============================================================================

def wf_portfolio_return(
    weights,
    mean_returns
):

    return np.dot(
        weights,
        mean_returns
    )


def wf_portfolio_volatility(
    weights,
    covariance
):

    variance = np.dot(
        weights.T,
        np.dot(
            covariance,
            weights
        )
    )

    return np.sqrt(
        max(variance, 0)
    )


def wf_sharpe(
    weights,
    mean_returns,
    covariance,
    rf=RF
):

    volatility = (
        wf_portfolio_volatility(
            weights,
            covariance
        )
    )

    if volatility <= 0:
        return -1e10

    return (
        wf_portfolio_return(
            weights,
            mean_returns
        )
        - rf
    ) / volatility


# =============================================================================
# 4. MAXIMUM-SHARPE OPTIMIZATION
# =============================================================================

def optimize_max_sharpe(
    train_data
):

    mu = (
        train_data.mean()
        * TRADING_DAYS
    )

    covariance = (
        train_data.cov()
        * TRADING_DAYS
    )

    n = len(assets)

    initial = (
        np.ones(n)
        / n
    )

    constraints = [
        {
            "type": "eq",
            "fun": lambda w:
                np.sum(w) - 1
        }
    ]

    bounds = [
        (0, 1)
        for _ in range(n)
    ]

    result = minimize(

        lambda w:
            -wf_sharpe(
                w,
                mu,
                covariance,
                RF
            ),

        initial,

        method="SLSQP",

        bounds=bounds,

        constraints=constraints,

        options={
            "maxiter": 1000,
            "ftol": 1e-12
        }
    )

    if not result.success:

        print(
            "Warning: Maximum-Sharpe optimization:",
            result.message
        )

    weights = np.asarray(
        result.x,
        dtype=float
    )

    # Numerical cleanup
    weights = np.maximum(
        weights,
        0
    )

    weights = (
        weights
        / weights.sum()
    )

    return weights


# =============================================================================
# 5. MINIMUM-VOLATILITY OPTIMIZATION
# =============================================================================

def optimize_min_vol(
    train_data
):

    covariance = (
        train_data.cov()
        * TRADING_DAYS
    )

    n = len(assets)

    initial = (
        np.ones(n)
        / n
    )

    constraints = [
        {
            "type": "eq",
            "fun": lambda w:
                np.sum(w) - 1
        }
    ]

    bounds = [
        (0, 1)
        for _ in range(n)
    ]

    result = minimize(

        lambda w:
            wf_portfolio_volatility(
                w,
                covariance
            ),

        initial,

        method="SLSQP",

        bounds=bounds,

        constraints=constraints,

        options={
            "maxiter": 1000,
            "ftol": 1e-12
        }
    )

    if not result.success:

        print(
            "Warning: Minimum-Volatility optimization:",
            result.message
        )

    weights = np.asarray(
        result.x,
        dtype=float
    )

    weights = np.maximum(
        weights,
        0
    )

    weights = (
        weights
        / weights.sum()
    )

    return weights


# =============================================================================
# 6. WALK-FORWARD ENGINE
# =============================================================================
#
# At every rebalance:
#
#       turnover =
#       || target_weights - actual_pre_trade_weights ||_1
#
# The actual pre-trade weights are obtained after allowing the
# portfolio to drift through the previous test period.
#
# =============================================================================

wf_results = []

wf_returns = []

turnover_results = []

weight_results = []


# Initial portfolio before first rebalance:
# equal-weight allocation

equal_initial_weights = (
    np.ones(len(assets))
    / len(assets)
)


previous_actual_weights = {

    "Maximum_Sharpe":
        equal_initial_weights.copy(),

    "Minimum_Volatility":
        equal_initial_weights.copy(),

    "Equal_Weight":
        equal_initial_weights.copy()
}


start = TRAIN_DAYS

window_number = 0


while start < len(portfolio_returns):

    train_start = (
        start - TRAIN_DAYS
    )

    train_end = start

    test_end = min(
        start + TEST_DAYS,
        len(portfolio_returns)
    )


    train_data = (
        portfolio_returns.iloc[
            train_start:train_end
        ]
    )

    test_data = (
        portfolio_returns.iloc[
            start:test_end
        ]
    )


    if len(test_data) == 0:
        break


    window_number += 1


    # -------------------------------------------------------------------------
    # OPTIMIZE USING TRAINING DATA ONLY
    # -------------------------------------------------------------------------

    max_sharpe_weights = (
        optimize_max_sharpe(
            train_data
        )
    )

    min_vol_weights = (
        optimize_min_vol(
            train_data
        )
    )

    equal_weights = (
        np.ones(len(assets))
        / len(assets)
    )


    # -------------------------------------------------------------------------
    # TARGET WEIGHTS
    # -------------------------------------------------------------------------

    target_weights = {

        "Maximum_Sharpe":
            max_sharpe_weights,

        "Minimum_Volatility":
            min_vol_weights,

        "Equal_Weight":
            equal_weights
    }


    # -------------------------------------------------------------------------
    # ACTUAL TURNOVER AT REBALANCE
    # -------------------------------------------------------------------------

    window_turnover = {

        "Window":
            window_number,

        "Test_Start":
            test_data.index.min(),

        "Test_End":
            test_data.index.max()
    }


    for strategy in [
        "Maximum_Sharpe",
        "Minimum_Volatility",
        "Equal_Weight"
    ]:

        target = (
            target_weights[
                strategy
            ]
        )

        pre_trade = (
            previous_actual_weights[
                strategy
            ]
        )

        turnover = np.sum(
            np.abs(
                target
                - pre_trade
            )
        )

        window_turnover[
            f"{strategy}_Turnover"
        ] = turnover

        window_turnover[
            f"{strategy}_Target_Weights"
        ] = target.copy()

        window_turnover[
            f"{strategy}_PreTrade_Weights"
        ] = pre_trade.copy()


    # SPY Buy & Hold has no rebalancing
    window_turnover[
        "SPY_Buy_Hold_Turnover"
    ] = 0.0


    turnover_results.append(
        window_turnover
    )


    # -------------------------------------------------------------------------
    # APPLY TARGET WEIGHTS THROUGH TEST WINDOW
    # -------------------------------------------------------------------------
    #
    # Target weights remain fixed during each 6-month test window.
    #
    # Portfolio weights drift naturally as asset prices move.
    #
    # At the next window, turnover is calculated from these drifted
    # end-of-window weights.
    #
    # -------------------------------------------------------------------------

    period_returns = pd.DataFrame(
        index=test_data.index
    )


    # SPY Buy & Hold
    period_returns[
        "SPY_Buy_Hold"
    ] = test_data["SPY"]


    # Equal Weight
    period_returns[
        "Equal_Weight"
    ] = (
        test_data[
            assets
        ]
        @ equal_weights
    )


    # Maximum Sharpe
    period_returns[
        "Maximum_Sharpe"
    ] = (
        test_data[
            assets
        ]
        @ max_sharpe_weights
    )


    # Minimum Volatility
    period_returns[
        "Minimum_Volatility"
    ] = (
        test_data[
            assets
        ]
        @ min_vol_weights
    )


    # -------------------------------------------------------------------------
    # CALCULATE WINDOW PERFORMANCE
    # -------------------------------------------------------------------------

    for strategy in period_returns.columns:

        r = (
            period_returns[
                strategy
            ]
            .astype(float)
        )

        total_return = (
            (1 + r).prod()
            - 1
        )

        annualized_return = (
            (1 + total_return)
            ** (
                TRADING_DAYS
                / len(r)
            )
            - 1
        )

        annualized_volatility = (
            r.std(ddof=1)
            * np.sqrt(TRADING_DAYS)
        )

        if annualized_volatility > 0:

            sharpe = (
                annualized_return
                - RF
            ) / annualized_volatility

        else:

            sharpe = np.nan


        wealth = (
            1 + r
        ).cumprod()

        running_max = (
            wealth.cummax()
        )

        drawdown = (
            wealth
            / running_max
            - 1
        )

        max_drawdown = (
            drawdown.min()
        )


        wf_results.append({

            "Window":
                window_number,

            "Strategy":
                strategy,

            "Test_Start":
                test_data.index.min(),

            "Test_End":
                test_data.index.max(),

            "Annualized_Return":
                annualized_return,

            "Annualized_Volatility":
                annualized_volatility,

            "Sharpe_Ratio":
                sharpe,

            "Maximum_Drawdown":
                max_drawdown
        })


    # -------------------------------------------------------------------------
    # DRIFT WEIGHTS THROUGH THE TEST WINDOW
    # -------------------------------------------------------------------------

    for strategy in [
        "Maximum_Sharpe",
        "Minimum_Volatility",
        "Equal_Weight"
    ]:

        target = (
            target_weights[
                strategy
            ]
        )

        actual_weights = (
            target.copy()
        )


        for _, daily_row in (
            test_data.iterrows()
        ):

            daily_returns = (
                daily_row[
                    assets
                ]
                .values
                .astype(float)
            )

            portfolio_return = float(
                np.dot(
                    actual_weights,
                    daily_returns
                )
            )

            denominator = (
                1
                + portfolio_return
            )


            if denominator > 0:

                actual_weights = (
                    actual_weights
                    * (
                        1
                        + daily_returns
                    )
                    / denominator
                )

                actual_weights = (
                    actual_weights
                    / actual_weights.sum()
                )


        previous_actual_weights[
            strategy
        ] = (
            actual_weights.copy()
        )


    period_returns[
        "Window"
    ] = window_number

    wf_returns.append(
        period_returns
    )


    print(
        f"Window {window_number:02d}: "
        f"{test_data.index.min().date()} → "
        f"{test_data.index.max().date()}"
    )


    start = test_end


# =============================================================================
# 7. RESULTS
# =============================================================================

wf_results = pd.DataFrame(
    wf_results
)

turnover_df = pd.DataFrame(
    turnover_results
)


print("\n" + "=" * 80)
print("WALK-FORWARD RESULTS")
print("=" * 80)

print(
    wf_results.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# =============================================================================
# 8. AGGREGATED PERFORMANCE
# =============================================================================

wf_summary = (
    wf_results
    .groupby("Strategy")
    .agg(

        Mean_Annualized_Return=(
            "Annualized_Return",
            "mean"
        ),

        Mean_Annualized_Volatility=(
            "Annualized_Volatility",
            "mean"
        ),

        Mean_Sharpe=(
            "Sharpe_Ratio",
            "mean"
        ),

        Worst_Drawdown=(
            "Maximum_Drawdown",
            "min"
        ),

        Number_of_Windows=(
            "Window",
            "count"
        )
    )
    .reset_index()
)


print("\n" + "=" * 80)
print("AGGREGATED WALK-FORWARD PERFORMANCE")
print("=" * 80)

print(
    wf_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# =============================================================================
# 9. SHARPE WIN COUNTS
# =============================================================================

win_counts = (
    wf_results
    .groupby("Window")
    .apply(
        lambda x:
            x.loc[
                x["Sharpe_Ratio"].idxmax(),
                "Strategy"
            ]
    )
    .value_counts()
)


print("\n" + "=" * 80)
print("WALK-FORWARD SHARPE WIN COUNTS")
print("=" * 80)

print(
    win_counts
)


# =============================================================================
# 10. COMBINE WALK-FORWARD RETURNS
# =============================================================================

all_wf_returns = pd.concat(
    wf_returns
)


all_wf_returns = (
    all_wf_returns
    .reset_index()
    .rename(
        columns={
            "index": "Date"
        }
    )
)


all_wf_returns[
    "Date"
] = pd.to_datetime(
    all_wf_returns[
        "Date"
    ]
)


all_wf_returns = (
    all_wf_returns
    .sort_values("Date")
    .set_index("Date")
)


# Remove helper column
if "Window" in all_wf_returns.columns:

    all_wf_returns = (
        all_wf_returns
        .drop(columns=["Window"])
    )


# =============================================================================
# 11. CUMULATIVE PERFORMANCE
# =============================================================================

wf_cumulative = (
    1 + all_wf_returns
).cumprod()


plt.figure(
    figsize=(13, 7)
)


for column in (
    wf_cumulative.columns
):

    plt.plot(
        wf_cumulative.index,
        wf_cumulative[column],
        label=column
    )


plt.title(
    "Walk-Forward Out-of-Sample Portfolio Performance"
)

plt.xlabel(
    "Date"
)

plt.ylabel(
    "Growth of $1"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()


plt.savefig(
    "09_5_corrected_walk_forward_performance.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# =============================================================================
# 12. TURNOVER SUMMARY
# =============================================================================

print("\n" + "=" * 80)
print("ACTUAL REBALANCE TURNOVER")
print("=" * 80)

print(
    turnover_df[
        [
            "Window",
            "Test_Start",
            "Test_End",
            "Maximum_Sharpe_Turnover",
            "Minimum_Volatility_Turnover",
            "Equal_Weight_Turnover",
            "SPY_Buy_Hold_Turnover"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# =============================================================================
# 13. TURNOVER PLOT
# =============================================================================

plt.figure(
    figsize=(13, 6)
)


plt.plot(
    turnover_df["Window"],
    turnover_df[
        "Maximum_Sharpe_Turnover"
    ],
    marker="o",
    label="Maximum Sharpe"
)


plt.plot(
    turnover_df["Window"],
    turnover_df[
        "Minimum_Volatility_Turnover"
    ],
    marker="o",
    label="Minimum Volatility"
)


plt.plot(
    turnover_df["Window"],
    turnover_df[
        "Equal_Weight_Turnover"
    ],
    marker="o",
    label="Equal Weight"
)


plt.title(
    "Walk-Forward Portfolio Turnover"
)

plt.xlabel(
    "Walk-Forward Window"
)

plt.ylabel(
    "Turnover"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()


plt.savefig(
    "09_5_corrected_turnover.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# =============================================================================
# 14. SAVE
# =============================================================================

wf_results.to_csv(
    "09_5_corrected_walk_forward_results.csv",
    index=False
)

wf_summary.to_csv(
    "09_5_corrected_walk_forward_summary.csv",
    index=False
)

turnover_df.to_csv(
    "09_5_corrected_turnover_results.csv",
    index=False
)

all_wf_returns.to_csv(
    "09_5_corrected_walk_forward_returns.csv"
)


print("\nSaved:")
print(
    "09_5_corrected_walk_forward_results.csv"
)
print(
    "09_5_corrected_walk_forward_summary.csv"
)
print(
    "09_5_corrected_turnover_results.csv"
)
print(
    "09_5_corrected_walk_forward_returns.csv"
)

print("\n09.5 CORRECTED -- COMPLETE")


# Notebook cell 639
# =============================================================================
# 09.6 -- CORRECTED ACTUAL TURNOVER-BASED TRANSACTION COST ANALYSIS
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 80)
print("09.6 -- CORRECTED TURNOVER-BASED TRANSACTION COST ANALYSIS")
print("=" * 80)


# =============================================================================
# 1. PARAMETERS
# =============================================================================

TRANSACTION_COST = 0.001

TRADING_DAYS = 252

RF = 0.05

DAILY_RF = (
    (1 + RF)
    ** (1 / TRADING_DAYS)
    - 1
)


print(
    "\nTransaction cost:",
    f"{TRANSACTION_COST:.4%}",
    "per unit turnover"
)


# =============================================================================
# 2. REQUIRED INPUTS
# =============================================================================

required_objects = [

    "all_wf_returns",

    "turnover_df"
]


missing_objects = [

    x

    for x in required_objects

    if x not in globals()
]


if missing_objects:

    raise NameError(
        "Missing required objects from 09.5: "
        f"{missing_objects}. "
        "Run corrected 09.5 first."
    )


gross_returns = (
    all_wf_returns
    .copy()
)


turnover_df = (
    turnover_df
    .copy()
)


# =============================================================================
# 3. DATE / WINDOW ALIGNMENT
# =============================================================================

gross_returns = (
    gross_returns
    .reset_index()
)


if "Date" not in gross_returns.columns:

    gross_returns = (
        gross_returns
        .rename(
            columns={
                "index": "Date"
            }
        )
    )


gross_returns["Date"] = (
    pd.to_datetime(
        gross_returns["Date"]
    )
)


turnover_df["Test_Start"] = (
    pd.to_datetime(
        turnover_df["Test_Start"]
    )
)

turnover_df["Test_End"] = (
    pd.to_datetime(
        turnover_df["Test_End"]
    )
)


# Assign window to every daily observation

gross_returns["Window"] = np.nan


for _, row in (
    turnover_df.iterrows()
):

    mask = (

        (
            gross_returns["Date"]
            >= row["Test_Start"]
        )

        &

        (
            gross_returns["Date"]
            <= row["Test_End"]
        )
    )

    gross_returns.loc[
        mask,
        "Window"
    ] = row["Window"]


gross_returns = (
    gross_returns
    .dropna(
        subset=["Window"]
    )
)


gross_returns["Window"] = (
    gross_returns["Window"]
    .astype(int)
)


# =============================================================================
# 4. STRATEGY COST LOOKUP
# =============================================================================

turnover_columns = {

    "Equal_Weight":
        "Equal_Weight_Turnover",

    "Maximum_Sharpe":
        "Maximum_Sharpe_Turnover",

    "Minimum_Volatility":
        "Minimum_Volatility_Turnover",

    "SPY_Buy_Hold":
        "SPY_Buy_Hold_Turnover"
}


# =============================================================================
# 5. CREATE NET DAILY RETURNS
# =============================================================================

strategy_names = [

    "SPY_Buy_Hold",

    "Equal_Weight",

    "Maximum_Sharpe",

    "Minimum_Volatility"
]


net_returns = pd.DataFrame(
    index=gross_returns["Date"]
)


cost_records = []


for strategy in strategy_names:

    gross_column = strategy


    if gross_column not in (
        gross_returns.columns
    ):

        raise ValueError(
            f"Missing gross return column: "
            f"{gross_column}"
        )


    net_series = []

    strategy_costs = []


    for _, row in (
        gross_returns.iterrows()
    ):

        window = int(
            row["Window"]
        )

        gross_return = float(
            row[
                gross_column
            ]
        )


        # ---------------------------------------------------------
        # Transaction cost only occurs on the rebalance date,
        # which is the first trading day of each walk-forward
        # test window.
        # ---------------------------------------------------------

        window_info = (
            turnover_df[
                turnover_df["Window"]
                == window
            ]
        )


        if len(window_info) != 1:

            raise ValueError(
                f"Could not uniquely identify "
                f"turnover for window {window}."
            )


        turnover = float(
            window_info.iloc[0][
                turnover_columns[
                    strategy
                ]
            ]
        )


        is_first_day = (
            row["Date"]
            == window_info.iloc[0][
                "Test_Start"
            ]
        )


        if is_first_day:

            cost = (
                TRANSACTION_COST
                * turnover
            )

        else:

            cost = 0.0


        # ---------------------------------------------------------
        # EXACT WEALTH ADJUSTMENT
        #
        # (1 + net return)
        # =
        # (1 + gross return)
        # x
        # (1 - transaction cost)
        # ---------------------------------------------------------

        net_growth = (
            (1 + gross_return)
            * (1 - cost)
        )


        net_return = (
            net_growth - 1
        )


        net_series.append(
            net_return
        )


        strategy_costs.append(
            cost
        )


        if is_first_day:

            cost_records.append({

                "Date":
                    row["Date"],

                "Window":
                    window,

                "Strategy":
                    strategy,

                "Turnover":
                    turnover,

                "Transaction_Cost":
                    cost
            })


    net_returns[
        strategy
    ] = net_series


# =============================================================================
# 6. COST DATAFRAME
# =============================================================================

actual_costs = pd.DataFrame(
    cost_records
)


print("\n" + "=" * 80)
print("ACTUAL REBALANCE TRANSACTION COSTS")
print("=" * 80)


print(
    actual_costs.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# =============================================================================
# 7. PERFORMANCE FUNCTION
# =============================================================================

def performance_metrics(
    returns,
    rf=RF
):

    returns = (
        pd.Series(
            returns
        )
        .astype(float)
        .dropna()
    )


    n = len(returns)


    total_return = (
        (1 + returns).prod()
        - 1
    )


    annualized_return = (
        (1 + total_return)
        ** (
            TRADING_DAYS
            / n
        )
        - 1
    )


    annualized_volatility = (
        returns.std(ddof=1)
        * np.sqrt(TRADING_DAYS)
    )


    daily_rf = (
        (1 + rf)
        ** (1 / TRADING_DAYS)
        - 1
    )


    if returns.std(ddof=1) > 0:

        sharpe = (
            (
                returns.mean()
                - daily_rf
            )
            / returns.std(ddof=1)
        ) * np.sqrt(
            TRADING_DAYS
        )

    else:

        sharpe = np.nan


    wealth = (
        1 + returns
    ).cumprod()


    running_max = (
        wealth.cummax()
    )


    drawdown = (
        wealth
        / running_max
        - 1
    )


    maximum_drawdown = (
        drawdown.min()
    )


    return {

        "Total_Return":
            total_return,

        "Annualized_Return":
            annualized_return,

        "Annualized_Volatility":
            annualized_volatility,

        "Sharpe_Ratio":
            sharpe,

        "Maximum_Drawdown":
            maximum_drawdown
    }


# =============================================================================
# 8. GROSS VS NET PERFORMANCE
# =============================================================================

summary_rows = []


for strategy in strategy_names:

    gross = (
        gross_returns[
            strategy
        ]
    )

    net = (
        net_returns[
            strategy
        ]
    )


    gross_metrics = (
        performance_metrics(
            gross,
            RF
        )
    )


    net_metrics = (
        performance_metrics(
            net,
            RF
        )
    )


    total_cost = (
        actual_costs.loc[
            actual_costs["Strategy"]
            == strategy,
            "Transaction_Cost"
        ]
        .sum()
    )


    mean_turnover = (
        turnover_df[
            turnover_columns[
                strategy
            ]
        ]
        .mean()
    )


    summary_rows.append({

        "Strategy":
            strategy,

        "Gross_Total_Return":
            gross_metrics[
                "Total_Return"
            ],

        "Net_Total_Return":
            net_metrics[
                "Total_Return"
            ],

        "Gross_Annualized_Return":
            gross_metrics[
                "Annualized_Return"
            ],

        "Net_Annualized_Return":
            net_metrics[
                "Annualized_Return"
            ],

        "Gross_Volatility":
            gross_metrics[
                "Annualized_Volatility"
            ],

        "Net_Volatility":
            net_metrics[
                "Annualized_Volatility"
            ],

        "Gross_Sharpe":
            gross_metrics[
                "Sharpe_Ratio"
            ],

        "Net_Sharpe":
            net_metrics[
                "Sharpe_Ratio"
            ],

        "Gross_Maximum_Drawdown":
            gross_metrics[
                "Maximum_Drawdown"
            ],

        "Net_Maximum_Drawdown":
            net_metrics[
                "Maximum_Drawdown"
            ],

        "Mean_Rebalance_Turnover":
            mean_turnover,

        "Total_Transaction_Cost":
            total_cost
    })


cost_summary = pd.DataFrame(
    summary_rows
)


# =============================================================================
# 9. COST IMPACT
# =============================================================================

cost_summary[
    "Return_Impact"
] = (

    cost_summary[
        "Gross_Annualized_Return"
    ]

    -

    cost_summary[
        "Net_Annualized_Return"
    ]
)


cost_summary[
    "Sharpe_Impact"
] = (

    cost_summary[
        "Gross_Sharpe"
    ]

    -

    cost_summary[
        "Net_Sharpe"
    ]
)


print("\n" + "=" * 80)
print("CORRECTED COST-ADJUSTED PERFORMANCE")
print("=" * 80)


print(
    cost_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# =============================================================================
# 10. CUMULATIVE WEALTH
# =============================================================================

net_returns = (
    net_returns
    .set_index(
        pd.to_datetime(
            net_returns.index
        )
    )
)


gross_returns = (
    gross_returns
    .set_index(
        "Date"
    )
)


gross_growth = (
    1 + gross_returns[
        strategy_names
    ]
).cumprod()


net_growth = (
    1 + net_returns[
        strategy_names
    ]
).cumprod()


# =============================================================================
# 11. PLOT GROSS VS NET
# =============================================================================

plt.figure(
    figsize=(14, 7)
)


for strategy in [
    "Maximum_Sharpe",
    "Minimum_Volatility"
]:

    plt.plot(
        gross_growth.index,
        gross_growth[
            strategy
        ],
        label=f"{strategy} -- Gross"
    )

    plt.plot(
        net_growth.index,
        net_growth[
            strategy
        ],
        linestyle="--",
        label=f"{strategy} -- Net"
    )


plt.title(
    "Walk-Forward Performance Before and After Transaction Costs"
)

plt.xlabel(
    "Date"
)

plt.ylabel(
    "Growth of $1"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()


plt.savefig(
    "09_6_corrected_cost_adjusted_performance.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# =============================================================================
# 12. SAVE
# =============================================================================

turnover_df.to_csv(
    "09_6_actual_turnover_results.csv",
    index=False
)

actual_costs.to_csv(
    "09_6_actual_transaction_costs.csv",
    index=False
)

cost_summary.to_csv(
    "09_6_corrected_cost_adjusted_performance.csv",
    index=False
)

net_returns.to_csv(
    "09_6_corrected_net_returns.csv"
)


print("\nSaved:")
print(
    "09_6_actual_turnover_results.csv"
)
print(
    "09_6_actual_transaction_costs.csv"
)
print(
    "09_6_corrected_cost_adjusted_performance.csv"
)
print(
    "09_6_corrected_net_returns.csv"
)

print("\n09.6 CORRECTED -- COMPLETE")


# Notebook cell 640
# =============================================================================
# 09.7 -- CORRECTED FINAL PORTFOLIO VALIDATION AND ROBUSTNESS
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 80)
print("09.7 -- CORRECTED FINAL PORTFOLIO VALIDATION AND ROBUSTNESS")
print("=" * 80)


# =============================================================================
# 1. REQUIRED INPUTS
# =============================================================================

required_objects = [

    "cost_summary",

    "turnover_df",

    "all_wf_returns",

    "net_returns"
]


missing = [

    x

    for x in required_objects

    if x not in globals()
]


if missing:

    raise NameError(
        "Missing objects: "
        f"{missing}. "
        "Run Sections 09.5 and 09.6 first."
    )


# =============================================================================
# 2. FINAL PERFORMANCE TABLE
# =============================================================================

final_table = (
    cost_summary
    .copy()
)


required_strategies = [

    "SPY_Buy_Hold",

    "Equal_Weight",

    "Maximum_Sharpe",

    "Minimum_Volatility"
]


if set(
    final_table["Strategy"]
) != set(
    required_strategies
):

    raise ValueError(
        "Final strategy set is incorrect."
    )


print("\n" + "=" * 80)
print("FINAL COST-ADJUSTED PORTFOLIO PERFORMANCE")
print("=" * 80)


print(
    final_table[
        [
            "Strategy",

            "Gross_Annualized_Return",

            "Net_Annualized_Return",

            "Gross_Volatility",

            "Net_Volatility",

            "Gross_Sharpe",

            "Net_Sharpe",

            "Net_Maximum_Drawdown",

            "Mean_Rebalance_Turnover",

            "Total_Transaction_Cost"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# =============================================================================
# 3. RANKING
# =============================================================================

ranking = (
    final_table[
        [
            "Strategy",

            "Net_Annualized_Return",

            "Net_Volatility",

            "Net_Sharpe",

            "Net_Maximum_Drawdown"
        ]
    ]
    .sort_values(
        "Net_Sharpe",
        ascending=False
    )
    .reset_index(
        drop=True
    )
)


ranking[
    "Net_Sharpe_Rank"
] = (
    np.arange(
        1,
        len(ranking) + 1
    )
)


print("\n" + "=" * 80)
print("RANKING BY NET SHARPE RATIO")
print("=" * 80)


print(
    ranking.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# =============================================================================
# 4. WINNERS
# =============================================================================

best_sharpe = (
    ranking.iloc[0]
)


best_return = (
    final_table.loc[
        final_table[
            "Net_Annualized_Return"
        ].idxmax()
    ]
)


lowest_vol = (
    final_table.loc[
        final_table[
            "Net_Volatility"
        ].idxmin()
    ]
)


print("\n" + "=" * 80)
print("FINAL WINNERS")
print("=" * 80)


print(
    "Best strategy by net Sharpe:",
    best_sharpe["Strategy"]
)

print(
    "Net Sharpe:",
    f"{best_sharpe['Net_Sharpe']:.6f}"
)


print(
    "\nBest strategy by net annualized return:",
    best_return["Strategy"]
)

print(
    "Net annualized return:",
    f"{best_return['Net_Annualized_Return']:.4%}"
)


print(
    "\nLowest-volatility strategy:",
    lowest_vol["Strategy"]
)

print(
    "Net volatility:",
    f"{lowest_vol['Net_Volatility']:.4%}"
)


# =============================================================================
# 5. TRANSACTION COST ROBUSTNESS
# =============================================================================

cost_levels = [

    0.0000,

    0.0005,

    0.0010,

    0.0020,

    0.0050
]


robustness_rows = []


gross_returns = (
    all_wf_returns
    .copy()
)


for cost_rate in cost_levels:

    for strategy in required_strategies:

        if strategy == "SPY_Buy_Hold":

            turnover_column = (
                "SPY_Buy_Hold_Turnover"
            )

        elif strategy == "Equal_Weight":

            turnover_column = (
                "Equal_Weight_Turnover"
            )

        elif strategy == "Maximum_Sharpe":

            turnover_column = (
                "Maximum_Sharpe_Turnover"
            )

        else:

            turnover_column = (
                "Minimum_Volatility_Turnover"
            )


        wealth = 1.0

        daily_returns = []


        for date, gross_return in (
            gross_returns[
                strategy
            ].items()
        ):

            # Find corresponding window
            matching_window = (
                turnover_df[
                    (
                        turnover_df[
                            "Test_Start"
                        ]
                        <= date
                    )
                    &
                    (
                        turnover_df[
                            "Test_End"
                        ]
                        >= date
                    )
                ]
            )


            if len(matching_window) != 1:

                raise ValueError(
                    f"Could not identify walk-forward "
                    f"window for {date}."
                )


            window_row = (
                matching_window.iloc[0]
            )


            # Cost only on rebalance date
            if (
                date
                == window_row[
                    "Test_Start"
                ]
            ):

                turnover = float(
                    window_row[
                        turnover_column
                    ]
                )

                cost = (
                    cost_rate
                    * turnover
                )

            else:

                cost = 0.0


            net_growth = (
                (1 + gross_return)
                * (1 - cost)
            )


            net_return = (
                net_growth - 1
            )


            daily_returns.append(
                net_return
            )

            wealth *= (
                1 + net_return
            )


        daily_returns = pd.Series(
            daily_returns,
            index=gross_returns.index
        )


        total_return = (
            wealth - 1
        )


        annualized_return = (
            (1 + total_return)
            ** (
                252
                / len(
                    daily_returns
                )
            )
            - 1
        )


        annualized_volatility = (
            daily_returns.std(
                ddof=1
            )
            * np.sqrt(252)
        )


        daily_rf = (
            (1 + RF)
            ** (1 / 252)
            - 1
        )


        sharpe = (

            (
                daily_returns.mean()
                - daily_rf
            )

            /

            daily_returns.std(
                ddof=1
            )

            * np.sqrt(252)

        )


        robustness_rows.append({

            "Transaction_Cost":
                cost_rate,

            "Strategy":
                strategy,

            "Net_Annualized_Return":
                annualized_return,

            "Net_Volatility":
                annualized_volatility,

            "Net_Sharpe":
                sharpe
        })


robustness_df = pd.DataFrame(
    robustness_rows
)


print("\n" + "=" * 80)
print("TRANSACTION COST ROBUSTNESS")
print("=" * 80)


print(
    robustness_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# =============================================================================
# 6. VALIDATION CHECKS
# =============================================================================

print("\n" + "=" * 80)
print("PORTFOLIO VALIDATION CHECKS")
print("=" * 80)


checks = {}


# -------------------------------------------------------------------------
# Strategy weights from 09.2
# -------------------------------------------------------------------------

if (
    "optimal_sharpe_weights"
    in globals()
):

    checks[
        "Maximum-Sharpe weights sum to 1"
    ] = np.isclose(
        np.sum(
            optimal_sharpe_weights
        ),
        1.0,
        atol=1e-6
    )

    checks[
        "Maximum-Sharpe weights non-negative"
    ] = (
        np.min(
            optimal_sharpe_weights
        )
        >= -1e-8
    )


if (
    "minimum_volatility_weights"
    in globals()
):

    checks[
        "Minimum-Volatility weights sum to 1"
    ] = np.isclose(
        np.sum(
            minimum_volatility_weights
        ),
        1.0,
        atol=1e-6
    )

    checks[
        "Minimum-Volatility weights non-negative"
    ] = (
        np.min(
            minimum_volatility_weights
        )
        >= -1e-8
    )


# -------------------------------------------------------------------------
# Walk-forward turnover
# -------------------------------------------------------------------------

for column in [

    "Maximum_Sharpe_Turnover",

    "Minimum_Volatility_Turnover",

    "Equal_Weight_Turnover",

    "SPY_Buy_Hold_Turnover"
]:

    checks[
        f"{column} non-negative"
    ] = (
        turnover_df[
            column
        ]
        >= -1e-12
    ).all()


# -------------------------------------------------------------------------
# Net return must not exceed gross return
# -------------------------------------------------------------------------

for _, row in (
    final_table.iterrows()
):

    strategy = row[
        "Strategy"
    ]


    checks[
        f"{strategy} net return <= gross return"
    ] = (

        row[
            "Net_Annualized_Return"
        ]

        <=

        row[
            "Gross_Annualized_Return"
        ]
        + 1e-10
    )


# -------------------------------------------------------------------------
# Transaction costs
# -------------------------------------------------------------------------

checks[
    "Transaction costs non-negative"
] = (
    actual_costs[
        "Transaction_Cost"
    ]
    >= -1e-12
).all()


# -------------------------------------------------------------------------
# OOS dates
# -------------------------------------------------------------------------

checks[
    "Walk-forward returns are chronological"
] = (
    all_wf_returns.index.is_monotonic_increasing
)


# -------------------------------------------------------------------------
# No NaN
# -------------------------------------------------------------------------

checks[
    "Walk-forward returns contain no NaN"
] = (
    not all_wf_returns[
        required_strategies
    ].isna().any().any()
)


# =============================================================================
# 7. PRINT CHECKS
# =============================================================================

for name, passed in (
    checks.items()
):

    print(
        f"{name}: "
        f"{'PASS' if passed else 'FAIL'}"
    )


overall_pass = all(
    checks.values()
)


print("\n" + "=" * 80)
print("OVERALL PORTFOLIO VALIDATION")
print("=" * 80)


print(
    "STATUS:",
    "PASS"
    if overall_pass
    else "REVIEW REQUIRED"
)


# =============================================================================
# 8. SAVE
# =============================================================================

final_table.to_csv(
    "09_7_final_portfolio_validation.csv",
    index=False
)

ranking.to_csv(
    "09_7_portfolio_net_sharpe_ranking.csv",
    index=False
)

robustness_df.to_csv(
    "09_7_transaction_cost_robustness.csv",
    index=False
)


print("\nSaved:")
print(
    "09_7_final_portfolio_validation.csv"
)
print(
    "09_7_portfolio_net_sharpe_ranking.csv"
)
print(
    "09_7_transaction_cost_robustness.csv"
)


# =============================================================================
# 9. FINAL GROSS VS NET PLOT
# =============================================================================

plot_df = (
    final_table
    .set_index("Strategy")
)


x = np.arange(
    len(plot_df)
)

width = 0.35


plt.figure(
    figsize=(12, 6)
)


plt.bar(

    x - width / 2,

    plot_df[
        "Gross_Annualized_Return"
    ] * 100,

    width,

    label="Gross Return"
)


plt.bar(

    x + width / 2,

    plot_df[
        "Net_Annualized_Return"
    ] * 100,

    width,

    label="Net Return"
)


plt.xticks(
    x,
    plot_df.index,
    rotation=20
)

plt.ylabel(
    "Annualized Return (%)"
)

plt.xlabel(
    "Strategy"
)

plt.title(
    "Portfolio Annualized Return -- Gross vs Transaction-Cost Adjusted"
)

plt.legend()

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()


plt.savefig(
    "09_7_final_gross_vs_net_return.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()


print("\n09.7 CORRECTED -- COMPLETE")


# Notebook cell 641
# =============================================================================
# 09.8 -- FINAL PORTFOLIO SUMMARY AND INTERPRETATION
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 80)
print("09.8 -- FINAL PORTFOLIO SUMMARY AND INTERPRETATION")
print("=" * 80)


# =============================================================================
# 1. LOAD RESULTS FROM 09.7
# =============================================================================

if "final_table" not in globals():

    raise NameError(
        "final_table not found. "
        "Run corrected 09.7 first."
    )


if "ranking" not in globals():

    raise NameError(
        "ranking not found. "
        "Run corrected 09.7 first."
    )


final_results = (
    final_table
    .copy()
)


# =============================================================================
# 2. FINAL VALIDATED RESULTS
# =============================================================================

print("\nFINAL VALIDATED PORTFOLIO RESULTS")
print("=" * 80)


display(
    final_results[
        [
            "Strategy",

            "Gross_Annualized_Return",

            "Net_Annualized_Return",

            "Gross_Volatility",

            "Net_Volatility",

            "Gross_Sharpe",

            "Net_Sharpe",

            "Net_Maximum_Drawdown",

            "Mean_Rebalance_Turnover",

            "Total_Transaction_Cost"
        ]
    ]
    .style
    .format({

        "Gross_Annualized_Return":
            "{:.4%}",

        "Net_Annualized_Return":
            "{:.4%}",

        "Gross_Volatility":
            "{:.4%}",

        "Net_Volatility":
            "{:.4%}",

        "Gross_Sharpe":
            "{:.4f}",

        "Net_Sharpe":
            "{:.4f}",

        "Net_Maximum_Drawdown":
            "{:.4%}",

        "Mean_Rebalance_Turnover":
            "{:.6f}",

        "Total_Transaction_Cost":
            "{:.6f}"
    })
)


# =============================================================================
# 3. FINAL RANKING
# =============================================================================

ranking = (
    final_results[
        [
            "Strategy",

            "Net_Annualized_Return",

            "Net_Volatility",

            "Net_Sharpe",

            "Net_Maximum_Drawdown"
        ]
    ]
    .sort_values(
        "Net_Sharpe",
        ascending=False
    )
    .reset_index(
        drop=True
    )
)


ranking[
    "Net_Sharpe_Rank"
] = (
    np.arange(
        1,
        len(ranking) + 1
    )
)


print("\nRANKING BY NET SHARPE RATIO")
print("=" * 80)


display(
    ranking[
        [
            "Net_Sharpe_Rank",

            "Strategy",

            "Net_Annualized_Return",

            "Net_Volatility",

            "Net_Sharpe",

            "Net_Maximum_Drawdown"
        ]
    ]
    .style
    .format({

        "Net_Annualized_Return":
            "{:.4%}",

        "Net_Volatility":
            "{:.4%}",

        "Net_Sharpe":
            "{:.4f}",

        "Net_Maximum_Drawdown":
            "{:.4%}"
    })
)


# =============================================================================
# 4. FINAL WINNERS
# =============================================================================

best_sharpe = (
    ranking.iloc[0]
)


best_return = (
    final_results.loc[
        final_results[
            "Net_Annualized_Return"
        ].idxmax()
    ]
)


lowest_vol = (
    final_results.loc[
        final_results[
            "Net_Volatility"
        ].idxmin()
    ]
)


print("\nFINAL WINNERS")
print("=" * 80)


print(
    "Best strategy by net Sharpe ratio:",
    best_sharpe[
        "Strategy"
    ]
)


print(
    "Net Sharpe ratio:",
    f"{best_sharpe['Net_Sharpe']:.6f}"
)


print()


print(
    "Best strategy by net annualized return:",
    best_return[
        "Strategy"
    ]
)


print(
    "Net annualized return:",
    f"{best_return['Net_Annualized_Return']:.4%}"
)


print()


print(
    "Lowest-volatility strategy:",
    lowest_vol[
        "Strategy"
    ]
)


print(
    "Net volatility:",
    f"{lowest_vol['Net_Volatility']:.4%}"
)


# =============================================================================
# 5. KEY COMPARISON
# =============================================================================

max_sharpe = final_results[
    final_results[
        "Strategy"
    ]
    == "Maximum_Sharpe"
].iloc[0]


spy = final_results[
    final_results[
        "Strategy"
    ]
    == "SPY_Buy_Hold"
].iloc[0]


min_vol = final_results[
    final_results[
        "Strategy"
    ]
    == "Minimum_Volatility"
].iloc[0]


equal_weight = final_results[
    final_results[
        "Strategy"
    ]
    == "Equal_Weight"
].iloc[0]


print("\nKEY INTERPRETATION")
print("=" * 80)


sharpe_difference = (
    max_sharpe[
        "Net_Sharpe"
    ]
    -
    spy[
        "Net_Sharpe"
    ]
)


print(
    "Maximum Sharpe vs SPY Buy & Hold:"
)

print(
    f"Sharpe difference: "
    f"{sharpe_difference:+.4f}"
)


print(
    f"\nMaximum Sharpe net return: "
    f"{max_sharpe['Net_Annualized_Return']:.4%}"
)


print(
    f"SPY Buy & Hold net return: "
    f"{spy['Net_Annualized_Return']:.4%}"
)


print(
    f"\nMinimum Volatility net volatility: "
    f"{min_vol['Net_Volatility']:.4%}"
)


print(
    f"Equal Weight net Sharpe: "
    f"{equal_weight['Net_Sharpe']:.4f}"
)


# =============================================================================
# 6. TRANSACTION COST IMPACT
# =============================================================================

print("\nTRANSACTION COST IMPACT")
print("=" * 80)


for _, row in (
    final_results.iterrows()
):

    return_reduction = (
        row[
            "Gross_Annualized_Return"
        ]
        -
        row[
            "Net_Annualized_Return"
        ]
    )


    sharpe_reduction = (
        row[
            "Gross_Sharpe"
        ]
        -
        row[
            "Net_Sharpe"
        ]
    )


    print(
        f"{row['Strategy']:20s}"
    )

    print(
        f"  Annualized return reduction: "
        f"{return_reduction:.4%}"
    )

    print(
        f"  Sharpe reduction: "
        f"{sharpe_reduction:.4f}"
    )

    print(
        f"  Mean rebalance turnover: "
        f"{row['Mean_Rebalance_Turnover']:.6f}"
    )


# =============================================================================
# 7. FINAL CONCLUSION
# =============================================================================

print("\nFINAL CONCLUSION")
print("=" * 80)


print(
    f"The {best_sharpe['Strategy']} strategy "
    f"provides the highest net risk-adjusted performance "
    f"among the evaluated strategies, with a net Sharpe "
    f"ratio of {best_sharpe['Net_Sharpe']:.4f}."
)


print(
    f"The {best_return['Strategy']} strategy "
    f"provides the highest net annualized return of "
    f"{best_return['Net_Annualized_Return']:.4%}."
)


print(
    f"The {lowest_vol['Strategy']} strategy "
    f"provides the lowest net portfolio volatility of "
    f"{lowest_vol['Net_Volatility']:.4%}, making it the "
    f"most conservative strategy."
)


print(
    "The Equal Weight strategy serves as a simple "
    "diversified benchmark for comparison."
)


if "overall_pass" in globals():

    print(
        "\nOverall portfolio validation status:",
        "PASS"
        if overall_pass
        else "REVIEW REQUIRED"
    )


# =============================================================================
# 8. SAVE FINAL RESULTS
# =============================================================================

final_results.to_csv(
    "09_8_final_portfolio_results.csv",
    index=False
)


ranking.to_csv(
    "09_8_final_portfolio_ranking.csv",
    index=False
)


print("\nSaved:")
print(
    "09_8_final_portfolio_results.csv"
)

print(
    "09_8_final_portfolio_ranking.csv"
)


print("\n" + "=" * 80)
print("09.8 CORRECTED -- COMPLETE")
print("=" * 80)


# Notebook cell 642
import sys
get_ipython().system('{sys.executable} -m pip install stable-baselines3 gymnasium')


# Notebook cell 643
# ============================================================
# 09.9.1 -- CORRECTED PPO PORTFOLIO ENVIRONMENT
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 80)
print("09.9.1 -- CORRECTED PPO PORTFOLIO ENVIRONMENT")
print("=" * 80)


# ------------------------------------------------------------
# PPO / Gym imports
# ------------------------------------------------------------

try:

    import gymnasium as gym
    from gymnasium import spaces

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.env_checker import check_env

except ImportError as e:

    raise ImportError(
        "PPO dependencies are missing.\n\n"
        "Install them with:\n"
        "!pip install stable-baselines3 gymnasium\n\n"
        f"Original error: {e}"
    )


# ------------------------------------------------------------
# Required variables from earlier sections
# ------------------------------------------------------------

required_variables = [
    "train_returns",
    "test_returns",
    "assets"
]

missing_variables = [
    x
    for x in required_variables
    if x not in globals()
]

if missing_variables:

    raise NameError(
        "Missing variables from earlier portfolio sections: "
        f"{missing_variables}\n"
        "Run Sections 09.1-09.4 first."
    )


# ============================================================
# CONFIGURATION
# ============================================================

RL_ASSETS = list(assets)

N_ASSETS = len(RL_ASSETS)

PPO_LOOKBACK = 60

PPO_TRANSACTION_COST = 0.001

PPO_RISK_FREE_RATE = 0.05

PPO_DAILY_RF = (
    (1 + PPO_RISK_FREE_RATE)
    ** (1 / 252)
    - 1
)

PPO_SEED = 42


# ------------------------------------------------------------
# Training-only normalization statistics
#
# IMPORTANT:
# These are calculated ONLY from training data.
# They will later be reused unchanged for OOS data.
# ------------------------------------------------------------

PPO_FEATURE_MEAN = (
    train_returns[
        RL_ASSETS
    ]
    .mean()
    .astype(float)
)

PPO_FEATURE_STD = (
    train_returns[
        RL_ASSETS
    ]
    .std(ddof=0)
    .astype(float)
)

# Prevent division by zero
PPO_FEATURE_STD = (
    PPO_FEATURE_STD
    .replace(0.0, 1.0)
)


print("\nAssets:")
print(RL_ASSETS)

print(
    "\nNumber of assets:",
    N_ASSETS
)

print(
    "Lookback:",
    PPO_LOOKBACK
)

print(
    "Transaction cost:",
    f"{PPO_TRANSACTION_COST:.4%}"
)

print(
    "Training observations:",
    len(train_returns)
)

print(
    "Testing observations:",
    len(test_returns)
)

print(
    "\nTraining feature normalization calculated."
)

print(
    "Normalization uses TRAINING DATA ONLY."
)


# ============================================================
# ENVIRONMENT
# ============================================================

class PPOPortfolioEnv(gym.Env):

    """
    Corrected long-only fully-invested PPO portfolio environment.

    STATE
    -----
    Observation consists of:

        1. Standardized historical returns:
           lookback x n_assets

        2. Current pre-trade portfolio weights:
           n_assets

    Therefore:

        observation dimension
        = lookback*n_assets + n_assets

    For 8 assets and 60-day lookback:

        60*8 + 8 = 488


    ACTION
    ------
    PPO produces actions in [-1, 1].

    These are mapped to logits:

        logits = 5 * action

    Softmax converts logits into:

        target portfolio weights

    The resulting portfolio is:

        long-only
        fully invested
        weights sum to 1


    REWARD
    ------
    Reward is:

        log(net wealth growth)

    where:

        net growth
        =
        (1 + gross return)
        *
        (1 - transaction cost)


    PORTFOLIO DYNAMICS
    ------------------
    Turnover is calculated against the actual
    pre-trade portfolio weights.

    After the asset returns occur, portfolio
    weights drift naturally.

    Those drifted weights become the next
    period's pre-trade weights.

    RAW RETURNS are used for actual portfolio
    performance.

    STANDARDIZED RETURNS are used ONLY for
    observations.
    """

    metadata = {
        "render_modes": []
    }


    def __init__(
        self,
        returns,
        observation_returns=None,
        lookback=60,
        transaction_cost=0.001,
        dates=None,
        initial_weights=None
    ):

        super().__init__()


        # ====================================================
        # RAW RETURNS
        # ====================================================

        self.returns = np.asarray(
            returns,
            dtype=np.float64
        )

        if self.returns.ndim != 2:

            raise ValueError(
                "returns must be a 2-dimensional array."
            )


        self.n_assets = (
            self.returns.shape[1]
        )


        # ====================================================
        # OBSERVATION RETURNS
        # ====================================================

        if observation_returns is None:

            self.observation_returns = (
                self.returns.copy()
            )

        else:

            self.observation_returns = np.asarray(
                observation_returns,
                dtype=np.float64
            )


        if (
            self.observation_returns.shape
            != self.returns.shape
        ):

            raise ValueError(
                "observation_returns must have "
                "the same shape as returns."
            )


        # ====================================================
        # BASIC CONFIGURATION
        # ====================================================

        self.lookback = int(
            lookback
        )

        self.transaction_cost = float(
            transaction_cost
        )


        if self.lookback <= 0:

            raise ValueError(
                "lookback must be positive."
            )


        if len(self.returns) <= self.lookback:

            raise ValueError(
                "Not enough observations for "
                "the specified lookback."
            )


        # ====================================================
        # DATES
        # ====================================================

        if dates is not None:

            self.dates = pd.DatetimeIndex(
                dates
            )

            if len(self.dates) != len(
                self.returns
            ):

                raise ValueError(
                    "dates and returns must have "
                    "the same length."
                )

        else:

            self.dates = None


        # ====================================================
        # INITIAL WEIGHTS
        # ====================================================

        if initial_weights is None:

            self.initial_weights = (
                np.ones(self.n_assets)
                / self.n_assets
            )

        else:

            initial_weights = np.asarray(
                initial_weights,
                dtype=np.float64
            )

            initial_weights = np.maximum(
                initial_weights,
                0.0
            )

            if initial_weights.sum() <= 0:

                raise ValueError(
                    "Initial weights must have "
                    "positive sum."
                )

            self.initial_weights = (
                initial_weights
                / initial_weights.sum()
            )


        # ====================================================
        # ACTION SPACE
        #
        # PPO receives normalized actions:
        #
        # [-1, 1]
        #
        # Internally:
        #
        # logits = 5 * action
        # ====================================================

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.n_assets,),
            dtype=np.float32
        )


        # ====================================================
        # OBSERVATION SPACE
        #
        # Historical standardized returns:
        #
        # lookback * n_assets
        #
        # PLUS:
        #
        # current portfolio weights:
        #
        # n_assets
        #
        # Total:
        #
        # lookback*n_assets + n_assets
        # ====================================================

        self.observation_dimension = (
            self.lookback * self.n_assets
            + self.n_assets
        )


        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(
                self.observation_dimension,
            ),
            dtype=np.float32
        )


        # ====================================================
        # INTERNAL STATE
        # ====================================================

        self.current_step = None

        self.weights = None

        self.portfolio_value = None

        self.history = []


    # ========================================================
    # RESET
    # ========================================================

    def reset(
        self,
        seed=None,
        options=None
    ):

        super().reset(
            seed=seed
        )


        self.current_step = (
            self.lookback
        )


        self.weights = (
            self.initial_weights.copy()
        )


        self.portfolio_value = 1.0


        self.history = []


        observation = (
            self._get_observation()
        )


        return observation, {}


    # ========================================================
    # OBSERVATION
    # ========================================================

    def _get_observation(self):

        start = (
            self.current_step
            - self.lookback
        )

        end = self.current_step


        # ----------------------------------------------------
        # Historical standardized returns
        # ----------------------------------------------------

        window = (
            self.observation_returns[
                start:end
            ]
        )


        return_weights = (
            window
            .reshape(-1)
        )


        # ----------------------------------------------------
        # Current portfolio weights
        #
        # This makes the state Markov with respect to
        # transaction costs and portfolio drift.
        # ----------------------------------------------------

        current_weights = (
            self.weights
        )


        observation = np.concatenate(
            [
                return_weights,
                current_weights
            ]
        )


        return observation.astype(
            np.float32
        )


    # ========================================================
    # ACTION -> PORTFOLIO WEIGHTS
    # ========================================================

    @staticmethod
    def _softmax(action):

        action = np.asarray(
            action,
            dtype=np.float64
        )


        # PPO action is in [-1,1]
        # Map to a moderate logit range.

        logits = (
            5.0 * action
        )


        logits = (
            logits
            - np.max(logits)
        )


        exp_logits = np.exp(
            logits
        )


        denominator = (
            exp_logits.sum()
        )


        if denominator <= 0:

            return (
                np.ones(len(action))
                / len(action)
            )


        weights = (
            exp_logits
            / denominator
        )


        return weights


    # ========================================================
    # STEP
    # ========================================================

    def step(self, action):

        # ----------------------------------------------------
        # Convert PPO action to target weights
        # ----------------------------------------------------

        target_weights = (
            self._softmax(action)
        )


        # ----------------------------------------------------
        # Actual weights BEFORE today's trade
        # ----------------------------------------------------

        pre_trade_weights = (
            self.weights.copy()
        )


        # ----------------------------------------------------
        # Turnover
        #
        # L1 distance between target and actual
        # pre-trade portfolio.
        # ----------------------------------------------------

        turnover = float(
            np.sum(
                np.abs(
                    target_weights
                    - pre_trade_weights
                )
            )
        )


        # ----------------------------------------------------
        # Transaction cost
        # ----------------------------------------------------

        transaction_cost = float(
            self.transaction_cost
            * turnover
        )


        # ----------------------------------------------------
        # RAW asset returns
        #
        # NEVER use standardized returns here.
        # ----------------------------------------------------

        asset_returns = (
            self.returns[
                self.current_step
            ]
        )


        # ----------------------------------------------------
        # Gross portfolio return
        # ----------------------------------------------------

        gross_return = float(
            np.dot(
                target_weights,
                asset_returns
            )
        )


        # ----------------------------------------------------
        # Net wealth growth
        # ----------------------------------------------------

        net_growth = (
            (1.0 + gross_return)
            *
            (1.0 - transaction_cost)
        )


        # Safety protection
        if net_growth <= 0:

            net_growth = 1e-12


        net_return = (
            net_growth - 1.0
        )


        # ----------------------------------------------------
        # Portfolio value
        # ----------------------------------------------------

        self.portfolio_value *= (
            net_growth
        )


        # ----------------------------------------------------
        # MARKET DRIFT
        #
        # After returns, target weights drift.
        # ----------------------------------------------------

        gross_denominator = (
            1.0 + gross_return
        )


        if gross_denominator > 0:

            post_return_weights = (

                target_weights
                * (
                    1.0
                    + asset_returns
                )
                / gross_denominator

            )

        else:

            post_return_weights = (
                target_weights.copy()
            )


        weight_sum = (
            post_return_weights.sum()
        )


        if weight_sum <= 0:

            post_return_weights = (
                target_weights.copy()
            )

        else:

            post_return_weights = (
                post_return_weights
                / weight_sum
            )


        # ----------------------------------------------------
        # Reward
        #
        # Transaction costs are already included.
        # ----------------------------------------------------

        reward = float(
            np.log(
                net_growth
            )
        )


        # ----------------------------------------------------
        # Date
        # ----------------------------------------------------

        if self.dates is not None:

            current_date = (
                self.dates[
                    self.current_step
                ]
            )

        else:

            current_date = (
                self.current_step
            )


        # ====================================================
        # RECORD HISTORY
        # ====================================================

        record = {

            "Date":
                current_date,

            "Gross_Return":
                gross_return,

            "Transaction_Cost":
                transaction_cost,

            "Net_Return":
                net_return,

            "Turnover":
                turnover,

            "Portfolio_Value":
                self.portfolio_value
        }


        for asset, weight in zip(
            RL_ASSETS,
            target_weights
        ):

            record[
                f"Target_Weight_{asset}"
            ] = float(weight)


        for asset, weight in zip(
            RL_ASSETS,
            post_return_weights
        ):

            record[
                f"Actual_Weight_{asset}"
            ] = float(weight)


        self.history.append(
            record
        )


        # ----------------------------------------------------
        # Update portfolio state
        # ----------------------------------------------------

        self.weights = (
            post_return_weights
        )


        # ----------------------------------------------------
        # Advance environment
        # ----------------------------------------------------

        self.current_step += 1


        terminated = (
            self.current_step
            >= len(self.returns)
        )


        truncated = False


        if terminated:

            next_observation = np.zeros(
                self.observation_space.shape,
                dtype=np.float32
            )

        else:

            next_observation = (
                self._get_observation()
            )


        # ====================================================
        # INFO
        # ====================================================

        info = {

            "target_weights":
                target_weights.copy(),

            "pre_trade_weights":
                pre_trade_weights.copy(),

            "actual_weights":
                post_return_weights.copy(),

            "gross_return":
                gross_return,

            "transaction_cost":
                transaction_cost,

            "net_return":
                net_return,

            "turnover":
                turnover,

            "portfolio_value":
                self.portfolio_value
        }


        return (
            next_observation,
            reward,
            terminated,
            truncated,
            info
        )


    # ========================================================
    # HISTORY
    # ========================================================

    def get_history(self):

        return pd.DataFrame(
            self.history
        )


# ============================================================
# DISPLAY CONFIGURATION
# ============================================================

print(
    "\nCorrected PPOPortfolioEnv loaded."
)

print(
    "Historical-return features:",
    PPO_LOOKBACK * N_ASSETS
)

print(
    "Current-weight features:",
    N_ASSETS
)

print(
    "Total observation dimension:",
    PPO_LOOKBACK * N_ASSETS
    + N_ASSETS
)

print(
    "Action dimension:",
    N_ASSETS
)

print(
    "Action range: [-1, 1]"
)

print(
    "\nTraining normalization statistics:"
)

print(
    pd.DataFrame({
        "Mean": PPO_FEATURE_MEAN,
        "Std": PPO_FEATURE_STD
    }).to_string()
)


# Notebook cell 644
# ============================================================
# 09.9.2 -- CORRECTED PPO ENVIRONMENT VALIDATION
# ============================================================

print("=" * 80)
print("09.9.2 -- CORRECTED PPO ENVIRONMENT VALIDATION")
print("=" * 80)


# ============================================================
# STANDARDIZE TRAINING OBSERVATIONS
#
# PPO_FEATURE_MEAN and PPO_FEATURE_STD were calculated
# ONLY from training data in 09.9.1.
# ============================================================

train_raw_returns = (
    train_returns[
        RL_ASSETS
    ].astype(float)
)


train_observation_returns = (
    (
        train_raw_returns
        - PPO_FEATURE_MEAN
    )
    / PPO_FEATURE_STD
)


# ============================================================
# CREATE TRAINING ENVIRONMENT
# ============================================================

ppo_train_env_raw = PPOPortfolioEnv(

    returns=(
        train_raw_returns.values
    ),

    observation_returns=(
        train_observation_returns.values
    ),

    lookback=PPO_LOOKBACK,

    transaction_cost=PPO_TRANSACTION_COST,

    dates=train_returns.index
)


# ============================================================
# GYMNASIUM VALIDATION
# ============================================================

check_env(
    ppo_train_env_raw,
    warn=True
)


print(
    "\nGymnasium environment check: PASS"
)


# ============================================================
# RESET
# ============================================================

observation, info = (
    ppo_train_env_raw.reset(
        seed=PPO_SEED
    )
)


expected_observation_dimension = (
    PPO_LOOKBACK * N_ASSETS
    + N_ASSETS
)


print(
    "\nObservation shape:",
    observation.shape
)

print(
    "Expected shape:",
    (
        expected_observation_dimension,
    )
)


# ============================================================
# RANDOM ACTION
# ============================================================

random_action = (
    ppo_train_env_raw.action_space.sample()
)


(
    next_observation,
    reward,
    terminated,
    truncated,
    info
) = ppo_train_env_raw.step(
    random_action
)


target_weights = (
    info["target_weights"]
)

actual_weights = (
    info["actual_weights"]
)

pre_trade_weights = (
    info["pre_trade_weights"]
)


# ============================================================
# DISPLAY
# ============================================================

print(
    "\nAction minimum:",
    random_action.min()
)

print(
    "Action maximum:",
    random_action.max()
)

print(
    "Target weight sum:",
    target_weights.sum()
)

print(
    "Minimum target weight:",
    target_weights.min()
)

print(
    "Pre-trade weight sum:",
    pre_trade_weights.sum()
)

print(
    "Post-return weight sum:",
    actual_weights.sum()
)

print(
    "Turnover:",
    info["turnover"]
)

print(
    "Transaction cost:",
    info["transaction_cost"]
)

print(
    "Reward:",
    reward
)


# ============================================================
# VALIDATION CHECKS
# ============================================================

validation_checks = {

    "Observation dimension correct":
        observation.shape
        == (
            expected_observation_dimension,
        ),

    "Observation finite":
        np.isfinite(
            observation
        ).all(),

    "Action minimum >= -1":
        random_action.min()
        >= -1.0 - 1e-6,

    "Action maximum <= 1":
        random_action.max()
        <= 1.0 + 1e-6,

    "Target weights sum to 1":
        np.isclose(
            target_weights.sum(),
            1.0,
            atol=1e-8
        ),

    "Target weights non-negative":
        target_weights.min()
        >= -1e-10,

    "Actual weights sum to 1":
        np.isclose(
            actual_weights.sum(),
            1.0,
            atol=1e-8
        ),

    "Actual weights non-negative":
        actual_weights.min()
        >= -1e-10,

    "Turnover non-negative":
        info["turnover"] >= 0,

    "Transaction cost non-negative":
        info["transaction_cost"] >= 0,

    "Reward finite":
        np.isfinite(reward)
}


print(
    "\nVALIDATION CHECKS"
)

for name, passed in (
    validation_checks.items()
):

    print(
        f"{name}:",
        "PASS" if passed else "FAIL"
    )


if not all(
    validation_checks.values()
):

    raise ValueError(
        "Corrected PPO environment validation failed."
    )


print(
    "\nOVERALL PPO ENVIRONMENT STATUS: PASS"
)


# Notebook cell 645
# ============================================================
# 09.9.3 -- CORRECTED PPO TRAINING
# ============================================================

print("=" * 80)
print("09.9.3 -- CORRECTED PPO TRAINING")
print("=" * 80)


# ============================================================
# PREPARE TRAINING DATA
# ============================================================

train_raw_returns = (
    train_returns[
        RL_ASSETS
    ].astype(float)
)


# ------------------------------------------------------------
# IMPORTANT:
#
# Standardization statistics come ONLY from training data.
# ------------------------------------------------------------

train_observation_returns = (
    (
        train_raw_returns
        - PPO_FEATURE_MEAN
    )
    / PPO_FEATURE_STD
)


print(
    "\nTraining raw-return shape:",
    train_raw_returns.shape
)

print(
    "Training observation-return shape:",
    train_observation_returns.shape
)


# ============================================================
# VECTOR ENVIRONMENT
# ============================================================

def make_training_env():

    return PPOPortfolioEnv(

        returns=(
            train_raw_returns.values
        ),

        observation_returns=(
            train_observation_returns.values
        ),

        lookback=PPO_LOOKBACK,

        transaction_cost=PPO_TRANSACTION_COST,

        dates=train_returns.index
    )


ppo_vec_env = DummyVecEnv([
    make_training_env
])


# ============================================================
# PPO MODEL
# ============================================================

ppo_model = PPO(

    policy="MlpPolicy",

    env=ppo_vec_env,

    # More conservative learning rate than the old run
    learning_rate=1e-4,

    # Larger rollout
    n_steps=512,

    batch_size=128,

    n_epochs=10,

    gamma=0.99,

    gae_lambda=0.95,

    clip_range=0.20,

    ent_coef=0.005,

    vf_coef=0.5,

    max_grad_norm=0.5,

    policy_kwargs={
        "net_arch": [
            128,
            128
        ]
    },

    seed=PPO_SEED,

    verbose=1
)


# ============================================================
# TRAINING
# ============================================================

PPO_TOTAL_TIMESTEPS = 250_000


print(
    "\nTraining PPO for:",
    f"{PPO_TOTAL_TIMESTEPS:,}",
    "timesteps"
)

print(
    "Observation dimension:",
    PPO_LOOKBACK * N_ASSETS + N_ASSETS
)

print(
    "Action range: [-1, 1]"
)

print(
    "Learning rate:",
    1e-4
)


ppo_model.learn(
    total_timesteps=PPO_TOTAL_TIMESTEPS
)


# ============================================================
# SAVE MODEL
# ============================================================

PPO_MODEL_PATH = (
    "09_9_3_corrected_ppo_model_v2"
)


ppo_model.save(
    PPO_MODEL_PATH
)


print(
    "\nCorrected PPO model saved:"
)

print(
    PPO_MODEL_PATH
)


# Notebook cell 646
# ============================================================
# 09.9.4 -- CORRECTED PPO TRAINING-PERIOD EVALUATION
# ============================================================

print("=" * 80)
print("09.9.4 -- CORRECTED PPO TRAINING-PERIOD EVALUATION")
print("=" * 80)


# ============================================================
# PREPARE TRAINING DATA
# ============================================================

train_raw_returns = (
    train_returns[
        RL_ASSETS
    ].astype(float)
)


train_observation_returns = (
    (
        train_raw_returns
        - PPO_FEATURE_MEAN
    )
    / PPO_FEATURE_STD
)


# ============================================================
# CREATE EVALUATION ENVIRONMENT
# ============================================================

train_eval_env = PPOPortfolioEnv(

    returns=(
        train_raw_returns.values
    ),

    observation_returns=(
        train_observation_returns.values
    ),

    lookback=PPO_LOOKBACK,

    transaction_cost=PPO_TRANSACTION_COST,

    dates=train_returns.index
)


# ============================================================
# RESET
# ============================================================

observation, info = (
    train_eval_env.reset(
        seed=PPO_SEED
    )
)


done = False


# ============================================================
# DETERMINISTIC EVALUATION
# ============================================================

while not done:

    action, _ = (
        ppo_model.predict(
            observation,
            deterministic=True
        )
    )


    (
        observation,
        reward,
        terminated,
        truncated,
        info
    ) = train_eval_env.step(
        action
    )


    done = (
        terminated
        or truncated
    )


# ============================================================
# HISTORY
# ============================================================

ppo_training_history = (
    train_eval_env.get_history()
)


ppo_training_history[
    "Date"
] = pd.to_datetime(
    ppo_training_history[
        "Date"
    ]
)


print(
    "\nTraining observations evaluated:",
    len(ppo_training_history)
)


# ============================================================
# PERFORMANCE FUNCTION
# ============================================================

def calculate_rl_performance(
    history,
    risk_free_rate=0.05
):

    returns = (
        history[
            "Net_Return"
        ]
        .astype(float)
        .dropna()
    )


    if len(returns) == 0:

        raise ValueError(
            "No valid returns available."
        )


    # --------------------------------------------------------
    # Total return
    # --------------------------------------------------------

    total_return = (
        history[
            "Portfolio_Value"
        ].iloc[-1]
        - 1.0
    )


    n = len(returns)


    # --------------------------------------------------------
    # Annualized return
    # --------------------------------------------------------

    if (
        1.0 + total_return
    ) > 0:

        annualized_return = (
            (1.0 + total_return)
            ** (252 / n)
            - 1.0
        )

    else:

        annualized_return = -1.0


    # --------------------------------------------------------
    # Annualized volatility
    # --------------------------------------------------------

    annualized_volatility = (
        returns.std(ddof=1)
        * np.sqrt(252)
    )


    # --------------------------------------------------------
    # Sharpe ratio
    # --------------------------------------------------------

    if annualized_volatility > 0:

        sharpe = (
            annualized_return
            - risk_free_rate
        ) / annualized_volatility

    else:

        sharpe = np.nan


    # --------------------------------------------------------
    # Maximum drawdown
    # --------------------------------------------------------

    wealth = (
        history[
            "Portfolio_Value"
        ]
    )


    running_max = (
        wealth.cummax()
    )


    drawdown = (
        wealth
        / running_max
        - 1.0
    )


    maximum_drawdown = (
        drawdown.min()
    )


    return {

        "Total_Return":
            total_return,

        "Annualized_Return":
            annualized_return,

        "Annualized_Volatility":
            annualized_volatility,

        "Sharpe_Ratio":
            sharpe,

        "Maximum_Drawdown":
            maximum_drawdown
    }


# ============================================================
# METRICS
# ============================================================

ppo_training_metrics = (
    calculate_rl_performance(
        ppo_training_history,
        PPO_RISK_FREE_RATE
    )
)


print(
    "\n" + "=" * 80
)

print(
    "PPO TRAINING PERFORMANCE"
)

print(
    "=" * 80
)


for key, value in (
    ppo_training_metrics.items()
):

    print(
        f"{key}: {value:.6f}"
    )


print(
    "\nMean turnover:",
    f"{ppo_training_history['Turnover'].mean():.6f}"
)


print(
    "Total transaction cost:",
    f"{ppo_training_history['Transaction_Cost'].sum():.6f}"
)


# Notebook cell 647
# ============================================================
# 09.9.5 -- CORRECTED PPO OUT-OF-SAMPLE EVALUATION
# ============================================================

print("=" * 80)
print("09.9.5 -- CORRECTED PPO OUT-OF-SAMPLE EVALUATION")
print("=" * 80)


# ============================================================
# RAW TRAINING / TEST DATA
# ============================================================

train_raw_returns = (
    train_returns[
        RL_ASSETS
    ].astype(float)
)


test_raw_returns = (
    test_returns[
        RL_ASSETS
    ].astype(float)
)


# ============================================================
# STANDARDIZED OBSERVATION DATA
#
# IMPORTANT:
#
# PPO_FEATURE_MEAN and PPO_FEATURE_STD come ONLY
# from training data.
#
# We do NOT recompute them using test data.
# ============================================================

train_observation_returns = (
    (
        train_raw_returns
        - PPO_FEATURE_MEAN
    )
    / PPO_FEATURE_STD
)


test_observation_returns = (
    (
        test_raw_returns
        - PPO_FEATURE_MEAN
    )
    / PPO_FEATURE_STD
)


# ============================================================
# CONTEXT + TEST
#
# Last 60 training observations provide context.
#
# They are NOT counted as OOS performance.
# ============================================================

ppo_test_returns = pd.concat(

    [
        train_raw_returns.tail(
            PPO_LOOKBACK
        ),

        test_raw_returns
    ],

    axis=0
)


ppo_test_observation_returns = pd.concat(

    [
        train_observation_returns.tail(
            PPO_LOOKBACK
        ),

        test_observation_returns
    ],

    axis=0
)


ppo_test_dates = (
    ppo_test_returns.index
)


# ============================================================
# VALIDATION OF CONTEXT
# ============================================================

expected_context_length = (
    PPO_LOOKBACK
    + len(test_returns)
)


print(
    "Context + test observations:",
    len(ppo_test_returns)
)


print(
    "Expected:",
    expected_context_length
)


print(
    "Actual test observations:",
    len(test_returns)
)


print(
    "Test start:",
    test_returns.index.min()
)


print(
    "Test end:",
    test_returns.index.max()
)


# ============================================================
# CREATE OOS ENVIRONMENT
# ============================================================

ppo_oos_env = PPOPortfolioEnv(

    returns=(
        ppo_test_returns.values
    ),

    observation_returns=(
        ppo_test_observation_returns.values
    ),

    lookback=PPO_LOOKBACK,

    transaction_cost=PPO_TRANSACTION_COST,

    dates=ppo_test_dates
)


# ============================================================
# RESET
# ============================================================

observation, info = (
    ppo_oos_env.reset(
        seed=PPO_SEED
    )
)


done = False


# ============================================================
# FROZEN PPO MODEL
#
# No training occurs here.
# ============================================================

while not done:

    action, _ = (
        ppo_model.predict(
            observation,
            deterministic=True
        )
    )


    (
        observation,
        reward,
        terminated,
        truncated,
        info
    ) = ppo_oos_env.step(
        action
    )


    done = (
        terminated
        or truncated
    )


# ============================================================
# COMPLETE HISTORY
# ============================================================

ppo_oos_history = (
    ppo_oos_env.get_history()
)


ppo_oos_history[
    "Date"
] = pd.to_datetime(
    ppo_oos_history[
        "Date"
    ]
)


# ============================================================
# KEEP ONLY ACTUAL TEST PERIOD
# ============================================================

test_start_date = (
    test_returns.index.min()
)

test_end_date = (
    test_returns.index.max()
)


ppo_oos_history = (
    ppo_oos_history[
        (
            ppo_oos_history[
                "Date"
            ]
            >= test_start_date
        )
        &
        (
            ppo_oos_history[
                "Date"
            ]
            <= test_end_date
        )
    ]
    .reset_index(drop=True)
)


# ============================================================
# OOS LENGTH VALIDATION
# ============================================================

print(
    "\nPPO OOS observations:",
    len(ppo_oos_history)
)


print(
    "Expected:",
    len(test_returns)
)


if len(ppo_oos_history) != len(
    test_returns
):

    raise ValueError(
        "PPO OOS observation count does not "
        "match the test period."
    )


# ============================================================
# DATE VALIDATION
# ============================================================

if (
    ppo_oos_history[
        "Date"
    ].min()
    != test_start_date
):

    raise ValueError(
        "PPO OOS start date does not match "
        "test start date."
    )


if (
    ppo_oos_history[
        "Date"
    ].max()
    != test_end_date
):

    raise ValueError(
        "PPO OOS end date does not match "
        "test end date."
    )


# ============================================================
# PERFORMANCE
# ============================================================

ppo_oos_metrics = (
    calculate_rl_performance(
        ppo_oos_history,
        PPO_RISK_FREE_RATE
    )
)


# ============================================================
# DISPLAY
# ============================================================

print(
    "\n" + "=" * 80
)

print(
    "PPO OUT-OF-SAMPLE PERFORMANCE"
)

print(
    "=" * 80
)


for key, value in (
    ppo_oos_metrics.items()
):

    print(
        f"{key}: {value:.6f}"
    )


print(
    "\nMean turnover:",
    f"{ppo_oos_history['Turnover'].mean():.6f}"
)


print(
    "Total transaction cost:",
    f"{ppo_oos_history['Transaction_Cost'].sum():.6f}"
)


# ============================================================
# OOS WEIGHT CHECK
# ============================================================

target_weight_columns = [

    f"Target_Weight_{asset}"

    for asset in RL_ASSETS
]


target_weight_sums = (
    ppo_oos_history[
        target_weight_columns
    ].sum(axis=1)
)


print(
    "\nMean target-weight sum:",
    f"{target_weight_sums.mean():.10f}"
)


print(
    "Maximum target-weight deviation:",
    f"{np.max(np.abs(target_weight_sums - 1.0)):.12f}"
)


# ============================================================
# SAVE OOS HISTORY
# ============================================================

ppo_oos_history.to_csv(
    "09_9_5_corrected_ppo_oos_history_v2.csv",
    index=False
)


print(
    "\nSaved:"
)

print(
    "09_9_5_corrected_ppo_oos_history_v2.csv"
)


# Notebook cell 648
# ============================================================
# 09.9.6 -- CORRECTED OOS BASELINE STRATEGIES
# ============================================================

print("=" * 80)
print("09.9.6 -- CORRECTED OOS BASELINE STRATEGIES")
print("=" * 80)


# ------------------------------------------------------------
# Helper:
# simulate a target-weight strategy with actual drift
# ------------------------------------------------------------

def simulate_rebalanced_strategy(
    returns,
    target_weights,
    transaction_cost=0.001,
    initial_weights=None
):

    returns = returns[
        RL_ASSETS
    ].copy()

    n_assets_local = len(
        RL_ASSETS
    )

    target_weights = np.asarray(
        target_weights,
        dtype=float
    )

    target_weights = (
        target_weights
        / target_weights.sum()
    )

    if initial_weights is None:

        initial_weights = (
            np.ones(n_assets_local)
            / n_assets_local
        )

    else:

        initial_weights = np.asarray(
            initial_weights,
            dtype=float
        )

        initial_weights = (
            initial_weights
            / initial_weights.sum()
        )


    current_weights = (
        initial_weights.copy()
    )

    portfolio_value = 1.0

    history = []


    for date, row in returns.iterrows():

        asset_returns = (
            row.values.astype(float)
        )


        # ----------------------------------------------------
        # Trade toward target
        # ----------------------------------------------------

        turnover = np.sum(
            np.abs(
                target_weights
                - current_weights
            )
        )


        cost = (
            transaction_cost
            * turnover
        )


        # ----------------------------------------------------
        # Portfolio return
        # ----------------------------------------------------

        gross_return = float(
            np.dot(
                target_weights,
                asset_returns
            )
        )


        # Exact net growth
        net_growth = (
            (1 + gross_return)
            * (1 - cost)
        )


        net_return = (
            net_growth - 1
        )


        portfolio_value *= (
            net_growth
        )


        # ----------------------------------------------------
        # Weight drift
        # ----------------------------------------------------

        denominator = (
            1 + gross_return
        )


        post_return_weights = (

            target_weights
            * (1 + asset_returns)
            / denominator

        )


        post_return_weights = (
            post_return_weights
            / post_return_weights.sum()
        )


        history.append({

            "Date":
                date,

            "Gross_Return":
                gross_return,

            "Transaction_Cost":
                cost,

            "Net_Return":
                net_return,

            "Turnover":
                turnover,

            "Portfolio_Value":
                portfolio_value
        })


        current_weights = (
            post_return_weights
        )


    return pd.DataFrame(
        history
    )


# ------------------------------------------------------------
# Equal Weight
# ------------------------------------------------------------

equal_weight_oos_history = (
    simulate_rebalanced_strategy(

        returns=test_returns,

        target_weights=(
            np.ones(N_ASSETS)
            / N_ASSETS
        ),

        transaction_cost=(
            PPO_TRANSACTION_COST
        )
    )
)


# ------------------------------------------------------------
# Maximum Sharpe
# ------------------------------------------------------------

max_sharpe_oos_history = (
    simulate_rebalanced_strategy(

        returns=test_returns,

        target_weights=(
            max_sharpe_weights_oos
        ),

        transaction_cost=(
            PPO_TRANSACTION_COST
        )
    )
)


# ------------------------------------------------------------
# Minimum Volatility
# ------------------------------------------------------------

min_vol_oos_history = (
    simulate_rebalanced_strategy(

        returns=test_returns,

        target_weights=(
            min_vol_weights_oos
        ),

        transaction_cost=(
            PPO_TRANSACTION_COST
        )
    )
)


# ------------------------------------------------------------
# True Buy & Hold
#
# No rebalancing.
# Initial position is 100% SPY.
# ------------------------------------------------------------

buy_hold_returns = (
    test_returns[
        "SPY"
    ]
)


buy_hold_history = pd.DataFrame({

    "Date":
        buy_hold_returns.index,

    "Gross_Return":
        buy_hold_returns.values,

    "Transaction_Cost":
        np.zeros(
            len(
                buy_hold_returns
            )
        ),

    "Net_Return":
        buy_hold_returns.values,

    "Turnover":
        np.zeros(
            len(
                buy_hold_returns
            )
        )
})


buy_hold_history[
    "Portfolio_Value"
] = (
    1
    + buy_hold_history[
        "Net_Return"
    ]
).cumprod()


# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

baseline_histories = {

    "SPY_Buy_Hold":
        buy_hold_history,

    "Equal_Weight":
        equal_weight_oos_history,

    "Maximum_Sharpe":
        max_sharpe_oos_history,

    "Minimum_Volatility":
        min_vol_oos_history,

    "PPO":
        ppo_oos_history
}


baseline_results = []


for strategy, history in (
    baseline_histories.items()
):

    metrics = (
        calculate_rl_performance(
            history,
            PPO_RISK_FREE_RATE
        )
    )

    metrics[
        "Strategy"
    ] = strategy

    metrics[
        "Mean_Turnover"
    ] = history[
        "Turnover"
    ].mean()

    metrics[
        "Total_Transaction_Cost"
    ] = history[
        "Transaction_Cost"
    ].sum()

    baseline_results.append(
        metrics
    )


rl_oos_results = pd.DataFrame(
    baseline_results
)


rl_oos_results = (
    rl_oos_results[
        [
            "Strategy",
            "Total_Return",
            "Annualized_Return",
            "Annualized_Volatility",
            "Sharpe_Ratio",
            "Maximum_Drawdown",
            "Mean_Turnover",
            "Total_Transaction_Cost"
        ]
    ]
    .sort_values(
        "Sharpe_Ratio",
        ascending=False
    )
    .reset_index(drop=True)
)


print(
    "\n" + "=" * 80
)

print(
    "CORRECTED OOS RL / BASELINE PERFORMANCE"
)

print(
    "=" * 80
)


print(
    rl_oos_results.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# Notebook cell 649
# ============================================================
# 09.9.7 -- PPO VS BASELINE STRATEGIES
# ============================================================

print("=" * 80)
print("09.9.7 -- PPO VS BASELINE STRATEGIES")
print("=" * 80)


# ------------------------------------------------------------
# Wealth curves
# ------------------------------------------------------------

plt.figure(
    figsize=(14, 7)
)


for strategy, history in (
    baseline_histories.items()
):

    plt.plot(

        history["Date"],

        history["Portfolio_Value"],

        label=strategy
    )


plt.title(
    "Out-of-Sample Portfolio Performance -- PPO vs Baselines"
)

plt.xlabel(
    "Date"
)

plt.ylabel(
    "Growth of $1"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "09_9_7_ppo_vs_baselines_oos.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# ------------------------------------------------------------
# Sharpe comparison
# ------------------------------------------------------------

plt.figure(
    figsize=(10, 6)
)


plt.bar(

    rl_oos_results[
        "Strategy"
    ],

    rl_oos_results[
        "Sharpe_Ratio"
    ]
)


plt.title(
    "Out-of-Sample Sharpe Ratio -- PPO vs Baselines"
)

plt.xlabel(
    "Strategy"
)

plt.ylabel(
    "Sharpe Ratio"
)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.xticks(
    rotation=20
)

plt.tight_layout()

plt.savefig(
    "09_9_7_ppo_sharpe_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# ------------------------------------------------------------
# Turnover comparison
# ------------------------------------------------------------

turnover_plot = (
    rl_oos_results[
        [
            "Strategy",
            "Mean_Turnover"
        ]
    ]
)


plt.figure(
    figsize=(10, 6)
)


plt.bar(

    turnover_plot[
        "Strategy"
    ],

    turnover_plot[
        "Mean_Turnover"
    ]
)


plt.title(
    "Mean Portfolio Turnover -- PPO vs Baselines"
)

plt.xlabel(
    "Strategy"
)

plt.ylabel(
    "Turnover"
)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.xticks(
    rotation=20
)

plt.tight_layout()

plt.savefig(
    "09_9_7_ppo_turnover_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# Notebook cell 650
# ============================================================
# 09.9.8 -- FINAL PPO VALIDATION AND INTERPRETATION
# ============================================================

print("=" * 80)
print("09.9.8 -- FINAL PPO VALIDATION AND INTERPRETATION")
print("=" * 80)


# ------------------------------------------------------------
# Validation checks
# ------------------------------------------------------------

validation = {}


# PPO OOS length
validation[
    "PPO OOS length matches test period"
] = (
    len(ppo_oos_history)
    == len(test_returns)
)


# PPO dates
validation[
    "PPO OOS starts on test start"
] = (
    ppo_oos_history[
        "Date"
    ].min()
    == test_returns.index.min()
)


validation[
    "PPO OOS ends on test end"
] = (
    ppo_oos_history[
        "Date"
    ].max()
    == test_returns.index.max()
)


# No NaN
validation[
    "PPO OOS returns contain no NaN"
] = (
    not ppo_oos_history[
        "Net_Return"
    ].isna().any()
)


# Portfolio value
validation[
    "PPO portfolio values positive"
] = (
    (
        ppo_oos_history[
            "Portfolio_Value"
        ] > 0
    ).all()
)


# Turnover
validation[
    "PPO turnover non-negative"
] = (
    (
        ppo_oos_history[
            "Turnover"
        ] >= 0
    ).all()
)


# Transaction costs
validation[
    "PPO transaction costs non-negative"
] = (
    (
        ppo_oos_history[
            "Transaction_Cost"
        ] >= 0
    ).all()
)


# Target weights
target_weight_columns = [

    column

    for column in ppo_oos_history.columns

    if column.startswith(
        "Target_Weight_"
    )
]


target_weight_sums = (
    ppo_oos_history[
        target_weight_columns
    ].sum(axis=1)
)


validation[
    "PPO target weights sum to 1"
] = np.allclose(
    target_weight_sums,
    1.0,
    atol=1e-6
)


validation[
    "PPO target weights non-negative"
] = (
    ppo_oos_history[
        target_weight_columns
    ].min().min()
    >= -1e-8
)


# ------------------------------------------------------------
# Print
# ------------------------------------------------------------

print(
    "\nPORTFOLIO VALIDATION CHECKS"
)

for name, passed in (
    validation.items()
):

    print(
        f"{name}:",
        "PASS" if passed else "FAIL"
    )


overall_status = all(
    validation.values()
)


print(
    "\n" + "=" * 80
)

print(
    "OVERALL PPO VALIDATION"
)

print(
    "=" * 80
)


print(
    "STATUS:",
    "PASS"
    if overall_status
    else "REVIEW REQUIRED"
)


# ------------------------------------------------------------
# Winners
# ------------------------------------------------------------

best_sharpe_row = (
    rl_oos_results.loc[
        rl_oos_results[
            "Sharpe_Ratio"
        ].idxmax()
    ]
)


best_return_row = (
    rl_oos_results.loc[
        rl_oos_results[
            "Annualized_Return"
        ].idxmax()
    ]
)


lowest_vol_row = (
    rl_oos_results.loc[
        rl_oos_results[
            "Annualized_Volatility"
        ].idxmin()
    ]
)


print(
    "\n" + "=" * 80
)

print(
    "FINAL OOS WINNERS"
)

print(
    "=" * 80
)


print(
    "Best by Sharpe:",
    best_sharpe_row[
        "Strategy"
    ]
)

print(
    "Sharpe:",
    f"{best_sharpe_row['Sharpe_Ratio']:.4f}"
)


print(
    "\nBest by annualized return:",
    best_return_row[
        "Strategy"
    ]
)

print(
    "Annualized return:",
    f"{best_return_row['Annualized_Return']:.4%}"
)


print(
    "\nLowest volatility:",
    lowest_vol_row[
        "Strategy"
    ]
)

print(
    "Volatility:",
    f"{lowest_vol_row['Annualized_Volatility']:.4%}"
)


# ------------------------------------------------------------
# PPO-specific interpretation
# ------------------------------------------------------------

ppo_row = (
    rl_oos_results[
        rl_oos_results[
            "Strategy"
        ] == "PPO"
    ].iloc[0]
)


print(
    "\n" + "=" * 80
)

print(
    "PPO OUT-OF-SAMPLE RESULT"
)

print(
    "=" * 80
)


print(
    f"PPO annualized return: "
    f"{ppo_row['Annualized_Return']:.4%}"
)

print(
    f"PPO volatility: "
    f"{ppo_row['Annualized_Volatility']:.4%}"
)

print(
    f"PPO Sharpe: "
    f"{ppo_row['Sharpe_Ratio']:.4f}"
)

print(
    f"PPO maximum drawdown: "
    f"{ppo_row['Maximum_Drawdown']:.4%}"
)

print(
    f"PPO mean turnover: "
    f"{ppo_row['Mean_Turnover']:.6f}"
)

print(
    f"PPO total transaction cost: "
    f"{ppo_row['Total_Transaction_Cost']:.6f}"
)


# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

rl_oos_results.to_csv(
    "09_9_8_final_rl_oos_results.csv",
    index=False
)


ppo_oos_history.to_csv(
    "09_9_8_ppo_oos_history.csv",
    index=False
)


ppo_training_history.to_csv(
    "09_9_8_ppo_training_history.csv",
    index=False
)


print(
    "\nSaved:"
)

print(
    "09_9_8_final_rl_oos_results.csv"
)

print(
    "09_9_8_ppo_oos_history.csv"
)

print(
    "09_9_8_ppo_training_history.csv"
)


# Notebook cell 651
# ============================================================
# 09.10 -- FINAL COMPARATIVE ANALYSIS
# ============================================================

print("=" * 80)
print("09.10 -- FINAL COMPARATIVE ANALYSIS")
print("=" * 80)



comparison = rl_oos_results.copy()

comparison = (
    comparison[
        [
            "Strategy",
            "Total_Return",
            "Annualized_Return",
            "Annualized_Volatility",
            "Sharpe_Ratio",
            "Maximum_Drawdown",
            "Mean_Turnover",
            "Total_Transaction_Cost"
        ]
    ]
    .sort_values(
        "Sharpe_Ratio",
        ascending=False
    )
    .reset_index(drop=True)
)

print("\nFINAL OOS COMPARISON")
print("=" * 80)

display(
    comparison.style.format({
        "Total_Return": "{:.2%}",
        "Annualized_Return": "{:.2%}",
        "Annualized_Volatility": "{:.2%}",
        "Sharpe_Ratio": "{:.4f}",
        "Maximum_Drawdown": "{:.2%}",
        "Mean_Turnover": "{:.4f}",
        "Total_Transaction_Cost": "{:.6f}"
    })
)

print("\nNumber of strategies:", len(comparison))

print(
    "PPO appears exactly once:",
    (
        comparison["Strategy"]
        .eq("PPO")
        .sum()
        == 1
    )
)


# Notebook cell 652
# ============================================================
# 09.11 -- PPO GENERALIZATION ANALYSIS
# ============================================================

print("=" * 80)
print("09.11 -- PPO GENERALIZATION ANALYSIS")
print("=" * 80)

ppo_training = {
    "Annualized Return":
        ppo_training_metrics["Annualized_Return"],

    "Annualized Volatility":
        ppo_training_metrics["Annualized_Volatility"],

    "Sharpe Ratio":
        ppo_training_metrics["Sharpe_Ratio"],

    "Maximum Drawdown":
        ppo_training_metrics["Maximum_Drawdown"],

    "Mean Turnover":
        ppo_training_history["Turnover"].mean()
}


ppo_oos = {
    "Annualized Return":
        ppo_oos_metrics["Annualized_Return"],

    "Annualized Volatility":
        ppo_oos_metrics["Annualized_Volatility"],

    "Sharpe Ratio":
        ppo_oos_metrics["Sharpe_Ratio"],

    "Maximum Drawdown":
        ppo_oos_metrics["Maximum_Drawdown"],

    "Mean Turnover":
        ppo_oos_history["Turnover"].mean()
}


generalization = pd.DataFrame({

    "Metric":
        list(ppo_training.keys()),

    "Training":
        list(ppo_training.values()),

    "Out_of_Sample":
        list(ppo_oos.values())
})


display(
    generalization.style.format({
        "Training": "{:.4f}",
        "Out_of_Sample": "{:.4f}"
    })
)


print("\nKEY OBSERVATION")

print(
    "PPO performance deteriorates substantially "
    "when evaluated on previously unseen observations."
)


print(
    f"Sharpe deterioration: "
    f"{ppo_training['Sharpe Ratio']:.4f} -> "
    f"{ppo_oos['Sharpe Ratio']:.4f}"
)


print(
    f"Annualized return deterioration: "
    f"{ppo_training['Annualized Return']:.2%} -> "
    f"{ppo_oos['Annualized Return']:.2%}"
)


# Notebook cell 653
# ============================================================
# 09.12 -- FINAL RESULTS FIGURE
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

strategies = comparison["Strategy"].tolist()

# ------------------------------------------------------------
# Annualized return
# ------------------------------------------------------------
axes[0].bar(
    strategies,
    comparison["Annualized_Return"] * 100
)
axes[0].set_title("Annualized Return")
axes[0].set_ylabel("Return (%)")
axes[0].tick_params(axis="x", rotation=35)
axes[0].grid(axis="y", alpha=0.3)

# ------------------------------------------------------------
# Volatility
# ------------------------------------------------------------
axes[1].bar(
    strategies,
    comparison["Annualized_Volatility"] * 100
)
axes[1].set_title("Annualized Volatility")
axes[1].set_ylabel("Volatility (%)")
axes[1].tick_params(axis="x", rotation=35)
axes[1].grid(axis="y", alpha=0.3)

# ------------------------------------------------------------
# Sharpe ratio
# ------------------------------------------------------------
axes[2].bar(
    strategies,
    comparison["Sharpe_Ratio"]
)
axes[2].axhline(0, linewidth=1)
axes[2].set_title("Sharpe Ratio")
axes[2].set_ylabel("Sharpe Ratio")
axes[2].tick_params(axis="x", rotation=35)
axes[2].grid(axis="y", alpha=0.3)

plt.suptitle(
    "Final Out-of-Sample Portfolio Comparison",
    fontsize=15
)

plt.tight_layout()
plt.show()


# Notebook cell 655
# ============================================================
# 09.14 -- FINAL RESULTS TABLE
# ============================================================

print("=" * 80)
print("09.14 -- FINAL OUT-OF-SAMPLE RESULTS")
print("=" * 80)

final_results = comparison.copy()


final_results = (
    final_results
    .drop_duplicates(subset=["Strategy"], keep="last")
    .reset_index(drop=True)
)

display(
    final_results.style.format({
        "Total_Return": "{:.2%}",
        "Annualized_Return": "{:.2%}",
        "Annualized_Volatility": "{:.2%}",
        "Sharpe_Ratio": "{:.4f}",
        "Maximum_Drawdown": "{:.2%}",
        "Mean_Turnover": "{:.4f}",
        "Total_Transaction_Cost": "{:.6f}"
    })
)

print("\nNumber of strategies evaluated:", len(final_results))
print(
    "PPO appears exactly once:",
    final_results["Strategy"].eq("PPO").sum() == 1
)


# Notebook cell 656
# ============================================================
# 09.15 -- FINAL WINNERS
# ============================================================

print("=" * 80)
print("09.15 -- FINAL WINNERS")
print("=" * 80)

best_sharpe = final_results.loc[
    final_results["Sharpe_Ratio"].idxmax()
]

best_return = final_results.loc[
    final_results["Annualized_Return"].idxmax()
]

lowest_vol = final_results.loc[
    final_results["Annualized_Volatility"].idxmin()
]

lowest_drawdown = final_results.loc[
    final_results["Maximum_Drawdown"].idxmax()
]

print("\nBEST BY SHARPE RATIO")
print("-" * 40)
print(f"Strategy : {best_sharpe['Strategy']}")
print(f"Sharpe   : {best_sharpe['Sharpe_Ratio']:.4f}")

print("\nBEST BY ANNUALIZED RETURN")
print("-" * 40)
print(f"Strategy : {best_return['Strategy']}")
print(f"Return   : {best_return['Annualized_Return']:.2%}")

print("\nLOWEST VOLATILITY")
print("-" * 40)
print(f"Strategy : {lowest_vol['Strategy']}")
print(f"Volatility: {lowest_vol['Annualized_Volatility']:.2%}")

print("\nLOWEST DRAWDOWN")
print("-" * 40)
print(f"Strategy : {lowest_drawdown['Strategy']}")
print(f"Maximum Drawdown: {lowest_drawdown['Maximum_Drawdown']:.2%}")
