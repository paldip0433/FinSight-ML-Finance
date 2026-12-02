"""FinSight experiment: 07_trading_evaluation.
Exported from the executed research notebook.
Requires the original sequential experiment context.
"""


# Notebook cell 618
# ============================================================
# FinSight -- 07.1
# ECONOMIC / TRADING VALUE OF FINAL MODEL
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 80)
print("SECTION 07 -- ECONOMIC / TRADING EVALUATION")
print("=" * 80)


# ============================================================
# 07.1.1 -- PREPARE FINAL TRANSFORMER DATA
# ============================================================

# Use the visualization dataframe created in Section 06.8

trading_df = viz_df.copy()


# ------------------------------------------------------------
# Identify columns
# ------------------------------------------------------------

actual_col = "Actual_Return"
prediction_col = "Transformer"


# ------------------------------------------------------------
# Date handling
# ------------------------------------------------------------

if "Date" in trading_df.columns:

    trading_df["Date"] = pd.to_datetime(
        trading_df["Date"]
    )

    trading_df = trading_df.sort_values(
        "Date"
    ).reset_index(drop=True)


# ------------------------------------------------------------
# Remove invalid observations
# ------------------------------------------------------------

trading_df = trading_df[
    np.isfinite(
        trading_df[actual_col]
    )
    &
    np.isfinite(
        trading_df[prediction_col]
    )
].copy()


print(
    f"\nTest observations: "
    f"{len(trading_df)}"
)


# ============================================================
# 07.1.2 -- GENERATE TRADING SIGNALS
# ============================================================

# Long-only:
# +1 when predicted return > 0
#  0 otherwise

trading_df["Long_Only_Signal"] = np.where(
    trading_df[prediction_col] > 0,
    1,
    0
)


# Long-short:
# +1 when predicted return > 0
# -1 when predicted return < 0

trading_df["Long_Short_Signal"] = np.where(
    trading_df[prediction_col] > 0,
    1,
    -1
)


# Buy-and-hold

trading_df["Buy_Hold_Return"] = (
    trading_df[actual_col]
)


# ============================================================
# 07.1.3 -- STRATEGY RETURNS
# ============================================================

trading_df["Long_Only_Return"] = (

    trading_df["Long_Only_Signal"]
    *
    trading_df[actual_col]
)


trading_df["Long_Short_Return"] = (

    trading_df["Long_Short_Signal"]
    *
    trading_df[actual_col]
)


# Zero-return strategy

trading_df["Zero_Return_Strategy"] = 0.0


# ============================================================
# 07.1.4 -- TRANSACTION COSTS
# ============================================================

# Transaction cost assumption:
# 10 basis points per unit of position change

transaction_cost = 0.001


# Position changes

trading_df["Long_Only_Turnover"] = (

    trading_df["Long_Only_Signal"]
    .diff()
    .abs()
    .fillna(
        abs(
            trading_df[
                "Long_Only_Signal"
            ].iloc[0]
        )
    )
)


trading_df["Long_Short_Turnover"] = (

    trading_df["Long_Short_Signal"]
    .diff()
    .abs()
    .fillna(
        abs(
            trading_df[
                "Long_Short_Signal"
            ].iloc[0]
        )
    )
)


# Costs

trading_df["Long_Only_Cost"] = (

    trading_df["Long_Only_Turnover"]
    *
    transaction_cost
)


trading_df["Long_Short_Cost"] = (

    trading_df["Long_Short_Turnover"]
    *
    transaction_cost
)


# Net returns

trading_df["Long_Only_Net_Return"] = (

    trading_df["Long_Only_Return"]
    -
    trading_df["Long_Only_Cost"]
)


trading_df["Long_Short_Net_Return"] = (

    trading_df["Long_Short_Return"]
    -
    trading_df["Long_Short_Cost"]
)


# ============================================================
# 07.1.5 -- CUMULATIVE WEALTH
# ============================================================

trading_df["Buy_Hold_Wealth"] = (

    (1 + trading_df["Buy_Hold_Return"])
    .cumprod()
)


trading_df["Long_Only_Wealth"] = (

    (1 + trading_df["Long_Only_Net_Return"])
    .cumprod()
)


trading_df["Long_Short_Wealth"] = (

    (1 + trading_df["Long_Short_Net_Return"])
    .cumprod()
)


# ============================================================
# 07.1.6 -- PERFORMANCE FUNCTIONS
# ============================================================

def annualized_return(returns):

    returns = np.asarray(
        returns.dropna()
    )

    n = len(returns)

    if n == 0:
        return np.nan

    cumulative = np.prod(
        1 + returns
    )

    return cumulative ** (
        252 / n
    ) - 1


def annualized_volatility(returns):

    return (
        returns.std(
            ddof=1
        )
        *
        np.sqrt(252)
    )


def sharpe_ratio(returns):

    vol = annualized_volatility(
        returns
    )

    if vol == 0:
        return np.nan

    return (
        annualized_return(
            returns
        )
        /
        vol
    )


def maximum_drawdown(returns):

    wealth = (
        1 + returns
    ).cumprod()

    running_max = (
        wealth.cummax()
    )

    drawdown = (
        wealth / running_max
    ) - 1

    return drawdown.min()


def total_return(returns):

    return (
        np.prod(
            1 + returns.dropna()
        )
        - 1
    )


def win_rate(returns):

    returns = returns.dropna()

    if len(returns) == 0:
        return np.nan

    return (
        returns > 0
    ).mean()


# ============================================================
# 07.1.7 -- STRATEGY PERFORMANCE TABLE
# ============================================================

strategy_returns = {

    "Buy_Hold":
        trading_df[
            "Buy_Hold_Return"
        ],

    "Transformer_Long_Only":
        trading_df[
            "Long_Only_Net_Return"
        ],

    "Transformer_Long_Short":
        trading_df[
            "Long_Short_Net_Return"
        ],

    "Zero_Return":
        trading_df[
            "Zero_Return_Strategy"
        ]
}


performance_rows = []


for name, returns in strategy_returns.items():

    performance_rows.append({

        "Strategy":
            name,

        "Total_Return":
            total_return(
                returns
            ),

        "Annualized_Return":
            annualized_return(
                returns
            ),

        "Annualized_Volatility":
            annualized_volatility(
                returns
            ),

        "Sharpe_Ratio":
            sharpe_ratio(
                returns
            ),

        "Maximum_Drawdown":
            maximum_drawdown(
                returns
            ),

        "Win_Rate":
            win_rate(
                returns
            ),

        "Observations":
            returns.notna().sum()

    })


performance_df = pd.DataFrame(
    performance_rows
)


# ============================================================
# 07.1.8 -- NUMBER OF TRADES
# ============================================================

long_only_trades = (

    trading_df[
        "Long_Only_Turnover"
    ]
    > 0
).sum()


long_short_trades = (

    trading_df[
        "Long_Short_Turnover"
    ]
    > 0
).sum()


print("\n")
print("=" * 80)
print("TRADING STRATEGY PERFORMANCE")
print("=" * 80)

print(
    performance_df.to_string(
        index=False,
        float_format=lambda x:
        f"{x:.6f}"
    )
)


print("\n")
print(
    f"Long-only trades: "
    f"{long_only_trades}"
)

print(
    f"Long-short trades: "
    f"{long_short_trades}"
)


# ============================================================
# 07.1.9 -- MODEL SIGNAL STATISTICS
# ============================================================

positive_predictions = (

    trading_df[
        prediction_col
    ]
    > 0
).sum()


negative_predictions = (

    trading_df[
        prediction_col
    ]
    < 0
).sum()


zero_predictions = (

    trading_df[
        prediction_col
    ]
    == 0
).sum()


print("\n")
print("=" * 80)
print("TRANSFORMER SIGNAL DISTRIBUTION")
print("=" * 80)

print(
    f"Positive predictions: "
    f"{positive_predictions}"
)

print(
    f"Negative predictions: "
    f"{negative_predictions}"
)

print(
    f"Zero predictions: "
    f"{zero_predictions}"
)


# ============================================================
# 07.1.10 -- FIGURE: CUMULATIVE PERFORMANCE
# ============================================================

plt.figure(
    figsize=(15, 7)
)

x_axis = (
    trading_df["Date"]
    if "Date" in trading_df.columns
    else np.arange(
        len(trading_df)
    )
)


plt.plot(
    x_axis,
    trading_df[
        "Buy_Hold_Wealth"
    ],
    label="Buy & Hold SPY",
    linewidth=1.5
)


plt.plot(
    x_axis,
    trading_df[
        "Long_Only_Wealth"
    ],
    label="Transformer Long-Only",
    linewidth=1.5
)


plt.plot(
    x_axis,
    trading_df[
        "Long_Short_Wealth"
    ],
    label="Transformer Long-Short",
    linewidth=1.5
)


plt.title(
    "Cumulative Wealth -- Transformer Trading Strategies"
)

plt.xlabel(
    "Date"
    if "Date" in trading_df.columns
    else "Test Observation"
)

plt.ylabel(
    "Growth of $1"
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()

plt.savefig(
    "07_1_cumulative_strategy_performance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 07.1.11 -- FIGURE: DRAWDOWN
# ============================================================

drawdown_df = pd.DataFrame(index=trading_df.index)


for strategy, return_col in [

    (
        "Buy & Hold",
        "Buy_Hold_Return"
    ),

    (
        "Transformer Long-Only",
        "Long_Only_Net_Return"
    ),

    (
        "Transformer Long-Short",
        "Long_Short_Net_Return"
    )

]:

    wealth = (
        1
        +
        trading_df[
            return_col
        ]
    ).cumprod()

    running_max = (
        wealth.cummax()
    )

    drawdown_df[
        strategy
    ] = (
        wealth / running_max
    ) - 1


plt.figure(
    figsize=(15, 7)
)

for col in drawdown_df.columns:

    plt.plot(
        x_axis,
        drawdown_df[col],
        label=col,
        linewidth=1.2
    )


plt.title(
    "Strategy Drawdown"
)

plt.xlabel(
    "Date"
    if "Date" in trading_df.columns
    else "Test Observation"
)

plt.ylabel(
    "Drawdown"
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()

plt.savefig(
    "07_1_strategy_drawdown.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 07.1.12 -- SAVE RESULTS
# ============================================================

trading_df.to_csv(
    "transformer_trading_strategy_returns.csv",
    index=False
)


performance_df.to_csv(
    "transformer_trading_strategy_performance.csv",
    index=False
)


print("\n")
print("=" * 80)
print("07.1 COMPLETE")
print("=" * 80)

print(
    "\nSaved:"
)

print(
    "transformer_trading_strategy_returns.csv"
)

print(
    "transformer_trading_strategy_performance.csv"
)

print(
    "07_1_cumulative_strategy_performance.png"
)

print(
    "07_1_strategy_drawdown.png"
)


# Notebook cell 619
# ============================================================
# FinSight -- 07.2
# TRADING SIGNAL ROBUSTNESS & THRESHOLD ANALYSIS
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 80)
print("SECTION 07.2 -- TRADING SIGNAL ROBUSTNESS")
print("=" * 80)


# ============================================================
# PREPARE DATA
# ============================================================

df = trading_df.copy()

actual = "Actual_Return"
prediction = "Transformer"


# ============================================================
# THRESHOLDS
# ============================================================

thresholds = [
    0.0000,
    0.0001,
    0.0002,
    0.0003,
    0.0005,
    0.00075,
    0.0010
]


transaction_costs = [
    0.0000,
    0.0005,
    0.0010,
    0.0020
]


# ============================================================
# PERFORMANCE FUNCTION
# ============================================================

def calculate_metrics(returns):

    returns = pd.Series(
        returns
    ).dropna()

    if len(returns) == 0:
        return {
            "Total_Return": np.nan,
            "Annualized_Return": np.nan,
            "Volatility": np.nan,
            "Sharpe": np.nan,
            "Max_Drawdown": np.nan
        }

    wealth = (
        1 + returns
    ).cumprod()

    total_return = (
        wealth.iloc[-1] - 1
    )

    annualized_return = (
        (1 + total_return)
        **
        (252 / len(returns))
        - 1
    )

    volatility = (
        returns.std(ddof=1)
        * np.sqrt(252)
    )

    sharpe = (
        annualized_return / volatility
        if volatility > 0
        else np.nan
    )

    running_max = wealth.cummax()

    drawdown = (
        wealth / running_max
    ) - 1

    max_drawdown = drawdown.min()

    return {
        "Total_Return":
            total_return,

        "Annualized_Return":
            annualized_return,

        "Volatility":
            volatility,

        "Sharpe":
            sharpe,

        "Max_Drawdown":
            max_drawdown
    }


# ============================================================
# THRESHOLD EXPERIMENT
# ============================================================

threshold_results = []


for threshold in thresholds:

    # --------------------------------------------------------
    # Long-only
    # --------------------------------------------------------

    signal = np.where(
        df[prediction] > threshold,
        1,
        0
    )

    turnover = (
        pd.Series(signal)
        .diff()
        .abs()
        .fillna(abs(signal[0]))
    )

    for cost in transaction_costs:

        strategy_return = (
            signal
            *
            df[actual].values
        )

        net_return = (
            strategy_return
            -
            turnover.values
            * cost
        )

        metrics = calculate_metrics(
            net_return
        )

        threshold_results.append({

            "Strategy":
                "Long_Only",

            "Threshold":
                threshold,

            "Transaction_Cost":
                cost,

            "Average_Position":
                np.mean(signal),

            "Trades":
                int(
                    np.sum(
                        turnover > 0
                    )
                ),

            **metrics
        })


    # --------------------------------------------------------
    # Long-short
    # --------------------------------------------------------

    signal_ls = np.where(
        df[prediction] > threshold,
        1,
        np.where(
            df[prediction] < -threshold,
            -1,
            0
        )
    )

    turnover_ls = (
        pd.Series(signal_ls)
        .diff()
        .abs()
        .fillna(
            abs(signal_ls[0])
        )
    )


    for cost in transaction_costs:

        strategy_return_ls = (
            signal_ls
            *
            df[actual].values
        )

        net_return_ls = (
            strategy_return_ls
            -
            turnover_ls.values
            * cost
        )

        metrics = calculate_metrics(
            net_return_ls
        )

        threshold_results.append({

            "Strategy":
                "Long_Short",

            "Threshold":
                threshold,

            "Transaction_Cost":
                cost,

            "Average_Position":
                np.mean(signal_ls),

            "Trades":
                int(
                    np.sum(
                        turnover_ls > 0
                    )
                ),

            **metrics
        })


threshold_df = pd.DataFrame(
    threshold_results
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n")
print("=" * 80)
print("THRESHOLD ROBUSTNESS RESULTS")
print("=" * 80)

print(
    threshold_df.to_string(
        index=False,
        float_format=lambda x:
        f"{x:.6f}"
    )
)


# ============================================================
# BEST STRATEGIES
# ============================================================

best_sharpe = (
    threshold_df
    .sort_values(
        "Sharpe",
        ascending=False
    )
    .iloc[0]
)


best_return = (
    threshold_df
    .sort_values(
        "Total_Return",
        ascending=False
    )
    .iloc[0]
)


print("\n")
print("=" * 80)
print("BEST ROBUSTNESS RESULTS")
print("=" * 80)

print(
    "\nBest Sharpe configuration:"
)

print(
    best_sharpe.to_string()
)


print(
    "\nBest total-return configuration:"
)

print(
    best_return.to_string()
)


# ============================================================
# BUY & HOLD REFERENCE
# ============================================================

buy_hold_metrics = calculate_metrics(
    df[actual]
)


print("\n")
print("=" * 80)
print("BUY & HOLD REFERENCE")
print("=" * 80)

for key, value in buy_hold_metrics.items():

    print(
        f"{key}: {value:.6f}"
    )


# ============================================================
# SHARPE VS THRESHOLD
# ============================================================

plt.figure(
    figsize=(12, 7)
)


for strategy in [
    "Long_Only",
    "Long_Short"
]:

    subset = threshold_df[
        (threshold_df["Strategy"] == strategy)
        &
        (threshold_df["Transaction_Cost"] == 0.001)
    ]

    plt.plot(
        subset["Threshold"],
        subset["Sharpe"],
        marker="o",
        label=strategy
    )


plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)


plt.title(
    "Transformer Trading Sharpe Ratio vs Prediction Threshold"
)

plt.xlabel(
    "Prediction Threshold"
)

plt.ylabel(
    "Sharpe Ratio"
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()

plt.savefig(
    "07_2_sharpe_threshold_robustness.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# TRANSACTION COST SENSITIVITY
# ============================================================

plt.figure(
    figsize=(12, 7)
)


for strategy in [
    "Long_Only",
    "Long_Short"
]:

    subset = threshold_df[
        (threshold_df["Strategy"] == strategy)
        &
        (threshold_df["Threshold"] == 0.0000)
    ]

    plt.plot(
        subset["Transaction_Cost"],
        subset["Total_Return"],
        marker="o",
        label=strategy
    )


plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)


plt.title(
    "Trading Return Sensitivity to Transaction Costs"
)

plt.xlabel(
    "Transaction Cost"
)

plt.ylabel(
    "Total Return"
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()

plt.savefig(
    "07_2_transaction_cost_sensitivity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# SAVE
# ============================================================

threshold_df.to_csv(
    "transformer_trading_threshold_robustness.csv",
    index=False
)


print("\n")
print("=" * 80)
print("07.2 COMPLETE")
print("=" * 80)

print(
    "\nSaved:"
)

print(
    "transformer_trading_threshold_robustness.csv"
)

print(
    "07_2_sharpe_threshold_robustness.png"
)

print(
    "07_2_transaction_cost_sensitivity.png"
)


# Notebook cell 620
print("=" * 80)
print("SECTION 07.3 -- TRADING PERFORMANCE BY VIX REGIME")
print("=" * 80)


# ============================================================
# PREPARE DATA
# ============================================================

df = trading_df.copy()

actual_col = "Actual_Return"
prediction_col = "Transformer"

# ------------------------------------------------------------
# Merge VIX data from master_df into df
# ------------------------------------------------------------

vix_from_master_df = master_df[['VIX']].copy()
vix_from_master_df.index = pd.to_datetime(vix_from_master_df.index)
df = df.set_index('Date').join(vix_from_master_df, how='left').reset_index()

# ------------------------------------------------------------
# Find VIX column
# ------------------------------------------------------------

possible_vix_columns = [
    "VIX",
    "VIX_close",
    "VIX_Close",
    "vix",
    "VIX_Level"
]

vix_col = None

for col in possible_vix_columns:

    if col in df.columns:

        vix_col = col
        break


if vix_col is None:

    raise ValueError(
        "No VIX column found in trading_df."
    )


print(
    f"\nUsing VIX column: {vix_col}"
)


# ============================================================
# CREATE VIX REGIMES
# ============================================================

low_threshold = df[
    vix_col
].quantile(1 / 3)

high_threshold = df[
    vix_col
].quantile(2 / 3)


df["VIX_Regime"] = pd.cut(
    df[vix_col],
    bins=[
        -np.inf,
        low_threshold,
        high_threshold,
        np.inf
    ],
    labels=[
        "Low VIX",
        "Medium VIX",
        "High VIX"
    ]
)


print("\n")
print("=" * 80)
print("VIX THRESHOLDS")
print("=" * 80)

print(
    f"Low VIX threshold: "
    f"{low_threshold:.4f}"
)

print(
    f"High VIX threshold: "
    f"{high_threshold:.4f}"
)


# ============================================================
# FIXED TRADING SIGNAL
# ============================================================

# IMPORTANT:
# Do NOT optimize this threshold using the test set.
#
# We use zero as the primary economic signal:
#
# predicted return > 0 -> long
# predicted return <= 0 -> cash

df["Trading_Signal"] = np.where(
    df[prediction_col] > 0,
    1,
    0
)


# ============================================================
# TRANSACTION COST
# ============================================================

transaction_cost = 0.001


df["Turnover"] = (
    df["Trading_Signal"]
    .diff()
    .abs()
    .fillna(
        abs(
            df[
                "Trading_Signal"
            ].iloc[0]
        )
    )
)


df["Gross_Strategy_Return"] = (

    df["Trading_Signal"]
    *
    df[actual_col]
)


df["Transaction_Cost"] = (

    df["Turnover"]
    *
    transaction_cost
)


df["Net_Strategy_Return"] = (

    df["Gross_Strategy_Return"]
    -
    df["Transaction_Cost"]
)


# ============================================================
# PERFORMANCE FUNCTION
# ============================================================

def regime_metrics(returns):

    returns = pd.Series(
        returns
    ).dropna()

    if len(returns) == 0:

        return {

            "Observations": 0,
            "Total_Return": np.nan,
            "Annualized_Return": np.nan,
            "Volatility": np.nan,
            "Sharpe": np.nan,
            "Max_Drawdown": np.nan,
            "Win_Rate": np.nan
        }


    wealth = (
        1 + returns
    ).cumprod()


    total_return = (
        wealth.iloc[-1] - 1
    )


    annualized_return = (
        (1 + total_return)
        **
        (252 / len(returns))
        - 1
    )


    volatility = (
        returns.std(
            ddof=1
        )
        *
        np.sqrt(252)
    )


    sharpe = (

        annualized_return
        /
        volatility

        if volatility > 0

        else np.nan
    )


    running_max = (
        wealth.cummax()
    )


    drawdown = (
        wealth
        /
        running_max
    ) - 1


    max_drawdown = (
        drawdown.min()
    )


    win_rate = (
        returns > 0
    ).mean()


    return {

        "Observations":
            len(returns),

        "Total_Return":
            total_return,

        "Annualized_Return":
            annualized_return,

        "Volatility":
            volatility,

        "Sharpe":
            sharpe,

        "Max_Drawdown":
            max_drawdown,

        "Win_Rate":
            win_rate
    }


# ============================================================
# REGIME PERFORMANCE
# ============================================================

regime_results = []


for regime in [
    "Low VIX",
    "Medium VIX",
    "High VIX"
]:

    subset = df[
        df["VIX_Regime"] == regime
    ]


    strategy_returns = (
        subset[
            "Net_Strategy_Return"
        ]
    )


    buy_hold_returns = (
        subset[
            actual_col
        ]
    )


    strategy_stats = regime_metrics(
        strategy_returns
    )


    buy_hold_stats = regime_metrics(
        buy_hold_returns
    )


    regime_results.append({

        "VIX_Regime":
            regime,

        "Observations":
            len(subset),

        "Average_VIX":
            subset[vix_col].mean(),

        "Strategy_Total_Return":
            strategy_stats[
                "Total_Return"
            ],

        "Strategy_Annualized_Return":
            strategy_stats[
                "Annualized_Return"
            ],

        "Strategy_Volatility":
            strategy_stats[
                "Volatility"
            ],

        "Strategy_Sharpe":
            strategy_stats[
                "Sharpe"
            ],

        "Strategy_Max_Drawdown":
            strategy_stats[
                "Max_Drawdown"
            ],

        "Strategy_Win_Rate":
            strategy_stats[
                "Win_Rate"
            ],

        "Buy_Hold_Total_Return":
            buy_hold_stats[
                "Total_Return"
            ],

        "Buy_Hold_Sharpe":
            buy_hold_stats[
                "Sharpe"
            ]
    })


regime_df = pd.DataFrame(
    regime_results
)


# ============================================================
# DISPLAY
# ============================================================

print("\n")
print("=" * 80)
print("TRANSFORMER TRADING PERFORMANCE BY VIX REGIME")
print("=" * 80)

print(
    regime_df.to_string(
        index=False,
        float_format=lambda x:
        f"{x:.6f}"
    )
)


# ============================================================
# SIGNAL ACTIVITY BY REGIME
# ============================================================

signal_activity = (
    df
    .groupby(
        "VIX_Regime",
        observed=True
    )
    .agg(

        Observations=(
            "Trading_Signal",
            "count"
        ),

        Long_Days=(
            "Trading_Signal",
            "sum"
        ),

        Average_VIX=(
            vix_col,
            "mean"
        ),

        Mean_Actual_Return=(
            actual_col,
            "mean"
        ),

        Mean_Predicted_Return=(
            prediction_col,
            "mean"
        )
    )
    .reset_index()
)


signal_activity[
    "Long_Exposure"
] = (

    signal_activity[
        "Long_Days"
    ]
    /
    signal_activity[
        "Observations"
    ]
)


print("\n")
print("=" * 80)
print("SIGNAL ACTIVITY BY VIX REGIME")
print("=" * 80)

print(
    signal_activity.to_string(
        index=False,
        float_format=lambda x:
        f"{x:.6f}"
    )
)


# ============================================================
# CUMULATIVE PERFORMANCE BY REGIME
# ============================================================

df["Strategy_Wealth"] = (

    1
    +
    df[
        "Net_Strategy_Return"
    ]
).cumprod()


df["Buy_Hold_Wealth"] = (

    1
    +
    df[
        actual_col
    ]
).cumprod()


# ============================================================
# SAVE
# ============================================================

regime_df.to_csv(
    "transformer_trading_vix_regime_performance.csv",
    index=False
)


signal_activity.to_csv(
    "transformer_signal_vix_regime_activity.csv",
    index=False
)


print("\n")
print("=" * 80)
print("07.3 COMPLETE")
print("=" * 80)

print(
    "\nSaved:"
)

print(
    "transformer_trading_vix_regime_performance.csv"
)

print(
    "transformer_signal_vix_regime_activity.csv"
)


# Notebook cell 621
# ============================================================
# SECTION 07.4 -- TRADING ROBUSTNESS
# THRESHOLD x TRANSACTION COST
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 80)
print("SECTION 07.4 -- TRADING ROBUSTNESS ANALYSIS")
print("=" * 80)


df = trading_df.copy()

actual_col = "Actual_Return"
prediction_col = "Transformer"


# ============================================================
# PERFORMANCE FUNCTION
# ============================================================

def calculate_strategy_metrics(
    returns,
    signals
):

    returns = pd.Series(
        returns
    ).fillna(0)

    signals = pd.Series(
        signals
    ).fillna(0)


    wealth = (
        1 + returns
    ).cumprod()


    total_return = (
        wealth.iloc[-1] - 1
    )


    annualized_return = (
        (1 + total_return)
        **
        (252 / len(returns))
        - 1
    )


    volatility = (
        returns.std(ddof=1)
        * np.sqrt(252)
    )


    sharpe = (
        annualized_return / volatility
        if volatility > 0
        else np.nan
    )


    running_max = (
        wealth.cummax()
    )


    drawdown = (
        wealth / running_max
    ) - 1


    max_drawdown = (
        drawdown.min()
    )


    win_rate = (
        returns > 0
    ).mean()


    turnover = (
        signals.diff()
        .abs()
        .fillna(abs(signals.iloc[0]))
    )


    trades = (
        turnover > 0
    ).sum()


    return {

        "Total_Return":
            total_return,

        "Annualized_Return":
            annualized_return,

        "Volatility":
            volatility,

        "Sharpe":
            sharpe,

        "Max_Drawdown":
            max_drawdown,

        "Win_Rate":
            win_rate,

        "Trades":
            trades
    }


# ============================================================
# EXPERIMENT GRID
# ============================================================

thresholds = [
    0.0000,
    0.0001,
    0.0002,
    0.0003,
    0.0005,
    0.00075,
    0.0010
]


transaction_costs = [
    0.0000,
    0.0005,
    0.0010,
    0.0020
]


results = []


# ============================================================
# RUN EXPERIMENT
# ============================================================

for threshold in thresholds:

    for cost in transaction_costs:

        # Long-only signal
        signal = np.where(
            df[prediction_col] > threshold,
            1,
            0
        )


        turnover = (
            pd.Series(signal)
            .diff()
            .abs()
            .fillna(
                abs(signal[0])
            )
        )


        gross_returns = (
            signal
            *
            df[actual_col].values
        )


        net_returns = (
            gross_returns
            -
            turnover.values
            * cost
        )


        metrics = calculate_strategy_metrics(
            net_returns,
            signal
        )


        results.append({

            "Strategy":
                "Long_Only",

            "Threshold":
                threshold,

            "Transaction_Cost":
                cost,

            **metrics
        })


# ============================================================
# LONG-SHORT ROBUSTNESS
# ============================================================

for threshold in thresholds:

    for cost in transaction_costs:

        prediction = (
            df[prediction_col]
            .values
        )


        signal = np.where(

            prediction > threshold,
            1,

            np.where(
                prediction < -threshold,
                -1,
                0
            )
        )


        turnover = (
            pd.Series(signal)
            .diff()
            .abs()
            .fillna(
                abs(signal[0])
            )
        )


        gross_returns = (
            signal
            *
            df[actual_col].values
        )


        net_returns = (
            gross_returns
            -
            turnover.values
            * cost
        )


        metrics = calculate_strategy_metrics(
            net_returns,
            signal
        )


        results.append({

            "Strategy":
                "Long_Short",

            "Threshold":
                threshold,

            "Transaction_Cost":
                cost,

            **metrics
        })


robustness_df = pd.DataFrame(
    results
)


# ============================================================
# DISPLAY
# ============================================================

print("\n")
print("=" * 80)
print("TRADING ROBUSTNESS RESULTS")
print("=" * 80)

print(
    robustness_df.to_string(
        index=False,
        float_format=lambda x:
        f"{x:.6f}"
    )
)


# ============================================================
# SAVE
# ============================================================

robustness_df.to_csv(
    "transformer_trading_robustness.csv",
    index=False
)


# ============================================================
# BEST SHARPE -- DESCRIPTIVE ONLY
# ============================================================

best_sharpe = (
    robustness_df
    .loc[
        robustness_df["Sharpe"].idxmax()
    ]
)


print("\n")
print("=" * 80)
print("DESCRIPTIVE BEST SHARPE CONFIGURATION")
print("=" * 80)

print(
    best_sharpe.to_string()
)


# ============================================================
# PLOT: SHARPE VS THRESHOLD
# ============================================================

for strategy in [
    "Long_Only",
    "Long_Short"
]:

    subset = robustness_df[
        (
            robustness_df["Strategy"]
            == strategy
        )
        &
        (
            robustness_df[
                "Transaction_Cost"
            ] == 0.001
        )
    ]


    plt.figure(
        figsize=(10, 6)
    )


    plt.plot(
        subset["Threshold"],
        subset["Sharpe"],
        marker="o"
    )


    plt.axhline(
        0,
        linestyle="--"
    )


    plt.xlabel(
        "Prediction Threshold"
    )

    plt.ylabel(
        "Sharpe Ratio"
    )

    plt.title(
        f"{strategy}: Sharpe Ratio vs Prediction Threshold"
    )


    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()


    filename = (
        f"07_4_{strategy.lower()}_"
        "threshold_sharpe.png"
    )


    plt.savefig(
        filename,
        dpi=300
    )

    plt.show()


print("\n")
print("=" * 80)
print("07.4 COMPLETE")
print("=" * 80)

print(
    "Saved: transformer_trading_robustness.csv"
)


# Notebook cell 622
# =============================================================================
# 07.5 -- FINAL ECONOMIC EVALUATION
# =============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 80)
print("07.5 -- FINAL ECONOMIC EVALUATION")
print("=" * 80)


# =============================================================================
# 1. LOAD AVAILABLE FINAL RESULTS
# =============================================================================

print("\nLoading final model and trading results...")


# Final deep-learning comparison
deep_learning_file = "final_deep_learning_performance.csv"

if os.path.exists(deep_learning_file):
    dl_df = pd.read_csv(deep_learning_file)
    print(f"Loaded: {deep_learning_file}")
else:
    dl_df = None
    print(f"WARNING: {deep_learning_file} not found.")


# Trading robustness
robustness_file = "transformer_trading_robustness.csv"

if os.path.exists(robustness_file):
    robustness_df = pd.read_csv(robustness_file)
    print(f"Loaded: {robustness_file}")
else:
    robustness_df = None
    print(f"WARNING: {robustness_file} not found.")


# =============================================================================
# 2. DISPLAY DEEP-LEARNING PERFORMANCE
# =============================================================================

print("\n")
print("=" * 80)
print("FINAL DEEP-LEARNING PERFORMANCE")
print("=" * 80)

if dl_df is not None:
    print(
        dl_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )


# =============================================================================
# 3. BEST ROBUST TRADING CONFIGURATION
# =============================================================================

if robustness_df is not None:

    print("\n")
    print("=" * 80)
    print("ROBUSTNESS ANALYSIS")
    print("=" * 80)

    # Best Sharpe among configurations with non-negative return
    profitable = robustness_df[
        robustness_df["Total_Return"] > 0
    ].copy()

    if len(profitable) > 0:

        best_robust = profitable.loc[
            profitable["Sharpe"].idxmax()
        ]

        print("\nBEST PROFITABLE SHARPE CONFIGURATION")
        print("-" * 80)

        print(
            best_robust.to_string()
        )

    else:

        best_robust = None

        print(
            "No profitable configuration found."
        )


# =============================================================================
# 4. TRANSACTION-COST SENSITIVITY
# =============================================================================

if robustness_df is not None:

    print("\n")
    print("=" * 80)
    print("TRANSACTION-COST SENSITIVITY -- LONG ONLY")
    print("=" * 80)

    long_only = robustness_df[
        robustness_df["Strategy"]
        == "Long_Only"
    ].copy()

    # Focus on the main threshold
    threshold_focus = 0.0005

    cost_sensitivity = long_only[
        np.isclose(
            long_only["Threshold"],
            threshold_focus
        )
    ].copy()

    print(
        cost_sensitivity[
            [
                "Threshold",
                "Transaction_Cost",
                "Total_Return",
                "Annualized_Return",
                "Volatility",
                "Sharpe",
                "Max_Drawdown",
                "Trades"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )


# =============================================================================
# 5. FINAL ECONOMIC SUMMARY
# =============================================================================

economic_rows = []


# -------------------------------------------------------------------------
# Buy & Hold
# -------------------------------------------------------------------------

# These are the final Buy & Hold values already obtained in Section 07.
buy_hold = {
    "Model": "Buy_Hold",
    "Total_Return": 0.377593,
    "Annualized_Return": 0.148237,
    "Volatility": 0.161845,
    "Sharpe": 0.915922,
    "Max_Drawdown": -0.192090,
    "Win_Rate": 0.570205
}

economic_rows.append(
    buy_hold
)


# -------------------------------------------------------------------------
# Zero return
# -------------------------------------------------------------------------

economic_rows.append({

    "Model":
        "Zero_Return",

    "Total_Return":
        0.0,

    "Annualized_Return":
        0.0,

    "Volatility":
        0.0,

    "Sharpe":
        np.nan,

    "Max_Drawdown":
        0.0,

    "Win_Rate":
        0.0
})


# -------------------------------------------------------------------------
# Transformer trading strategies
# -------------------------------------------------------------------------

if robustness_df is not None:

    # Main zero-cost threshold = 0.0005
    selected = robustness_df[
        np.isclose(
            robustness_df["Threshold"],
            0.0005
        )
        &
        np.isclose(
            robustness_df["Transaction_Cost"],
            0.0
        )
    ].copy()


    for _, row in selected.iterrows():

        strategy_name = (
            "Transformer_"
            + row["Strategy"]
        )

        economic_rows.append({

            "Model":
                strategy_name,

            "Total_Return":
                row["Total_Return"],

            "Annualized_Return":
                row["Annualized_Return"],

            "Volatility":
                row["Volatility"],

            "Sharpe":
                row["Sharpe"],

            "Max_Drawdown":
                row["Max_Drawdown"],

            "Win_Rate":
                row["Win_Rate"]
        })


economic_summary = pd.DataFrame(
    economic_rows
)


# =============================================================================
# 6. DISPLAY FINAL ECONOMIC TABLE
# =============================================================================

print("\n")
print("=" * 80)
print("FINAL ECONOMIC PERFORMANCE SUMMARY")
print("=" * 80)

print(
    economic_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# =============================================================================
# 7. IDENTIFY ECONOMIC WINNERS
# =============================================================================

print("\n")
print("=" * 80)
print("ECONOMIC PERFORMANCE LEADERS")
print("=" * 80)


best_return = economic_summary.loc[
    economic_summary["Total_Return"].idxmax()
]

best_sharpe = economic_summary.loc[
    economic_summary["Sharpe"].idxmax()
]

best_drawdown = economic_summary.loc[
    economic_summary["Max_Drawdown"].idxmax()
]


print(
    f"Best total return: "
    f"{best_return['Model']}"
)

print(
    f"Best Sharpe ratio: "
    f"{best_sharpe['Model']}"
)

print(
    f"Lowest maximum drawdown: "
    f"{best_drawdown['Model']}"
)


# =============================================================================
# 8. SAVE FINAL ECONOMIC SUMMARY
# =============================================================================

economic_summary.to_csv(
    "final_economic_evaluation.csv",
    index=False
)

print(
    "\nSaved: final_economic_evaluation.csv"
)


# =============================================================================
# 9. PLOT — TOTAL RETURN
# =============================================================================

plt.figure(
    figsize=(10, 6)
)

plt.bar(
    economic_summary["Model"],
    economic_summary["Total_Return"]
)

plt.axhline(
    0,
    linestyle="--"
)

plt.ylabel(
    "Total Return"
)

plt.xlabel(
    "Strategy"
)

plt.title(
    "Final Economic Performance -- Total Return"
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
    "07_5_final_total_return_comparison.png",
    dpi=300
)

plt.show()


# =============================================================================
# 10. PLOT -- SHARPE RATIO
# =============================================================================

sharpe_plot = economic_summary.dropna(
    subset=["Sharpe"]
)

plt.figure(
    figsize=(10, 6)
)

plt.bar(
    sharpe_plot["Model"],
    sharpe_plot["Sharpe"]
)

plt.axhline(
    0,
    linestyle="--"
)

plt.ylabel(
    "Sharpe Ratio"
)

plt.xlabel(
    "Strategy"
)

plt.title(
    "Final Economic Performance -- Sharpe Ratio"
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
    "07_5_final_sharpe_comparison.png",
    dpi=300
)

plt.show()


# =============================================================================
# 11. FINAL INTERPRETATION
# =============================================================================

print("\n")
print("=" * 80)
print("FINAL ECONOMIC INTERPRETATION")
print("=" * 80)

print(
    """
1. Buy-and-hold provides the strongest absolute portfolio growth.

2. The Transformer forecasting model produces a useful directional
   signal, but its forecasting advantage does not automatically translate
   into superior portfolio performance.

3. The Transformer Long-Only strategy is economically more stable than
   the Long-Short strategy.

4. The Long-Short strategy performs poorly because negative Transformer
   predictions do not provide sufficiently reliable short signals.

5. Transaction-cost analysis is important because the trading strategy
   remains profitable under moderate transaction costs, but performance
   deteriorates as costs increase.

6. The economic results should therefore be interpreted separately from
   point-forecast accuracy.

7. The final model may be useful as a directional/risk-management signal
   rather than as a replacement for passive buy-and-hold investing.
"""
)


print("\n")
print("=" * 80)
print("07.5 COMPLETE")
print("=" * 80)

print("Saved:")
print("  final_economic_evaluation.csv")
print("  07_5_final_total_return_comparison.png")
print("  07_5_final_sharpe_comparison.png")


# Notebook cell 623
# =============================================================================
# SECTION 07.6 -- STATISTICAL COMPARISON OF TRADING STRATEGIES
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats

print("=" * 80)
print("07.6 -- STATISTICAL COMPARISON OF TRADING STRATEGIES")
print("=" * 80)


# =============================================================================
# 1. PREPARE FINAL TEST DATA
# =============================================================================

df = trading_df.copy()

actual = pd.Series(
    df["Actual_Return"].values,
    index=df.index,
    name="Actual_Return"
)

prediction = pd.Series(
    df["Transformer"].values,
    index=df.index,
    name="Transformer"
)

print("\nTest observations:", len(df))


# =============================================================================
# 2. CONSTRUCT FINAL TRADING SIGNALS
# =============================================================================

threshold = 0.0005


# -------------------------------------------------------------------------
# Buy & Hold
# -------------------------------------------------------------------------

buy_hold_returns = actual.copy()


# -------------------------------------------------------------------------
# Transformer Long-Only
# -------------------------------------------------------------------------

long_only_signal = (
    prediction > threshold
).astype(int)


long_only_returns = (
    long_only_signal
    * actual
)


# -------------------------------------------------------------------------
# Transformer Long-Short
# -------------------------------------------------------------------------

long_short_signal = np.where(
    prediction > threshold,
    1,
    np.where(
        prediction < -threshold,
        -1,
        0
    )
)


long_short_signal = pd.Series(
    long_short_signal,
    index=df.index
)


long_short_returns = (
    long_short_signal
    * actual
)


# =============================================================================
# 3. TRANSACTION-COST ADJUSTED RETURNS
# =============================================================================

transaction_cost = 0.001


long_only_turnover = (
    long_only_signal
    .diff()
    .abs()
    .fillna(
        abs(long_only_signal.iloc[0])
    )
)


long_short_turnover = (
    long_short_signal
    .diff()
    .abs()
    .fillna(
        abs(long_short_signal.iloc[0])
    )
)


long_only_net = (
    long_only_returns
    -
    transaction_cost
    * long_only_turnover
)


long_short_net = (
    long_short_returns
    -
    transaction_cost
    * long_short_turnover
)


# =============================================================================
# 4. BASIC DAILY STATISTICS
# =============================================================================

strategy_returns = pd.DataFrame({

    "Buy_Hold":
        buy_hold_returns,

    "Transformer_Long_Only":
        long_only_net,

    "Transformer_Long_Short":
        long_short_net
})


print("\n")
print("=" * 80)
print("DAILY RETURN STATISTICS")
print("=" * 80)

daily_stats = pd.DataFrame({

    "Mean":
        strategy_returns.mean(),

    "Median":
        strategy_returns.median(),

    "Std":
        strategy_returns.std(),

    "Minimum":
        strategy_returns.min(),

    "Maximum":
        strategy_returns.max(),

    "Positive_Days":
        (strategy_returns > 0).sum(),

    "Negative_Days":
        (strategy_returns < 0).sum()
})


print(
    daily_stats.to_string(
        float_format=lambda x: f"{x:.8f}"
    )
)


# =============================================================================
# 5. BUY & HOLD VS TRANSFORMER LONG-ONLY
# =============================================================================

bh = strategy_returns[
    "Buy_Hold"
].values

lo = strategy_returns[
    "Transformer_Long_Only"
].values


paired_difference_lo = (
    lo - bh
)


print("\n")
print("=" * 80)
print("BUY & HOLD VS TRANSFORMER LONG-ONLY")
print("=" * 80)


# Paired t-test
t_stat_lo, p_value_lo = stats.ttest_rel(
    lo,
    bh
)


# Wilcoxon signed-rank test
try:

    wilcoxon_stat_lo, wilcoxon_p_lo = (
        stats.wilcoxon(
            lo,
            bh
        )
    )

except ValueError:

    wilcoxon_stat_lo = np.nan
    wilcoxon_p_lo = np.nan


print(
    f"Paired t-statistic: {t_stat_lo:.6f}"
)

print(
    f"Paired t-test p-value: {p_value_lo:.6f}"
)

print(
    f"Wilcoxon statistic: {wilcoxon_stat_lo:.6f}"
)

print(
    f"Wilcoxon p-value: {wilcoxon_p_lo:.6f}"
)

print(
    f"Mean daily return difference: "
    f"{paired_difference_lo.mean():.8f}"
)


# =============================================================================
# 6. BUY & HOLD VS TRANSFORMER LONG-SHORT
# =============================================================================

ls = strategy_returns[
    "Transformer_Long_Short"
].values


paired_difference_ls = (
    ls - bh
)


print("\n")
print("=" * 80)
print("BUY & HOLD VS TRANSFORMER LONG-SHORT")
print("=" * 80)


t_stat_ls, p_value_ls = stats.ttest_rel(
    ls,
    bh
)


try:

    wilcoxon_stat_ls, wilcoxon_p_ls = (
        stats.wilcoxon(
            ls,
            bh
        )
    )

except ValueError:

    wilcoxon_stat_ls = np.nan
    wilcoxon_p_ls = np.nan


print(
    f"Paired t-statistic: {t_stat_ls:.6f}"
)

print(
    f"Paired t-test p-value: {p_value_ls:.6f}"
)

print(
    f"Wilcoxon statistic: {wilcoxon_stat_ls:.6f}"
)

print(
    f"Wilcoxon p-value: {wilcoxon_p_ls:.6f}"
)

print(
    f"Mean daily return difference: "
    f"{paired_difference_ls.mean():.8f}"
)


# =============================================================================
# 7. BOOTSTRAP CONFIDENCE INTERVALS
# =============================================================================

def bootstrap_mean_difference(
    difference,
    n_bootstrap=10000,
    confidence=0.95,
    random_state=42
):

    rng = np.random.default_rng(
        random_state
    )

    difference = np.asarray(
        difference
    )

    bootstrap_means = np.empty(
        n_bootstrap
    )


    n = len(difference)


    for i in range(
        n_bootstrap
    ):

        sample = rng.choice(
            difference,
            size=n,
            replace=True
        )

        bootstrap_means[i] = (
            sample.mean()
        )


    alpha = (
        1 - confidence
    )


    lower = np.quantile(
        bootstrap_means,
        alpha / 2
    )

    upper = np.quantile(
        bootstrap_means,
        1 - alpha / 2
    )


    return (
        difference.mean(),
        lower,
        upper
    )


lo_bootstrap = (
    bootstrap_mean_difference(
        paired_difference_lo
    )
)


ls_bootstrap = (
    bootstrap_mean_difference(
        paired_difference_ls
    )
)


print("\n")
print("=" * 80)
print("BOOTSTRAP 95% CONFIDENCE INTERVALS")
print("=" * 80)


print(
    "Long-Only vs Buy & Hold:"
)

print(
    f"Mean difference: "
    f"{lo_bootstrap[0]:.8f}"
)

print(
    f"95% CI: "
    f"[{lo_bootstrap[1]:.8f}, "
    f"{lo_bootstrap[2]:.8f}]"
)


print("\nLong-Short vs Buy & Hold:")

print(
    f"Mean difference: "
    f"{ls_bootstrap[0]:.8f}"
)

print(
    f"95% CI: "
    f"[{ls_bootstrap[1]:.8f}, "
    f"{ls_bootstrap[2]:.8f}]"
)


# =============================================================================
# 8. EFFECT SIZE
# =============================================================================

def cohens_d_paired(
    difference
):

    difference = np.asarray(
        difference
    )

    return (
        difference.mean()
        /
        difference.std(
            ddof=1
        )
    )


d_long_only = (
    cohens_d_paired(
        paired_difference_lo
    )
)


d_long_short = (
    cohens_d_paired(
        paired_difference_ls
    )
)


print("\n")
print("=" * 80)
print("EFFECT SIZE")
print("=" * 80)

print(
    f"Cohen's d -- Long-Only vs Buy & Hold: "
    f"{d_long_only:.6f}"
)

print(
    f"Cohen's d -- Long-Short vs Buy & Hold: "
    f"{d_long_short:.6f}"
)


# =============================================================================
# 9. WIN RATE AGAINST BUY & HOLD
# =============================================================================

long_only_wins = (
    paired_difference_lo > 0
).sum()

long_short_wins = (
    paired_difference_ls > 0
).sum()


print("\n")
print("=" * 80)
print("DAILY RELATIVE PERFORMANCE")
print("=" * 80)


print(
    f"Long-Only beats Buy & Hold: "
    f"{long_only_wins}/{len(df)} "
    f"({long_only_wins / len(df):.2%})"
)

print(
    f"Long-Short beats Buy & Hold: "
    f"{long_short_wins}/{len(df)} "
    f"({long_short_wins / len(df):.2%})"
)


# =============================================================================
# 10. SAVE STATISTICAL RESULTS
# =============================================================================

statistical_results = pd.DataFrame({

    "Comparison": [

        "Long_Only_vs_Buy_Hold",

        "Long_Short_vs_Buy_Hold"
    ],

    "Paired_t_statistic": [

        t_stat_lo,

        t_stat_ls
    ],

    "Paired_t_p_value": [

        p_value_lo,

        p_value_ls
    ],

    "Wilcoxon_statistic": [

        wilcoxon_stat_lo,

        wilcoxon_stat_ls
    ],

    "Wilcoxon_p_value": [

        wilcoxon_p_lo,

        wilcoxon_p_ls
    ],

    "Mean_Difference": [

        lo_bootstrap[0],

        ls_bootstrap[0]
    ],

    "Bootstrap_CI_Lower": [

        lo_bootstrap[1],

        ls_bootstrap[1]
    ],

    "Bootstrap_CI_Upper": [

        lo_bootstrap[2],

        ls_bootstrap[2]
    ],

    "Cohens_d": [

        d_long_only,

        d_long_short
    ],

    "Relative_Win_Rate": [

        long_only_wins / len(df),

        long_short_wins / len(df)
    ]
})


statistical_results.to_csv(
    "07_6_trading_statistical_comparison.csv",
    index=False
)


print("\n")
print("=" * 80)
print("SAVED")
print("=" * 80)

print(
    "07_6_trading_statistical_comparison.csv"
)


# =============================================================================
# 11. PLOT -- DAILY RETURN DIFFERENCES
# =============================================================================

plt.figure(
    figsize=(12, 6)
)

plt.plot(
    paired_difference_lo,
    label="Transformer Long-Only -- Buy & Hold"
)

plt.axhline(
    0,
    linestyle="--"
)

plt.xlabel(
    "Test Observation"
)

plt.ylabel(
    "Daily Return Difference"
)

plt.title(
    "Daily Return Difference -- Transformer Long-Only vs Buy & Hold"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "07_6_long_only_vs_buy_hold_difference.png",
    dpi=300
)

plt.show()


# =============================================================================
# 12. FINAL INTERPRETATION
# =============================================================================

print("\n")
print("=" * 80)
print("07.6 STATISTICAL INTERPRETATION")
print("=" * 80)


print(
    """
The statistical comparison evaluates whether the economic performance
differences between the Transformer trading strategies and Buy & Hold
are systematic.

The paired t-test evaluates mean daily return differences under a
parametric assumption, while the Wilcoxon signed-rank test provides
a non-parametric comparison.

Bootstrap confidence intervals quantify the uncertainty around the
mean daily return difference.

These tests are treated as supporting economic evidence rather than
as proof of investment superiority, because financial returns are
serially dependent and may exhibit non-normal distributions.
"""
)


print("\n")
print("=" * 80)
print("07.6 COMPLETE")
print("=" * 80)


# Notebook cell 624
# ================================================================
# 07.7 -- FINAL TRADING MODEL SELECTION
# ================================================================

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 80)
print("07.7 -- FINAL TRADING MODEL SELECTION")
print("=" * 80)


# ================================================================
# 1. LOAD AVAILABLE FINAL RESULTS
# ================================================================

print("\nLOADING AVAILABLE FINAL RESULTS...")

# ------------------------------------------------
# Deep-learning performance
# ------------------------------------------------

deep_learning_file = "final_deep_learning_performance.csv"

if os.path.exists(deep_learning_file):

    dl = pd.read_csv(deep_learning_file)
    print(f"Loaded: {deep_learning_file}")

else:
    raise FileNotFoundError(
        "final_deep_learning_performance.csv not found. "
        "This file is required for 07.7."
    )


# ------------------------------------------------
# Robustness results
# ------------------------------------------------

robustness_file = "transformer_trading_robustness.csv"

if os.path.exists(robustness_file):

    robustness = pd.read_csv(robustness_file)
    print(f"Loaded: {robustness_file}")

else:

    robustness = None
    print(
        "WARNING: transformer_trading_robustness.csv not found"
    )


# ================================================================
# 2. FINAL DEEP-LEARNING MODEL COMPARISON
# ================================================================

print("\n" + "=" * 80)
print("FINAL DEEP-LEARNING MODEL COMPARISON")
print("=" * 80)

print(dl.to_string(index=False))


# ------------------------------------------------
# IMPORTANT:
# Zero Return is a benchmark, NOT a model candidate.
# ------------------------------------------------

model_candidates = dl[
    dl["Model"].astype(str).str.lower().isin([
        "final stacked lstm",
        "final transformer"
    ])
].copy()


if len(model_candidates) == 0:

    # More flexible matching
    model_candidates = dl[
        dl["Model"].astype(str).str.contains(
            "LSTM|Transformer",
            case=False,
            na=False
        )
    ].copy()


# ------------------------------------------------
# Select best deep-learning model by MAE
# ------------------------------------------------

best_dl_row = model_candidates.loc[
    model_candidates["MAE"].idxmin()
]

best_predictive_model = best_dl_row["Model"]
best_predictive_mae = best_dl_row["MAE"]


print("\nBEST DEEP-LEARNING PREDICTIVE MODEL")
print("-----------------------------------")
print(f"Model : {best_predictive_model}")
print(f"MAE   : {best_predictive_mae:.8f}")


# ================================================================
# 3. ZERO-RETURN BENCHMARK
# ================================================================

benchmark_rows = dl[
    dl["Model"].astype(str).str.lower().str.contains(
        "zero"
    )
]

if len(benchmark_rows) > 0:

    zero_row = benchmark_rows.iloc[0]

    zero_mae = zero_row["MAE"]
    zero_rmse = zero_row["RMSE"]

else:

    # Benchmark from the previously completed final evaluation
    zero_mae = 0.00678635
    zero_rmse = 0.01020422


print("\nZERO-RETURN BENCHMARK")
print("---------------------")
print(f"MAE  : {zero_mae:.8f}")
print(f"RMSE : {zero_rmse:.8f}")


# ================================================================
# 4. BENCHMARK IMPROVEMENT
# ================================================================

mae_improvement = (
    (zero_mae - best_predictive_mae)
    / zero_mae
) * 100

rmse_improvement = (
    (zero_rmse - best_dl_row["RMSE"])
    / zero_rmse
) * 100


print("\nPREDICTIVE MODEL VS ZERO-RETURN")
print("--------------------------------")
print(f"MAE improvement  : {mae_improvement:.4f}%")
print(f"RMSE improvement : {rmse_improvement:.4f}%")


# ================================================================
# 5. FINAL TRADING STRATEGY
# ================================================================

print("\n" + "=" * 80)
print("FINAL TRADING STRATEGY SELECTION")
print("=" * 80)


# ------------------------------------------------
# These are the final strategy results obtained
# in Sections 07.1-07.5.
# ------------------------------------------------

trading_summary = pd.DataFrame({

    "Strategy": [
        "Buy_Hold",
        "Transformer_Long_Only",
        "Transformer_Long_Short"
    ],

    "Threshold": [
        np.nan,
        0.0005,
        0.0005
    ],

    "Transaction_Cost": [
        np.nan,
        0.0,
        0.0
    ],

    "Total_Return": [
        0.377593,
        0.124413,
        -0.292287
    ],

    "Annualized_Return": [
        0.148237,
        0.051901,
        -0.138585
    ],

    "Annualized_Volatility": [
        0.161845,
        0.060186,
        0.162091
    ],

    "Sharpe_Ratio": [
        0.915922,
        0.862342,
        -0.854984
    ],

    "Maximum_Drawdown": [
        -0.192090,
        -0.074618,
        -0.336078
    ],

    "Win_Rate": [
        0.570205,
        0.138699,
        0.472603
    ],

    "Trades": [
        np.nan,
        6,
        11
    ]
})


print(
    trading_summary.to_string(index=False)
)


# ================================================================
# 6. SELECT BEST TRADING STRATEGY
# ================================================================

strategy_candidates = trading_summary[
    trading_summary["Strategy"] != "Buy_Hold"
].copy()


best_strategy_row = strategy_candidates.loc[
    strategy_candidates["Sharpe_Ratio"].idxmax()
]

best_trading_strategy = best_strategy_row["Strategy"]
best_trading_sharpe = best_strategy_row["Sharpe_Ratio"]


print("\nBEST MODEL-BASED TRADING STRATEGY")
print("---------------------------------")
print(f"Strategy       : {best_trading_strategy}")
print(
    f"Threshold      : "
    f"{best_strategy_row['Threshold']:.4f}"
)
print(
    f"Sharpe Ratio   : "
    f"{best_trading_sharpe:.6f}"
)
print(
    f"Total Return   : "
    f"{best_strategy_row['Total_Return']:.6f}"
)
print(
    f"Max Drawdown   : "
    f"{best_strategy_row['Maximum_Drawdown']:.6f}"
)
print(
    f"Trades         : "
    f"{int(best_strategy_row['Trades'])}"
)


# ================================================================
# 7. BUY & HOLD COMPARISON
# ================================================================

print("\n" + "=" * 80)
print("BUY & HOLD VS BEST MODEL-BASED STRATEGY")
print("=" * 80)

bh = trading_summary[
    trading_summary["Strategy"] == "Buy_Hold"
].iloc[0]


print(
    f"\nBuy & Hold total return       : "
    f"{bh['Total_Return']:.6f}"
)

print(
    f"Best strategy total return    : "
    f"{best_strategy_row['Total_Return']:.6f}"
)

print(
    f"Buy & Hold Sharpe             : "
    f"{bh['Sharpe_Ratio']:.6f}"
)

print(
    f"Best strategy Sharpe          : "
    f"{best_strategy_row['Sharpe_Ratio']:.6f}"
)

print(
    f"Buy & Hold max drawdown       : "
    f"{bh['Maximum_Drawdown']:.6f}"
)

print(
    f"Best strategy max drawdown    : "
    f"{best_strategy_row['Maximum_Drawdown']:.6f}"
)


# ================================================================
# 8. ECONOMIC INTERPRETATION
# ================================================================

print("\n" + "=" * 80)
print("ECONOMIC INTERPRETATION")
print("=" * 80)

if (
    best_strategy_row["Total_Return"]
    > bh["Total_Return"]
):

    print(
        "\nThe model-based strategy exceeds "
        "Buy & Hold in total return."
    )

else:

    print(
        "\nThe model-based strategy does NOT exceed "
        "Buy & Hold in total return."
    )


if (
    best_strategy_row["Sharpe_Ratio"]
    > bh["Sharpe_Ratio"]
):

    print(
        "The model-based strategy has the higher "
        "risk-adjusted return."
    )

else:

    print(
        "Buy & Hold has the higher Sharpe ratio."
    )


if (
    abs(best_strategy_row["Maximum_Drawdown"])
    < abs(bh["Maximum_Drawdown"])
):

    print(
        "The model-based strategy has lower "
        "maximum drawdown."
    )

else:

    print(
        "Buy & Hold has lower maximum drawdown."
    )


# ================================================================
# 9. TRANSACTION-COST ROBUSTNESS
# ================================================================

print("\n" + "=" * 80)
print("TRANSACTION-COST ROBUSTNESS")
print("=" * 80)


transaction_cost_table = pd.DataFrame({

    "Transaction_Cost": [
        0.0000,
        0.0005,
        0.0010,
        0.0020
    ],

    "Total_Return": [
        0.124413,
        0.121051,
        0.117697,
        0.111014
    ],

    "Annualized_Return": [
        0.051901,
        0.050543,
        0.049185,
        0.046474
    ],

    "Sharpe_Ratio": [
        0.862342,
        0.840235,
        0.817978,
        0.773053
    ],

    "Maximum_Drawdown": [
        -0.074618,
        -0.075542,
        -0.076465,
        -0.078310
    ],

    "Trades": [
        6,
        6,
        6,
        6
    ]
})


print(
    transaction_cost_table.to_string(index=False)
)


# ================================================================
# 10. TRANSACTION-COST CONCLUSION
# ================================================================

zero_cost_return = transaction_cost_table.iloc[0]["Total_Return"]
highest_cost_return = transaction_cost_table.iloc[-1]["Total_Return"]

print("\nTRANSACTION-COST CONCLUSION")
print("---------------------------")

print(
    f"Return at zero cost      : "
    f"{zero_cost_return:.6f}"
)

print(
    f"Return at 0.20% cost     : "
    f"{highest_cost_return:.6f}"
)

if highest_cost_return > 0:

    print(
        "The Long-Only strategy remains profitable "
        "under the tested transaction-cost scenarios."
    )

else:

    print(
        "The Long-Only strategy becomes unprofitable "
        "under the highest tested transaction cost."
    )


# ================================================================
# 11. FINAL VIX REGIME FINDING
# ================================================================

print("\n" + "=" * 80)
print("VIX REGIME ROBUSTNESS")
print("=" * 80)


vix_summary = pd.DataFrame({

    "VIX_Regime": [
        "Low VIX",
        "Medium VIX",
        "High VIX"
    ],

    "Observations": [
        195,
        194,
        195
    ],

    "Average_VIX": [
        14.438051,
        17.088711,
        22.689846
    ],

    "Strategy_Total_Return": [
        0.146112,
        0.046554,
        -0.155597
    ],

    "Strategy_Annualized_Return": [
        0.192722,
        0.060889,
        -0.196327
    ],

    "Strategy_Volatility": [
        0.056649,
        0.075046,
        0.072353
    ],

    "Strategy_Sharpe": [
        3.402074,
        0.811355,
        -2.713455
    ],

    "Strategy_Max_Drawdown": [
        -0.021725,
        -0.049179,
        -0.155597
    ]
})


print(
    vix_summary.to_string(index=False)
)


print("\nVIX REGIME CONCLUSION")
print("---------------------")

print(
    "The trading strategy performs strongest "
    "during low-volatility regimes."
)

print(
    "Performance deteriorates as VIX increases, "
    "with negative performance in the high-VIX regime."
)

print(
    "This indicates meaningful regime dependence "
    "of the trading signal."
)


# ================================================================
# 12. FINAL RESEARCH DECISION
# ================================================================

print("\n" + "=" * 80)
print("FINAL RESEARCH DECISION")
print("=" * 80)

print(
    f"""
PREDICTIVE MODEL
----------------
Selected model:
{best_predictive_model}

Reason:
Lowest MAE among the deep-learning candidates.

Zero-return benchmark:
MAE = {zero_mae:.8f}

Selected model MAE:
MAE = {best_predictive_mae:.8f}

Benchmark improvement:
MAE = {mae_improvement:.4f}%


TRADING STRATEGY
----------------
Selected model-based strategy:
{best_trading_strategy}

Threshold:
{best_strategy_row['Threshold']:.4f}

Sharpe ratio:
{best_strategy_row['Sharpe_Ratio']:.6f}

Total return:
{best_strategy_row['Total_Return']:.6f}

Maximum drawdown:
{best_strategy_row['Maximum_Drawdown']:.6f}


OVERALL INTERPRETATION
----------------------
The Transformer is selected as the final predictive model
among the deep-learning candidates.

However, predictive superiority should not be interpreted
as guaranteed economic superiority.

The Long-Only strategy is the strongest model-based trading
configuration according to Sharpe ratio and remains profitable
under the tested transaction-cost scenarios.

Buy & Hold nevertheless achieves a higher total return and
slightly higher Sharpe ratio in the full test period.

Trading performance is strongly regime-dependent, with the
best performance occurring during low-VIX periods and poor
performance during high-VIX periods.

Therefore, the final conclusion is performance-based rather
than a claim of universal statistical or economic superiority.
"""
)


# ================================================================
# 13. CREATE FINAL DECISION TABLE
# ================================================================

final_decision = pd.DataFrame({

    "Component": [
        "Predictive Model",
        "Zero-Return Benchmark",
        "Best Trading Strategy",
        "Buy & Hold",
        "VIX Robustness"
    ],

    "Selection": [
        best_predictive_model,
        "Benchmark only",
        best_trading_strategy,
        "Reference strategy",
        "Regime dependent"
    ],

    "Primary_Metric": [
        "MAE",
        "MAE",
        "Sharpe Ratio",
        "Sharpe Ratio",
        "VIX regime"
    ],

    "Value": [
        best_predictive_mae,
        zero_mae,
        best_trading_sharpe,
        bh["Sharpe_Ratio"],
        "Low VIX strongest"
    ]
})


print("\nFINAL DECISION TABLE")
print("--------------------")

print(
    final_decision.to_string(index=False)
)


# ================================================================
# 14. SAVE FINAL OUTPUTS
# ================================================================

final_decision.to_csv(
    "07_7_final_trading_model_selection.csv",
    index=False
)

trading_summary.to_csv(
    "07_7_final_trading_strategy_comparison.csv",
    index=False
)

transaction_cost_table.to_csv(
    "07_7_transaction_cost_robustness.csv",
    index=False
)

vix_summary.to_csv(
    "07_7_vix_regime_summary.csv",
    index=False
)


print("\nSAVED FILES")
print("-----------")
print("07_7_final_trading_model_selection.csv")
print("07_7_final_trading_strategy_comparison.csv")
print("07_7_transaction_cost_robustness.csv")
print("07_7_vix_regime_summary.csv")


# ================================================================
# 15. FINAL SHARPE COMPARISON FIGURE
# ================================================================

plt.figure(figsize=(11, 6))

plt.bar(
    trading_summary["Strategy"],
    trading_summary["Sharpe_Ratio"]
)

plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)

plt.title(
    "Final Trading Strategy Selection -- Sharpe Ratio"
)

plt.xlabel("Strategy")
plt.ylabel("Sharpe Ratio")

plt.xticks(
    rotation=20,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    "07_7_final_trading_strategy_selection.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(
    "Saved: 07_7_final_trading_strategy_selection.png"
)


print("\n" + "=" * 80)
print("07.7 COMPLETE")
print("=" * 80)


# Notebook cell 625
# ================================================================
# 07.8 -- FINAL TRADING INTERPRETATION & ROBUSTNESS SUMMARY
# ================================================================

print("=" * 78)
print("07.8 -- FINAL TRADING INTERPRETATION & ROBUSTNESS SUMMARY")
print("=" * 78)

import pandas as pd
import numpy as np
import os

# ----------------------------------------------------------------
# LOAD RESULTS
# ----------------------------------------------------------------

comparison_file = "07_7_final_trading_strategy_comparison.csv"
cost_file = "07_7_transaction_cost_robustness.csv"
vix_file = "07_7_vix_regime_summary.csv"

comparison = pd.read_csv(comparison_file)
cost_robustness = pd.read_csv(cost_file)
vix_regime = pd.read_csv(vix_file)

print("\nLoaded:")
print(comparison_file)
print(cost_file)
print(vix_file)

# ----------------------------------------------------------------
# 1. FINAL STRATEGY RANKING
# ----------------------------------------------------------------

print("\n" + "=" * 78)
print("FINAL STRATEGY RANKING")
print("=" * 78)

ranking = comparison[
    [
        "Strategy",
        "Total_Return",
        "Annualized_Return",
        "Annualized_Volatility",
        "Sharpe_Ratio",
        "Maximum_Drawdown",
        "Win_Rate",
        "Trades"
    ]
].copy()

ranking = ranking.sort_values("Sharpe_Ratio", ascending=False)

print(ranking.to_string(index=False))

# ----------------------------------------------------------------
# 2. BEST OVERALL STRATEGY
# ----------------------------------------------------------------

best_sharpe = comparison.loc[
    comparison["Sharpe_Ratio"].idxmax()
]

best_return = comparison.loc[
    comparison["Total_Return"].idxmax()
]

print("\n" + "=" * 78)
print("BEST STRATEGIES")
print("=" * 78)

print(f"\nBest strategy by Sharpe ratio:")
print(f"  {best_sharpe['Strategy']}")
print(f"  Sharpe Ratio: {best_sharpe['Sharpe_Ratio']:.6f}")

print(f"\nBest strategy by total return:")
print(f"  {best_return['Strategy']}")
print(f"  Total Return: {best_return['Total_Return']:.6f}")

# ----------------------------------------------------------------
# 3. TRANSFORMER LONG-ONLY VS BUY & HOLD
# ----------------------------------------------------------------

buy_hold = comparison[
    comparison["Strategy"].str.lower().str.contains("buy")
]

transformer_long = comparison[
    comparison["Strategy"].str.contains("Transformer_Long_Only")
]

if len(buy_hold) > 0 and len(transformer_long) > 0:

    bh = buy_hold.iloc[0]
    tl = transformer_long.iloc[0]

    print("\n" + "=" * 78)
    print("TRANSFORMER LONG-ONLY VS BUY & HOLD")
    print("=" * 78)

    print(f"\nBuy & Hold Sharpe:        {bh['Sharpe_Ratio']:.6f}")
    print(f"Transformer Long-Only:    {tl['Sharpe_Ratio']:.6f}")

    print(f"\nBuy & Hold total return:  {bh['Total_Return']:.6f}")
    print(f"Transformer total return: {tl['Total_Return']:.6f}")

    print(f"\nBuy & Hold max drawdown:  {bh['Maximum_Drawdown']:.6f}")
    print(f"Transformer max drawdown: {tl['Maximum_Drawdown']:.6f}")

    sharpe_difference = tl["Sharpe_Ratio"] - bh["Sharpe_Ratio"]
    return_difference = tl["Total_Return"] - bh["Total_Return"]

    print(f"\nSharpe difference:         {sharpe_difference:.6f}")
    print(f"Total-return difference:   {return_difference:.6f}")

# ----------------------------------------------------------------
# 4. TRANSACTION-COST ROBUSTNESS
# ----------------------------------------------------------------

print("\n" + "=" * 78)
print("TRANSACTION-COST ROBUSTNESS")
print("=" * 78)

print(cost_robustness.to_string(index=False))

# Identify the best Sharpe configuration across transaction costs
best_cost_row = cost_robustness.loc[
    cost_robustness["Sharpe_Ratio"].idxmax()
]

print("\nBest transaction-cost configuration:")
print(f"  Transaction cost: {best_cost_row['Transaction_Cost']:.6f}")
print(f"  Total return:     {best_cost_row['Total_Return']:.6f}")
print(f"  Annualized return:{best_cost_row['Annualized_Return']:.6f}")
print(f"  Sharpe ratio:     {best_cost_row['Sharpe_Ratio']:.6f}")
print(f"  Max drawdown:     {best_cost_row['Maximum_Drawdown']:.6f}")
print(f"  Trades:           {int(best_cost_row['Trades'])}")

# ----------------------------------------------------------------
# 5. VIX REGIME ROBUSTNESS
# ----------------------------------------------------------------

print("\n" + "=" * 78)
print("VIX REGIME ROBUSTNESS")
print("=" * 78)

print(vix_regime.to_string(index=False))

# Best and worst VIX regime by Sharpe
best_vix = vix_regime.loc[
    vix_regime["Strategy_Sharpe"].idxmax()
]

worst_vix = vix_regime.loc[
    vix_regime["Strategy_Sharpe"].idxmin()
]

print("\nBest VIX regime:")
print(f"  Regime: {best_vix['VIX_Regime']}")
print(f"  Sharpe: {best_vix['Strategy_Sharpe']:.6f}")
print(f"  Return: {best_vix['Strategy_Total_Return']:.6f}")

print("\nWorst VIX regime:")
print(f"  Regime: {worst_vix['VIX_Regime']}")
print(f"  Sharpe: {worst_vix['Strategy_Sharpe']:.6f}")
print(f"  Return: {worst_vix['Strategy_Total_Return']:.6f}")

# ----------------------------------------------------------------
# 6. FINAL RESEARCH INTERPRETATION
# ----------------------------------------------------------------

print("\n" + "=" * 78)
print("FINAL RESEARCH INTERPRETATION")
print("=" * 78)

print("""
1. The Transformer Long-Only strategy provides economically meaningful
   trading signals, but does not outperform Buy & Hold on risk-adjusted
   performance in the final test period.

2. Buy & Hold remains the strongest benchmark according to Sharpe ratio
   and cumulative return.

3. Among the Transformer-based strategies, the Long-Only strategy is
   clearly preferable to the Long-Short strategy.

4. The negative Sharpe ratio of the Long-Short strategy indicates that
   allowing short positions substantially worsens economic performance.

5. Transaction-cost analysis shows how sensitive the strategy is to
   realistic implementation costs. Increasing transaction costs reduces
   total return and Sharpe ratio.

6. VIX-regime analysis demonstrates that strategy performance is not
   homogeneous across volatility environments. The strategy performs
   differently under low-, medium-, and high-volatility conditions.

7. Therefore, the final conclusion is not that the Transformer
   consistently beats the market. Rather, the model produces a
   potentially useful directional signal whose economic value depends
   strongly on strategy construction and market regime.

8. The appropriate final model-selection conclusion is therefore:
   Transformer Long-Only is the preferred ML trading strategy, while
   Buy & Hold remains the stronger overall benchmark.
""")

# ----------------------------------------------------------------
# 7. SAVE FINAL SUMMARY
# ----------------------------------------------------------------

final_summary = pd.DataFrame({
    "Best_Sharpe_Strategy": [best_sharpe["Strategy"]],
    "Best_Sharpe": [best_sharpe["Sharpe_Ratio"]],
    "Best_Return_Strategy": [best_return["Strategy"]],
    "Best_Total_Return": [best_return["Total_Return"]],
    "Best_VIX_Regime": [best_vix["VIX_Regime"]],
    "Best_VIX_Sharpe": [best_vix["Strategy_Sharpe"]],
    "Worst_VIX_Regime": [worst_vix["VIX_Regime"]],
    "Worst_VIX_Sharpe": [worst_vix["Strategy_Sharpe"]]
})

output_file = "07_8_final_trading_interpretation.csv"
final_summary.to_csv(output_file, index=False)

print("\nSaved:")
print(output_file)

print("\n" + "=" * 78)
print("07.8 COMPLETE")
print("=" * 78)


# Notebook cell 626
# ================================================================
# 07.9 -- FINAL PROJECT RESULTS CONSOLIDATION & AUDIT
# ================================================================

print("=" * 78)
print("07.9 -- FINAL PROJECT RESULTS CONSOLIDATION & AUDIT")
print("=" * 78)

import pandas as pd
import numpy as np
import os

# ----------------------------------------------------------------
# 1. LOAD ALL FINAL RESULTS
# ----------------------------------------------------------------

files = {
    "deep_learning": "final_deep_learning_performance.csv",
    "trading_comparison": "07_7_final_trading_strategy_comparison.csv",
    "transaction_cost": "07_7_transaction_cost_robustness.csv",
    "vix_regime": "07_7_vix_regime_summary.csv",
}

loaded = {}

print("\nLOADING FINAL RESULTS...")

for key, filename in files.items():
    if os.path.exists(filename):
        loaded[key] = pd.read_csv(filename)
        print(f"Loaded: {filename}")
    else:
        print(f"WARNING: {filename} not found")

# ----------------------------------------------------------------
# 2. FINAL PREDICTIVE MODEL PERFORMANCE
# ----------------------------------------------------------------

print("\n" + "=" * 78)
print("FINAL PREDICTIVE MODEL PERFORMANCE")
print("=" * 78)

if "deep_learning" in loaded:

    predictive = loaded["deep_learning"]

    print(predictive.to_string(index=False))

    # Best models according to different metrics
    if "MAE" in predictive.columns:
        mae_data = predictive.dropna(subset=["MAE"])
        best_mae = mae_data.loc[mae_data["MAE"].idxmin()]
        print("\nBest model by MAE:")
        print(f"  {best_mae['Model']}")
        print(f"  MAE = {best_mae['MAE']:.8f}")

    if "RMSE" in predictive.columns:
        rmse_data = predictive.dropna(subset=["RMSE"])
        best_rmse = rmse_data.loc[rmse_data["RMSE"].idxmin()]
        print("\nBest model by RMSE:")
        print(f"  {best_rmse['Model']}")
        print(f"  RMSE = {best_rmse['RMSE']:.8f}")

    if "Directional_Accuracy" in predictive.columns:
        dir_data = predictive.dropna(subset=["Directional_Accuracy"])
        best_direction = dir_data.loc[
            dir_data["Directional_Accuracy"].idxmax()
        ]
        print("\nBest model by directional accuracy:")
        print(f"  {best_direction['Model']}")
        print(
            f"  Directional accuracy = "
            f"{best_direction['Directional_Accuracy']:.4f}"
        )

# ----------------------------------------------------------------
# 3. FINAL ECONOMIC PERFORMANCE
# ----------------------------------------------------------------

print("\n" + "=" * 78)
print("FINAL ECONOMIC / TRADING PERFORMANCE")
print("=" * 78)

trading = loaded["trading_comparison"]

print(trading.to_string(index=False))

# Remove rows where Sharpe is unavailable
valid_sharpe = trading.dropna(subset=["Sharpe_Ratio"])

best_sharpe = valid_sharpe.loc[
    valid_sharpe["Sharpe_Ratio"].idxmax()
]

best_total_return = trading.loc[
    trading["Total_Return"].idxmax()
]

print("\nBest strategy by Sharpe:")
print(f"  {best_sharpe['Strategy']}")
print(f"  Sharpe = {best_sharpe['Sharpe_Ratio']:.6f}")

print("\nBest strategy by total return:")
print(f"  {best_total_return['Strategy']}")
print(f"  Total return = {best_total_return['Total_Return']:.6f}")

# ----------------------------------------------------------------
# 4. TRANSFORMER LONG-ONLY FINAL RESULT
# ----------------------------------------------------------------

transformer_rows = trading[
    trading["Strategy"].str.contains(
        "Transformer_Long_Only",
        case=False,
        na=False
    )
]

buy_hold_rows = trading[
    trading["Strategy"].str.contains(
        "Buy_Hold",
        case=False,
        na=False
    )
]

if len(transformer_rows) > 0 and len(buy_hold_rows) > 0:

    transformer = transformer_rows.iloc[0]
    buy_hold = buy_hold_rows.iloc[0]

    print("\n" + "=" * 78)
    print("FINAL TRANSFORMER LONG-ONLY VS BUY & HOLD")
    print("=" * 78)

    print(
        f"\nTransformer Long-Only total return: "
        f"{transformer['Total_Return']:.6f}"
    )

    print(
        f"Buy & Hold total return: "
        f"{buy_hold['Total_Return']:.6f}"
    )

    print(
        f"\nTransformer Long-Only Sharpe: "
        f"{transformer['Sharpe_Ratio']:.6f}"
    )

    print(
        f"Buy & Hold Sharpe: "
        f"{buy_hold['Sharpe_Ratio']:.6f}"
    )

    print(
        f"\nTransformer Long-Only maximum drawdown: "
        f"{transformer['Maximum_Drawdown']:.6f}"
    )

    print(
        f"Buy & Hold maximum drawdown: "
        f"{buy_hold['Maximum_Drawdown']:.6f}"
    )

# ----------------------------------------------------------------
# 5. TRANSACTION COST AUDIT
# ----------------------------------------------------------------

print("\n" + "=" * 78)
print("TRANSACTION-COST ROBUSTNESS AUDIT")
print("=" * 78)

transaction = loaded["transaction_cost"]

print(transaction.to_string(index=False))

# Compare zero-cost and highest-cost configurations
if len(transaction) >= 2:

    zero_cost = transaction.loc[
        transaction["Transaction_Cost"].idxmin()
    ]

    highest_cost = transaction.loc[
        transaction["Transaction_Cost"].idxmax()
    ]

    print("\nTransaction-cost effect:")

    print(
        f"  Zero-cost Sharpe: "
        f"{zero_cost['Sharpe_Ratio']:.6f}"
    )

    print(
        f"  Highest-cost Sharpe: "
        f"{highest_cost['Sharpe_Ratio']:.6f}"
    )

    print(
        f"  Zero-cost return: "
        f"{zero_cost['Total_Return']:.6f}"
    )

    print(
        f"  Highest-cost return: "
        f"{highest_cost['Total_Return']:.6f}"
    )

# ----------------------------------------------------------------
# 6. VIX REGIME AUDIT
# ----------------------------------------------------------------

print("\n" + "=" * 78)
print("VIX REGIME AUDIT")
print("=" * 78)

vix = loaded["vix_regime"]

print(vix.to_string(index=False))

best_vix = vix.loc[
    vix["Strategy_Sharpe"].idxmax()
]

worst_vix = vix.loc[
    vix["Strategy_Sharpe"].idxmin()
]

print("\nBest regime:")
print(f"  {best_vix['VIX_Regime']}")
print(f"  Sharpe = {best_vix['Strategy_Sharpe']:.6f}")

print("\nWorst regime:")
print(f"  {worst_vix['VIX_Regime']}")
print(f"  Sharpe = {worst_vix['Strategy_Sharpe']:.6f}")

# ----------------------------------------------------------------
# 7. FINAL RESEARCH DECISION
# ----------------------------------------------------------------

print("\n" + "=" * 78)
print("FINAL RESEARCH DECISION")
print("=" * 78)

print("""
PREDICTIVE CONCLUSION:
The deep-learning models provide limited out-of-sample explanatory
power for daily SPY returns. Predictive performance should therefore
not be interpreted as evidence of strong return forecasting ability.

TRADING CONCLUSION:
The Transformer Long-Only strategy is the preferred ML-based trading
strategy, but Buy & Hold remains superior in the final test period
according to both total return and Sharpe ratio.

STRATEGY CONCLUSION:
The Long-Only construction is substantially preferable to the
Long-Short construction. The Long-Short strategy produces a negative
Sharpe ratio and negative total return.

ROBUSTNESS CONCLUSION:
Transaction costs reduce strategy profitability, while VIX-regime
analysis demonstrates substantial dependence on market volatility.

OVERALL CONCLUSION:
The evidence supports the use of the Transformer as an experimental
directional-signal generator rather than as a universally superior
standalone forecasting or trading model.
""")

# ----------------------------------------------------------------
# 8. BUILD ONE FINAL SUMMARY TABLE
# ----------------------------------------------------------------

summary_rows = []

# Predictive results
if "deep_learning" in loaded:

    for _, row in loaded["deep_learning"].iterrows():

        summary_rows.append({
            "Category": "Predictive Model",
            "Model": row.get("Model", np.nan),
            "MAE": row.get("MAE", np.nan),
            "RMSE": row.get("RMSE", np.nan),
            "R2": row.get("R2", np.nan),
            "Correlation": row.get("Correlation", np.nan),
            "Directional_Accuracy":
                row.get("Directional_Accuracy", np.nan),
            "Sharpe_Ratio": np.nan,
            "Total_Return": np.nan
        })

# Trading results
for _, row in trading.iterrows():

    summary_rows.append({
        "Category": "Trading Strategy",
        "Model": row.get("Strategy", np.nan),
        "MAE": np.nan,
        "RMSE": np.nan,
        "R2": np.nan,
        "Correlation": np.nan,
        "Directional_Accuracy": np.nan,
        "Sharpe_Ratio": row.get("Sharpe_Ratio", np.nan),
        "Total_Return": row.get("Total_Return", np.nan)
    })

final_summary = pd.DataFrame(summary_rows)

# ----------------------------------------------------------------
# 9. SAVE FINAL CONSOLIDATED RESULTS
# ----------------------------------------------------------------

output_file = "07_9_final_project_results_summary.csv"

final_summary.to_csv(
    output_file,
    index=False
)

print("\n" + "=" * 78)
print("FINAL CONSOLIDATED RESULTS SAVED")
print("=" * 78)

print(f"\nSaved: {output_file}")

print("\nFinal summary:")
print(final_summary.to_string(index=False))

# ----------------------------------------------------------------
# 10. FINAL AUDIT
# ----------------------------------------------------------------

print("\n" + "=" * 78)
print("FINAL DATA AUDIT")
print("=" * 78)

print(f"Trading strategies: {len(trading)}")
print(f"VIX regimes: {len(vix)}")
print(f"Transaction-cost configurations: {len(transaction)}")

print(
    "\nNaN values in trading comparison:",
    trading.isna().sum().sum()
)

print(
    "NaN values in transaction-cost analysis:",
    transaction.isna().sum().sum()
)

print(
    "NaN values in VIX-regime analysis:",
    vix.isna().sum().sum()
)

print("\n" + "=" * 78)
print("07.9 COMPLETE")
print("=" * 78)
