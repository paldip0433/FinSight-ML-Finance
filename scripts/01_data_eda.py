"""FinSight experiment: 01_data_eda.
Exported from the executed research notebook.
Requires the original sequential experiment context.
"""


# Notebook cell 0
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


DATA_DIR = Path('/content/data')
FIGURE_DIR = Path('/content/figures')

DATA_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


df = pd.read_csv('/content/master_market_dataset_common_etf_dates.csv')

# ============================================================
# FinSight -- 01.5
# RETURN ANALYSIS & VALIDATION
# ============================================================





# ============================================================
# 1. BASIC CHECK
# ============================================================

print("=" * 80)
print("01.5 -- RETURN ANALYSIS & VALIDATION")
print("=" * 80)

print("\nDataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# 2. DATE PROCESSING
# ============================================================

if "Date" in df.columns:

    df["Date"] = pd.to_datetime(
        df["Date"]
    )

    df = (
        df
        .sort_values("Date")
        .set_index("Date")
    )

else:

    if not isinstance(
        df.index,
        pd.DatetimeIndex
    ):

        raise ValueError(
            "No Date column and index is not DatetimeIndex."
        )


# Remove duplicate dates

df = df[
    ~df.index.duplicated(
        keep="first"
    )
]


# ============================================================
# 3. ASSET LIST
# ============================================================

TICKERS = [
    "SPY",
    "QQQ",
    "IWM",
    "TLT",
    "GLD",
    "USO",
    "EFA",
    "EEM"
]


# ============================================================
# 4. HELPER -- FIND COLUMN
# ============================================================

def find_column(
    dataframe,
    candidates,
    asset_name=None
):

    for column in candidates:

        if column in dataframe.columns:

            return column

    if asset_name is not None:

        raise ValueError(
            f"Could not find column for {asset_name}.\n"
            f"Expected one of:\n{candidates}"
        )

    return None


# ============================================================
# 5. FIND PRICE COLUMNS
# ============================================================

price_columns = {}


for ticker in TICKERS:

    candidates = [

        f"{ticker}_Adj_Close",
        f"{ticker}_adj_close",
        f"{ticker}_Adjusted_Close",
        f"{ticker}_adjusted_close",
        f"{ticker}_Close",
        f"{ticker}_close",
        ticker

    ]

    price_columns[ticker] = find_column(
        df,
        candidates,
        ticker
    )


print("\nPrice columns:")

for ticker, column in price_columns.items():

    print(
        f"{ticker:<8} -> {column}"
    )


# ============================================================
# 6. CREATE CLEAN PRICE DATAFRAME
# ============================================================

prices = pd.DataFrame(
    {
        ticker:
        pd.to_numeric(
            df[column],
            errors="coerce"
        )

        for ticker, column
        in price_columns.items()
    },
    index=df.index
)


# ============================================================
# 7. CALCULATE SIMPLE RETURNS
# ============================================================

simple_returns = (
    prices
    .pct_change()
)


# ============================================================
# 8. CALCULATE LOG RETURNS
# ============================================================

log_returns = np.log(
    prices /
    prices.shift(1)
)


# ============================================================
# 9. HANDLE INVALID VALUES
# ============================================================

simple_returns = (
    simple_returns
    .replace(
        [np.inf, -np.inf],
        np.nan
    )
)


log_returns = (
    log_returns
    .replace(
        [np.inf, -np.inf],
        np.nan
    )
)


# ============================================================
# 10. SAVE RETURN DATA
# ============================================================

prices.to_csv(
    DATA_DIR /
    "clean_asset_prices.csv"
)


simple_returns.to_csv(
    DATA_DIR /
    "simple_returns.csv"
)


log_returns.to_csv(
    DATA_DIR /
    "log_returns.csv"
)


# ============================================================
# 11. CREATE MASTER RETURN DATAFRAME
# ============================================================

returns = log_returns.copy()


returns.columns = [
    f"{ticker}_log_return"
    for ticker in TICKERS
]


# ============================================================
# 12. RETURN VALIDATION
# ============================================================

print("\n")
print("=" * 80)
print("RETURN VALIDATION")
print("=" * 80)


validation_rows = []


for ticker in TICKERS:

    r = log_returns[ticker]

    validation_rows.append({

        "Ticker":
            ticker,

        "Price_Observations":
            prices[ticker].notna().sum(),

        "Return_Observations":
            r.notna().sum(),

        "Missing_Returns":
            r.isna().sum(),

        "Infinite_Returns":
            np.isinf(r).sum(),

        "Mean":
            r.mean(),

        "Std_Dev":
            r.std(),

        "Minimum":
            r.min(),

        "Maximum":
            r.max()
    })


return_validation = pd.DataFrame(
    validation_rows
)


print(
    return_validation
    .round(6)
    .to_string(index=False)
)


return_validation.to_csv(
    DATA_DIR /
    "return_validation.csv",
    index=False
)


# ============================================================
# 13. BASIC RETURN STATISTICS
# ============================================================

return_summary = pd.DataFrame(
    index=TICKERS
)


return_summary["Mean_Daily_Return"] = (
    log_returns.mean()
)


return_summary["Daily_Volatility"] = (
    log_returns.std()
)


return_summary["Annualized_Return"] = (
    log_returns.mean()
    * 252
)


return_summary["Annualized_Volatility"] = (
    log_returns.std()
    * np.sqrt(252)
)


return_summary["Annualized_Sharpe"] = (
    log_returns.mean()
    /
    log_returns.std()
    *
    np.sqrt(252)
)


return_summary["Best_Day"] = (
    log_returns.max()
)


return_summary["Worst_Day"] = (
    log_returns.min()
)


return_summary["Positive_Day_%"] = (
    (log_returns > 0)
    .mean()
    * 100
)


return_summary.to_csv(
    DATA_DIR /
    "return_summary.csv"
)


print("\nReturn summary:")

print(
    return_summary
    .round(6)
    .to_string()
)


# ============================================================
# 14. RETURN DISTRIBUTION PLOTS
# ============================================================

for ticker in TICKERS:

    r = (
        log_returns[ticker]
        .dropna()
    )


    plt.figure(
        figsize=(11, 6)
    )


    plt.hist(
        r,
        bins=80,
        density=True,
        alpha=0.75
    )


    plt.axvline(
        r.mean(),
        linestyle="--",
        linewidth=1.5,
        label=f"Mean = {r.mean():.5f}"
    )


    plt.title(
        f"{ticker} Daily Log Return Distribution"
    )


    plt.xlabel(
        "Daily Log Return"
    )


    plt.ylabel(
        "Density"
    )


    plt.legend()


    plt.grid(
        alpha=0.20
    )


    plt.tight_layout()


    plt.savefig(
        FIGURE_DIR /
        f"01_5_{ticker}_return_distribution.png",
        dpi=200,
        bbox_inches="tight"
    )


    plt.show()

    plt.close()


# Notebook cell 1
# ============================================================
# FinSight -- 01.6
# STATISTICAL EXPLORATORY DATA ANALYSIS
# ============================================================

from scipy import stats
from statsmodels.tsa.stattools import acf


# ============================================================
# 1. SECTION FOLDER
# ============================================================

FIGURE_016_DIR = (
    FIGURE_DIR /
    "01_6_statistical_eda"
)

FIGURE_016_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. DESCRIPTIVE STATISTICS
# ============================================================

statistical_summary = pd.DataFrame(
    index=TICKERS
)


statistical_summary["Count"] = (
    log_returns.count()
)

statistical_summary["Mean"] = (
    log_returns.mean()
)

statistical_summary["Median"] = (
    log_returns.median()
)

statistical_summary["Std_Dev"] = (
    log_returns.std()
)

statistical_summary["Variance"] = (
    log_returns.var()
)

statistical_summary["Minimum"] = (
    log_returns.min()
)

statistical_summary["1%"] = (
    log_returns.quantile(0.01)
)

statistical_summary["5%"] = (
    log_returns.quantile(0.05)
)

statistical_summary["25%"] = (
    log_returns.quantile(0.25)
)

statistical_summary["50%"] = (
    log_returns.quantile(0.50)
)

statistical_summary["75%"] = (
    log_returns.quantile(0.75)
)

statistical_summary["95%"] = (
    log_returns.quantile(0.95)
)

statistical_summary["99%"] = (
    log_returns.quantile(0.99)
)

statistical_summary["Maximum"] = (
    log_returns.max()
)

statistical_summary["Skewness"] = (
    log_returns.skew()
)

statistical_summary["Excess_Kurtosis"] = (
    log_returns.kurtosis()
)


# ============================================================
# 3. JARQUE-BERA
# ============================================================

jb_rows = []


for ticker in TICKERS:

    r = (
        log_returns[ticker]
        .dropna()
    )


    result = stats.jarque_bera(
        r
    )


    jb_rows.append({

        "Ticker":
            ticker,

        "Jarque_Bera":
            result.statistic,

        "JB_p_value":
            result.pvalue,

        "Reject_Normality_5pct":
            result.pvalue < 0.05
    })


jb_df = pd.DataFrame(
    jb_rows
)


# ============================================================
# 4. MERGE
# ============================================================

statistical_summary = (
    statistical_summary
    .reset_index()
    .rename(
        columns={
            "index": "Ticker"
        }
    )
    .merge(
        jb_df,
        on="Ticker"
    )
)


# ============================================================
# 5. SAVE
# ============================================================

statistical_summary.to_csv(
    DATA_DIR /
    "01_6_statistical_summary.csv",
    index=False
)


print("=" * 80)
print("01.6 -- STATISTICAL SUMMARY")
print("=" * 80)

print(
    statistical_summary
    .round(6)
    .to_string(index=False)
)


# ============================================================
# 6. CORRELATION MATRIX
# ============================================================

correlation_matrix = (
    log_returns
    .corr()
)


correlation_matrix.to_csv(
    DATA_DIR /
    "01_6_return_correlation_matrix.csv"
)


# ============================================================
# 7. CORRELATION HEATMAP
# ============================================================

plt.figure(
    figsize=(10, 8)
)


plt.imshow(
    correlation_matrix.values,
    aspect="auto"
)


plt.colorbar(
    label="Correlation"
)


plt.xticks(
    range(len(TICKERS)),
    TICKERS,
    rotation=45
)


plt.yticks(
    range(len(TICKERS)),
    TICKERS
)


for i in range(len(TICKERS)):

    for j in range(len(TICKERS)):

        plt.text(
            j,
            i,
            f"{correlation_matrix.iloc[i,j]:.2f}",
            ha="center",
            va="center"
        )


plt.title(
    "Daily Log Return Correlation Matrix"
)


plt.tight_layout()


plt.savefig(
    FIGURE_016_DIR /
    "return_correlation_heatmap.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# ============================================================
# 8. EMPIRICAL VS NORMAL
# ============================================================

for ticker in TICKERS:

    r = (
        log_returns[ticker]
        .dropna()
    )


    mu = r.mean()

    sigma = r.std()


    x = np.linspace(
        r.min(),
        r.max(),
        1000
    )


    normal_density = (
        stats.norm.pdf(
            x,
            loc=mu,
            scale=sigma
        )
    )


    plt.figure(
        figsize=(11, 6)
    )


    plt.hist(
        r,
        bins=80,
        density=True,
        alpha=0.70,
        label="Empirical"
    )


    plt.plot(
        x,
        normal_density,
        linewidth=2,
        label="Fitted Normal"
    )


    plt.axvline(
        mu,
        linestyle="--",
        linewidth=1.5,
        label=f"Mean = {mu:.5f}"
    )


    plt.title(
        f"{ticker} Daily Log Returns: Empirical vs Normal"
    )


    plt.xlabel(
        "Daily Log Return"
    )


    plt.ylabel(
        "Density"
    )


    plt.legend()


    plt.grid(
        alpha=0.20
    )


    plt.tight_layout()


    plt.savefig(
        FIGURE_016_DIR /
        f"{ticker}_empirical_vs_normal.png",
        dpi=200,
        bbox_inches="tight"
    )


    plt.show()

    plt.close()


# ============================================================
# 9. Q-Q PLOTS
# ============================================================

for ticker in TICKERS:

    r = (
        log_returns[ticker]
        .dropna()
    )


    plt.figure(
        figsize=(7, 7)
    )


    stats.probplot(
        r,
        dist="norm",
        plot=plt
    )


    plt.title(
        f"{ticker} Daily Log Returns -- Normal Q-Q Plot"
    )


    plt.tight_layout()


    plt.savefig(
        FIGURE_016_DIR /
        f"{ticker}_normal_QQ_plot.png",
        dpi=200,
        bbox_inches="tight"
    )


    plt.show()

    plt.close()


# ============================================================
# 10. AUTOCORRELATION OF RETURNS
# ============================================================

acf_return_rows = []


for ticker in TICKERS:

    r = (
        log_returns[ticker]
        .dropna()
    )


    values = acf(
        r,
        nlags=40,
        fft=True
    )


    for lag, value in enumerate(values):

        acf_return_rows.append({

            "Ticker":
                ticker,

            "Lag":
                lag,

            "Autocorrelation":
                value
        })


acf_returns = pd.DataFrame(
    acf_return_rows
)


acf_returns.to_csv(
    DATA_DIR /
    "01_6_return_autocorrelation.csv",
    index=False
)


# ============================================================
# 11. RETURN ACF PLOTS
# ============================================================

for ticker in TICKERS:

    r = (
        log_returns[ticker]
        .dropna()
    )


    values = acf(
        r,
        nlags=40,
        fft=True
    )


    plt.figure(
        figsize=(11, 6)
    )


    plt.stem(
        range(len(values)),
        values
    )


    plt.axhline(
        0,
        linewidth=1
    )


    plt.title(
        f"{ticker} Daily Log Returns -- Autocorrelation"
    )


    plt.xlabel(
        "Lag"
    )


    plt.ylabel(
        "ACF"
    )


    plt.grid(
        axis="y",
        alpha=0.20
    )


    plt.tight_layout()


    plt.savefig(
        FIGURE_016_DIR /
        f"{ticker}_return_autocorrelation.png",
        dpi=200,
        bbox_inches="tight"
    )


    plt.show()

    plt.close()


# ============================================================
# 12. SQUARED RETURN AUTOCORRELATION
# ============================================================

acf_squared_rows = []


for ticker in TICKERS:

    r = (
        log_returns[ticker]
        .dropna()
    )


    squared = r ** 2


    values = acf(
        squared,
        nlags=40,
        fft=True
    )


    for lag, value in enumerate(values):

        acf_squared_rows.append({

            "Ticker":
                ticker,

            "Lag":
                lag,

            "Squared_Return_ACF":
                value
        })


acf_squared = pd.DataFrame(
    acf_squared_rows
)


acf_squared.to_csv(
    DATA_DIR /
    "01_6_squared_return_autocorrelation.csv",
    index=False
)


# ============================================================
# 13. SQUARED RETURN ACF PLOTS
# ============================================================

for ticker in TICKERS:

    r = (
        log_returns[ticker]
        .dropna()
    )


    values = acf(
        r ** 2,
        nlags=40,
        fft=True
    )


    plt.figure(
        figsize=(11, 6)
    )


    plt.stem(
        range(len(values)),
        values
    )


    plt.axhline(
        0,
        linewidth=1
    )


    plt.title(
        f"{ticker} Squared Returns -- Autocorrelation"
    )


    plt.xlabel(
        "Lag"
    )


    plt.ylabel(
        "ACF"
    )


    plt.grid(
        axis="y",
        alpha=0.20
    )


    plt.tight_layout()


    plt.savefig(
        FIGURE_016_DIR /
        f"{ticker}_squared_return_autocorrelation.png",
        dpi=200,
        bbox_inches="tight"
    )


    plt.show()

    plt.close()


# ============================================================
# 14. ROLLING MEAN
# ============================================================

rolling_mean_20 = (
    log_returns
    .rolling(20)
    .mean()
)


rolling_mean_20.to_csv(
    DATA_DIR /
    "01_6_20day_rolling_mean.csv"
)


# ============================================================
# 15. ROLLING VOLATILITY
# ============================================================

rolling_vol_20 = (
    log_returns
    .rolling(20)
    .std()
    * np.sqrt(252)
)


rolling_vol_20.to_csv(
    DATA_DIR /
    "01_6_20day_rolling_annualized_volatility.csv"
)


# ============================================================
# 16. ROLLING VOLATILITY PLOTS
# ============================================================

for ticker in TICKERS:

    plt.figure(
        figsize=(12, 6)
    )


    plt.plot(
        rolling_vol_20.index,
        rolling_vol_20[ticker]
    )


    plt.title(
        f"{ticker} -- 20-Day Rolling Annualized Volatility"
    )


    plt.xlabel(
        "Date"
    )


    plt.ylabel(
        "Annualized Volatility"
    )


    plt.grid(
        alpha=0.20
    )


    plt.tight_layout()


    plt.savefig(
        FIGURE_016_DIR /
        f"{ticker}_20day_rolling_volatility.png",
        dpi=200,
        bbox_inches="tight"
    )


    plt.show()

    plt.close()


# Notebook cell 2
# ============================================================
# FinSight -- 01.7
# PERFORMANCE, RISK & DRAWDOWN
# ============================================================


FIGURE_017_DIR = (
    FIGURE_DIR /
    "01_7_performance_drawdown"
)

FIGURE_017_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 1. CUMULATIVE WEALTH
# ============================================================

normalized_wealth = np.exp(
    log_returns
    .fillna(0)
    .cumsum()
)


normalized_wealth.to_csv(
    DATA_DIR /
    "normalized_cumulative_wealth.csv"
)


# ============================================================
# 2. PLOT CUMULATIVE WEALTH
# ============================================================

plt.figure(
    figsize=(14, 7)
)


for ticker in TICKERS:

    plt.plot(
        normalized_wealth.index,
        normalized_wealth[ticker],
        label=ticker
    )


plt.title(
    "Normalized Cumulative Wealth"
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "Growth of $1"
)


plt.legend(
    ncol=2
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_017_DIR /
    "normalized_cumulative_wealth.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# ============================================================
# 3. TOTAL RETURN AND CAGR
# ============================================================

performance_rows = []


for ticker in TICKERS:

    wealth = (
        normalized_wealth[ticker]
        .dropna()
    )


    r = (
        log_returns[ticker]
        .dropna()
    )


    final_wealth = wealth.iloc[-1]


    total_return = (
        final_wealth - 1
    )


    years = (
        wealth.index[-1]
        -
        wealth.index[0]
    ).days / 365.25


    if years > 0:

        CAGR = (
            final_wealth
            ** (1 / years)
            - 1
        )

    else:

        CAGR = np.nan


    annualized_return = (
        r.mean()
        * 252
    )


    annualized_volatility = (
        r.std()
        * np.sqrt(252)
    )


    sharpe = (
        annualized_return
        /
        annualized_volatility
    )


    performance_rows.append({

        "Ticker":
            ticker,

        "Final_Wealth":
            final_wealth,

        "Total_Return":
            total_return,

        "CAGR":
            CAGR,

        "Annualized_Return":
            annualized_return,

        "Annualized_Volatility":
            annualized_volatility,

        "Sharpe_Ratio":
            sharpe,

        "Best_Day":
            r.max(),

        "Worst_Day":
            r.min(),

        "Positive_Day_%":
            (r > 0).mean() * 100
    })


performance_summary = pd.DataFrame(
    performance_rows
)


performance_summary.to_csv(
    DATA_DIR /
    "01_7_performance_summary.csv",
    index=False
)


# ============================================================
# 4. DRAWDOWN
# ============================================================

drawdown = pd.DataFrame(
    index=normalized_wealth.index
)


for ticker in TICKERS:

    running_peak = (
        normalized_wealth[ticker]
        .cummax()
    )


    drawdown[ticker] = (
        normalized_wealth[ticker]
        /
        running_peak
        - 1
    )


drawdown.to_csv(
    DATA_DIR /
    "drawdown_series.csv"
)


# ============================================================
# 5. DRAWDOWN PLOT
# ============================================================

plt.figure(
    figsize=(14, 7)
)


for ticker in TICKERS:

    plt.plot(
        drawdown.index,
        drawdown[ticker],
        label=ticker
    )


plt.axhline(
    0,
    linewidth=1
)


plt.title(
    "Historical Drawdowns"
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "Drawdown"
)


plt.legend(
    ncol=2
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_017_DIR /
    "historical_drawdowns.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# ============================================================
# 6. MAXIMUM DRAWDOWN
# ============================================================

drawdown_rows = []


for ticker in TICKERS:

    dd = drawdown[ticker]


    maximum_drawdown = dd.min()


    trough_date = dd.idxmin()


    peak_date = (
        normalized_wealth[ticker]
        .loc[:trough_date]
        .idxmax()
    )


    peak_value = (
        normalized_wealth[ticker]
        .loc[peak_date]
    )


    after_trough = (
        normalized_wealth[ticker]
        .loc[trough_date:]
    )


    recovery_candidates = (
        after_trough[
            after_trough >= peak_value
        ]
    )


    if len(recovery_candidates) > 0:

        recovery_date = (
            recovery_candidates
            .index[0]
        )

        recovery_days = (
            recovery_date -
            trough_date
        ).days

    else:

        recovery_date = pd.NaT

        recovery_days = np.nan


    drawdown_rows.append({

        "Ticker":
            ticker,

        "Maximum_Drawdown":
            maximum_drawdown,

        "Peak_Date":
            peak_date,

        "Trough_Date":
            trough_date,

        "Recovery_Date":
            recovery_date,

        "Recovery_Calendar_Days":
            recovery_days
    })


drawdown_summary = pd.DataFrame(
    drawdown_rows
)


drawdown_summary.to_csv(
    DATA_DIR /
    "drawdown_summary.csv",
    index=False
)


# ============================================================
# 7. CURRENT DRAWDOWN
# ============================================================

current_drawdown = pd.DataFrame({

    "Ticker":
        TICKERS,

    "Current_Drawdown": [

        drawdown[ticker].iloc[-1]

        for ticker in TICKERS
    ]
})


current_drawdown.to_csv(
    DATA_DIR /
    "current_drawdown.csv",
    index=False
)


# ============================================================
# 8. CALMAR RATIO
# ============================================================

calmar = []


for ticker in TICKERS:

    CAGR = (
        performance_summary
        .loc[
            performance_summary["Ticker"]
            == ticker,
            "CAGR"
        ]
        .iloc[0]
    )


    max_dd = abs(
        drawdown[ticker].min()
    )


    if max_dd > 0:

        calmar_ratio = (
            CAGR /
            max_dd
        )

    else:

        calmar_ratio = np.nan


    calmar.append({

        "Ticker":
            ticker,

        "CAGR":
            CAGR,

        "Maximum_Drawdown":
            -max_dd,

        "Calmar_Ratio":
            calmar_ratio
    })


calmar_df = pd.DataFrame(
    calmar
)


calmar_df.to_csv(
    DATA_DIR /
    "calmar_ratio.csv",
    index=False
)


# ============================================================
# 9. ROLLING SHARPE
# ============================================================

rolling_sharpe = (
    log_returns
    .rolling(252)
    .mean()
    /
    log_returns
    .rolling(252)
    .std()
    *
    np.sqrt(252)
)


rolling_sharpe.to_csv(
    DATA_DIR /
    "rolling_sharpe_ratio.csv"
)


# ============================================================
# 10. ROLLING SHARPE PLOT
# ============================================================

plt.figure(
    figsize=(14, 7)
)


for ticker in TICKERS:

    plt.plot(
        rolling_sharpe.index,
        rolling_sharpe[ticker],
        label=ticker
    )


plt.axhline(
    0,
    linewidth=1
)


plt.title(
    "252-Day Rolling Sharpe Ratio"
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "Sharpe Ratio"
)


plt.legend(
    ncol=2
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_017_DIR /
    "rolling_sharpe_ratio.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# ============================================================
# 11. COMBINED RISK-PERFORMANCE TABLE
# ============================================================

performance_risk_summary = (
    performance_summary

    .merge(
        drawdown_summary,
        on="Ticker"
    )

    .merge(
        current_drawdown,
        on="Ticker"
    )

    .merge(
        calmar_df[
            [
                "Ticker",
                "Calmar_Ratio"
            ]
        ],
        on="Ticker"
    )
)


performance_risk_summary.to_csv(
    DATA_DIR /
    "01_7_performance_risk_summary.csv",
    index=False
)


print("=" * 80)
print("01.7 -- PERFORMANCE & RISK")
print("=" * 80)


print(
    performance_risk_summary[
        [
            "Ticker",
            "Total_Return",
            "CAGR",
            "Annualized_Volatility",
            "Sharpe_Ratio",
            "Maximum_Drawdown",
            "Calmar_Ratio"
        ]
    ]
    .round(4)
    .to_string(index=False)
)


# Notebook cell 3
# ============================================================
# FinSight -- 01.8
# MARKET REGIME ANALYSIS
# ============================================================


FIGURE_018_DIR = (
    FIGURE_DIR /
    "figures" /
    "01_8_market_regimes"
)

FIGURE_018_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 1. FIND SPY PRICE
# ============================================================

SPY_PRICE_COLUMN = price_columns["SPY"]


df["SPY_Price"] = (
    pd.to_numeric(
        df[SPY_PRICE_COLUMN],
        errors="coerce"
    )
)


df["SPY_Return"] = (
    log_returns["SPY"]
)


# ============================================================
# 2. FIND VIX
# ============================================================

vix_candidates = [

    "VIX_Close",
    "VIX_close",
    "VIX",
    "VIX_Index",
    "VIX_Value"
]


VIX_COLUMN = None


for column in vix_candidates:

    if column in df.columns:

        VIX_COLUMN = column

        break


if VIX_COLUMN is None:

    # Try case-insensitive search

    for column in df.columns:

        if str(column).lower() == "vix":

            VIX_COLUMN = column

            break


if VIX_COLUMN is None:

    raise ValueError(
        "VIX column was not found in the master dataset."
    )


df["VIX"] = (
    pd.to_numeric(
        df[VIX_COLUMN],
        errors="coerce"
    )
)


print(
    f"VIX column used: {VIX_COLUMN}"
)


# ============================================================
# 3. SPY MOVING AVERAGES
# ============================================================

df["SPY_MA_20"] = (
    df["SPY_Price"]
    .rolling(20)
    .mean()
)


df["SPY_MA_50"] = (
    df["SPY_Price"]
    .rolling(50)
    .mean()
)


df["SPY_MA_200"] = (
    df["SPY_Price"]
    .rolling(200)
    .mean()
)


# ============================================================
# 4. SPY MOMENTUM
# ============================================================

df["SPY_Momentum_20D"] = (
    df["SPY_Price"]
    .pct_change(20)
)


df["SPY_Momentum_60D"] = (
    df["SPY_Price"]
    .pct_change(60)
)


df["SPY_Momentum_252D"] = (
    df["SPY_Price"]
    .pct_change(252)
)


# ============================================================
# 5. REALIZED VOLATILITY
# ============================================================

df["SPY_Realized_Vol_20D"] = (
    df["SPY_Return"]
    .rolling(20)
    .std()
    * np.sqrt(252)
)


df["SPY_Realized_Vol_60D"] = (
    df["SPY_Return"]
    .rolling(60)
    .std()
    * np.sqrt(252)
)


# ============================================================
# 6. VIX FEATURES
# ============================================================

df["VIX_MA_20"] = (
    df["VIX"]
    .rolling(20)
    .mean()
)


df["VIX_Change_1D"] = (
    df["VIX"]
    .pct_change()
)


df["VIX_Change_5D"] = (
    df["VIX"]
    .pct_change(5)
)


df["VIX_Change_20D"] = (
    df["VIX"]
    .pct_change(20)
)


# ============================================================
# 7. VIX QUANTILES
# ============================================================

vix_q25 = (
    df["VIX"]
    .quantile(0.25)
)


vix_q50 = (
    df["VIX"]
    .quantile(0.50)
)


vix_q75 = (
    df["VIX"]
    .quantile(0.75)
)


print("\nVIX thresholds:")

print(
    f"25% = {vix_q25:.4f}"
)

print(
    f"50% = {vix_q50:.4f}"
)

print(
    f"75% = {vix_q75:.4f}"
)


# ============================================================
# 8. VIX REGIME
# ============================================================

def classify_vix(vix):

    if pd.isna(vix):

        return np.nan

    if vix <= vix_q25:

        return "Low Vol"

    elif vix <= vix_q75:

        return "Normal Vol"

    else:

        return "High Vol"


df["VIX_Regime"] = (
    df["VIX"]
    .apply(classify_vix)
)


# ============================================================
# 9. TREND REGIME
# ============================================================

df["Trend_Regime"] = np.where(

    df["SPY_Price"]
    >
    df["SPY_MA_200"],

    "Bull",

    "Bear"
)


# ============================================================
# 10. FOUR-STATE MARKET REGIME
# ============================================================

def classify_market_regime(row):

    if (
        pd.isna(row["SPY_MA_200"])
        or
        pd.isna(row["VIX"])
    ):

        return np.nan


    bull = (
        row["SPY_Price"]
        >
        row["SPY_MA_200"]
    )


    high_vol = (
        row["VIX"]
        >
        vix_q75
    )


    if bull and not high_vol:

        return "Bull / Low Vol"

    elif bull and high_vol:

        return "Bull / High Vol"

    elif not bull and not high_vol:

        return "Bear / Low Vol"

    else:

        return "Bear / High Vol"


df["Market_Regime"] = (
    df.apply(
        classify_market_regime,
        axis=1
    )
)


# ============================================================
# 11. NUMERIC REGIME CODE
# ============================================================

regime_mapping = {

    "Bear / High Vol": 0,

    "Bear / Low Vol": 1,

    "Bull / High Vol": 2,

    "Bull / Low Vol": 3
}


df["Market_Regime_Code"] = (
    df["Market_Regime"]
    .map(regime_mapping)
)


# ============================================================
# 12. REGIME FREQUENCY
# ============================================================

regime_counts = (
    df["Market_Regime"]
    .value_counts()
    .rename_axis("Regime")
    .reset_index(
        name="Trading_Days"
    )
)


regime_counts["Percentage"] = (
    regime_counts["Trading_Days"]
    /
    regime_counts["Trading_Days"].sum()
    *
    100
)


regime_counts.to_csv(
    DATA_DIR /
    "01_8_market_regime_counts.csv",
    index=False
)


print("\n")
print("=" * 80)
print("MARKET REGIME FREQUENCY")
print("=" * 80)


print(
    regime_counts
    .round(2)
    .to_string(index=False)
)


# ============================================================
# 13. SPY PERFORMANCE BY REGIME
# ============================================================

regime_performance_rows = []


for regime in (
    df["Market_Regime"]
    .dropna()
    .unique()
):

    r = (
        df.loc[
            df["Market_Regime"]
            == regime,
            "SPY_Return"
        ]
        .dropna()
    )


    if len(r) == 0:

        continue


    annualized_return = (
        r.mean()
        * 252
    )


    annualized_volatility = (
        r.std()
        * np.sqrt(252)
    )


    sharpe = (
        annualized_return
        /
        annualized_volatility
    )


    regime_performance_rows.append({

        "Regime":
            regime,

        "Observations":
            len(r),

        "Mean_Daily_Return":
            r.mean(),

        "Annualized_Return":
            annualized_return,

        "Annualized_Volatility":
            annualized_volatility,

        "Sharpe":
            sharpe,

        "Positive_Day_%":
            (r > 0).mean() * 100,

        "Best_Day":
            r.max(),

        "Worst_Day":
            r.min()
    })


regime_performance = pd.DataFrame(
    regime_performance_rows
)


regime_performance.to_csv(
    DATA_DIR /
    "01_8_market_regime_performance.csv",
    index=False
)


print("\n")
print(
    regime_performance
    .round(4)
    .to_string(index=False)
)


# ============================================================
# 14. TRANSITION MATRIX
# ============================================================

regime_series = (
    df["Market_Regime"]
    .dropna()
)


transition_counts = pd.crosstab(

    regime_series.shift(1),

    regime_series

)


transition_probabilities = (
    transition_counts
    .div(
        transition_counts.sum(
            axis=1
        ),
        axis=0
    )
)


transition_counts.to_csv(
    DATA_DIR /
    "01_8_market_regime_transition_counts.csv"
)


transition_probabilities.to_csv(
    DATA_DIR /
    "01_8_market_regime_transition_matrix.csv"
)


print("\n")
print("=" * 80)
print("REGIME TRANSITION MATRIX")
print("=" * 80)


print(
    transition_probabilities
    .round(4)
)


# ============================================================
# 15. REGIME EPISODES
# ============================================================

episodes = []


current_regime = None

start_date = None

duration = 0

previous_date = None


for date, regime in (
    df["Market_Regime"]
    .items()
):

    if pd.isna(regime):

        continue


    if (
        current_regime is None
        or
        regime != current_regime
    ):

        if current_regime is not None:

            episodes.append({

                "Regime":
                    current_regime,

                "Start":
                    start_date,

                "End":
                    previous_date,

                "Duration_Trading_Days":
                    duration
            })


        current_regime = regime

        start_date = date

        duration = 1


    else:

        duration += 1


    previous_date = date


# Final episode

if current_regime is not None:

    episodes.append({

        "Regime":
            current_regime,

        "Start":
            start_date,

        "End":
            previous_date,

        "Duration_Trading_Days":
            duration
    })


episodes_df = pd.DataFrame(
    episodes
)


episodes_df.to_csv(
    DATA_DIR /
    "01_8_market_regime_episodes.csv",
    index=False
)


# ============================================================
# 16. REGIME DURATION SUMMARY
# ============================================================

regime_duration_summary = (
    episodes_df
    .groupby("Regime")
    ["Duration_Trading_Days"]
    .agg(
        Number_of_Episodes="count",
        Average_Duration="mean",
        Median_Duration="median",
        Maximum_Duration="max",
        Minimum_Duration="min"
    )
    .reset_index()
)


regime_duration_summary.to_csv(
    DATA_DIR /
    "01_8_market_regime_duration_summary.csv",
    index=False
)


# ============================================================
# 17. SPY PRICE + 200 DAY MA
# ============================================================

plt.figure(
    figsize=(14, 7)
)


plt.plot(
    df.index,
    df["SPY_Price"],
    label="SPY"
)


plt.plot(
    df.index,
    df["SPY_MA_200"],
    label="200-Day MA"
)


plt.title(
    "SPY Price and 200-Day Moving Average"
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "Price"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_018_DIR /
    "SPY_price_200_day_MA.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# ============================================================
# 18. VIX THRESHOLDS
# ============================================================

plt.figure(
    figsize=(14, 7)
)


plt.plot(
    df.index,
    df["VIX"],
    label="VIX"
)


plt.axhline(
    vix_q25,
    linestyle="--",
    linewidth=1,
    label=f"25% = {vix_q25:.2f}"
)


plt.axhline(
    vix_q75,
    linestyle="--",
    linewidth=1,
    label=f"75% = {vix_q75:.2f}"
)


plt.title(
    "VIX with Historical Regime Thresholds"
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "VIX"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_018_DIR /
    "VIX_regime_thresholds.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# ============================================================
# 19. REGIME TIMELINE
# ============================================================

plt.figure(
    figsize=(14, 5)
)


plt.step(
    df.index,
    df["Market_Regime_Code"],
    where="post"
)


plt.yticks(
    [0, 1, 2, 3],
    [
        "Bear / High Vol",
        "Bear / Low Vol",
        "Bull / High Vol",
        "Bull / Low Vol"
    ]
)


plt.title(
    "Market Regime Timeline"
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "Market Regime"
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_018_DIR /
    "market_regime_timeline.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# ============================================================
# 20. REGIME FREQUENCY PLOT
# ============================================================

plt.figure(
    figsize=(10, 6)
)


plt.bar(
    regime_counts["Regime"],
    regime_counts["Trading_Days"]
)


plt.title(
    "Market Regime Frequency"
)


plt.xlabel(
    "Regime"
)


plt.ylabel(
    "Trading Days"
)


plt.xticks(
    rotation=20
)


plt.grid(
    axis="y",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_018_DIR /
    "market_regime_frequency.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# ============================================================
# 21. SAVE MARKET REGIME DATASET
# ============================================================

market_regime_dataset = df[
    [
        "SPY_Price",
        "SPY_MA_20",
        "SPY_MA_50",
        "SPY_MA_200",
        "SPY_Momentum_20D",
        "SPY_Momentum_60D",
        "SPY_Momentum_252D",
        "SPY_Realized_Vol_20D",
        "SPY_Realized_Vol_60D",
        "VIX",
        "VIX_MA_20",
        "VIX_Change_1D",
        "VIX_Change_5D",
        "VIX_Change_20D",
        "VIX_Regime",
        "Trend_Regime",
        "Market_Regime",
        "Market_Regime_Code"
    ]
].copy()


market_regime_dataset.to_csv(
    DATA_DIR /
    "01_8_market_regime_dataset.csv"
)


# Notebook cell 4
# ============================================================
# FinSight -- 01.9
# FEATURE ENGINEERING
#
# PURPOSE:
#
# Create ML-ready features from:
#
#     1. Historical returns
#     2. Momentum
#     3. Rolling volatility
#     4. VIX
#     5. Cross-asset information
#     6. Market regimes
#     7. Calendar information
#
# TARGET:
#
#     Next-day SPY log return
#
# ============================================================


FIGURE_019_DIR = (
    FIGURE_DIR /
    "figures" /
    "01_9_feature_engineering"
)

FIGURE_019_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 1. START FEATURE DATAFRAME
# ============================================================

features = pd.DataFrame(
    index=df.index
)


# ============================================================
# 2. SPY LAGGED RETURNS
# ============================================================
#
# Important:
#
# We use SHIFT.
#
# SPY_Return_Lag_1
# means yesterday's return.
#
# This prevents using today's return to predict today's
# return.
#
# ============================================================

for lag in [
    1,
    2,
    3,
    5,
    10,
    20
]:

    features[
        f"SPY_Return_Lag_{lag}"
    ] = (
        log_returns["SPY"]
        .shift(lag)
    )


# ============================================================
# 3. LAGGED RETURNS FOR ALL ASSETS
# ============================================================

for ticker in TICKERS:

    for lag in [
        1,
        2,
        5
    ]:

        features[
            f"{ticker}_Return_Lag_{lag}"
        ] = (
            log_returns[ticker]
            .shift(lag)
        )


# ============================================================
# 4. SPY ROLLING RETURN FEATURES
# ============================================================

features["SPY_Rolling_Mean_5D"] = (
    log_returns["SPY"]
    .shift(1)
    .rolling(5)
    .mean()
)


features["SPY_Rolling_Mean_10D"] = (
    log_returns["SPY"]
    .shift(1)
    .rolling(10)
    .mean()
)


features["SPY_Rolling_Mean_20D"] = (
    log_returns["SPY"]
    .shift(1)
    .rolling(20)
    .mean()
)


features["SPY_Rolling_Vol_5D"] = (
    log_returns["SPY"]
    .shift(1)
    .rolling(5)
    .std()
    * np.sqrt(252)
)


features["SPY_Rolling_Vol_10D"] = (
    log_returns["SPY"]
    .shift(1)
    .rolling(10)
    .std()
    * np.sqrt(252)
)


features["SPY_Rolling_Vol_20D"] = (
    log_returns["SPY"]
    .shift(1)
    .rolling(20)
    .std()
    * np.sqrt(252)
)


# ============================================================
# 5. MOMENTUM FEATURES
# ============================================================

features["SPY_Momentum_5D"] = (
    df["SPY_Price"]
    .pct_change(5)
    .shift(1)
)


features["SPY_Momentum_10D"] = (
    df["SPY_Price"]
    .pct_change(10)
    .shift(1)
)


features["SPY_Momentum_20D"] = (
    df["SPY_Price"]
    .pct_change(20)
    .shift(1)
)


features["SPY_Momentum_60D"] = (
    df["SPY_Price"]
    .pct_change(60)
    .shift(1)
)


features["SPY_Momentum_252D"] = (
    df["SPY_Price"]
    .pct_change(252)
    .shift(1)
)


# ============================================================
# 6. DISTANCE FROM MOVING AVERAGES
# ============================================================

features["SPY_Distance_MA20"] = (
    (
        df["SPY_Price"]
        /
        df["SPY_MA_20"]
    )
    - 1
).shift(1)


features["SPY_Distance_MA50"] = (
    (
        df["SPY_Price"]
        /
        df["SPY_MA_50"]
    )
    - 1
).shift(1)


features["SPY_Distance_MA200"] = (
    (
        df["SPY_Price"]
        /
        df["SPY_MA_200"]
    )
    - 1
).shift(1)


# ============================================================
# 7. VIX FEATURES
# ============================================================

features["VIX_Lag_1"] = (
    df["VIX"]
    .shift(1)
)


features["VIX_Lag_2"] = (
    df["VIX"]
    .shift(2)
)


features["VIX_Lag_5"] = (
    df["VIX"]
    .shift(5)
)


features["VIX_Change_1D"] = (
    df["VIX"]
    .pct_change()
    .shift(1)
)


features["VIX_Change_5D"] = (
    df["VIX"]
    .pct_change(5)
    .shift(1)
)


features["VIX_Change_20D"] = (
    df["VIX"]
    .pct_change(20)
    .shift(1)
)


features["VIX_MA20_Ratio"] = (
    (
        df["VIX"]
        /
        df["VIX_MA_20"]
    )
    - 1
).shift(1)


# ============================================================
# 8. REALIZED VOLATILITY FEATURES
# ============================================================

features["SPY_Realized_Vol_20D"] = (
    df["SPY_Realized_Vol_20D"]
    .shift(1)
)


features["SPY_Realized_Vol_60D"] = (
    df["SPY_Realized_Vol_60D"]
    .shift(1)
)


# ============================================================
# 9. CROSS-ASSET MOMENTUM
# ============================================================

for ticker in TICKERS:

    features[
        f"{ticker}_Momentum_20D"
    ] = (
        prices[ticker]
        .pct_change(20)
        .shift(1)
    )


# ============================================================
# 10. CROSS-ASSET VOLATILITY
# ============================================================

for ticker in TICKERS:

    features[
        f"{ticker}_Volatility_20D"
    ] = (
        log_returns[ticker]
        .shift(1)
        .rolling(20)
        .std()
        * np.sqrt(252)
    )


# ============================================================
# 11. MARKET REGIME FEATURES
# ============================================================

features["Market_Regime_Code"] = (
    df["Market_Regime_Code"]
    .shift(1)
)


# One-hot regime variables

regime_dummies = pd.get_dummies(
    df["Market_Regime"],
    prefix="Regime",
    dtype=int
).shift(1)


features = pd.concat(
    [
        features,
        regime_dummies
    ],
    axis=1
)


# ============================================================
# 12. TREND REGIME
# ============================================================

features["Bull_Market"] = (
    (
        df["Trend_Regime"]
        == "Bull"
    )
    .astype(int)
    .shift(1)
)


# ============================================================
# 13. VIX REGIME
# ============================================================

vix_dummies = pd.get_dummies(
    df["VIX_Regime"],
    prefix="VIX_Regime",
    dtype=int
).shift(1)


features = pd.concat(
    [
        features,
        vix_dummies
    ],
    axis=1
)


# ============================================================
# 14. CALENDAR FEATURES
# ============================================================

features["Day_of_Week"] = (
    df.index.dayofweek
)


features["Month"] = (
    df.index.month
)


features["Quarter"] = (
    df.index.quarter
)


# Cyclical encoding

features["Day_of_Week_Sin"] = (
    np.sin(
        2 * np.pi *
        features["Day_of_Week"]
        / 5
    )
)


features["Day_of_Week_Cos"] = (
    np.cos(
        2 * np.pi *
        features["Day_of_Week"]
        / 5
    )
)


features["Month_Sin"] = (
    np.sin(
        2 * np.pi *
        features["Month"]
        / 12
    )
)


features["Month_Cos"] = (
    np.cos(
        2 * np.pi *
        features["Month"]
        / 12
    )
)


# ============================================================
# 15. CROSS-ASSET MARKET BREADTH
# ============================================================
#
# How many assets had positive returns yesterday?
#
# ============================================================

lagged_asset_returns = (
    log_returns
    .shift(1)
)


features["Number_Positive_Assets"] = (
    (
        lagged_asset_returns > 0
    )
    .sum(axis=1)
)


features["Percentage_Positive_Assets"] = (
    features["Number_Positive_Assets"]
    /
    len(TICKERS)
)


# ============================================================
# 16. CROSS-ASSET AVERAGE RETURN
# ============================================================

features["Average_Asset_Return_Lag1"] = (
    lagged_asset_returns
    .mean(axis=1)
)


features["Cross_Asset_Return_Dispersion"] = (
    lagged_asset_returns
    .std(axis=1)
)


# ============================================================
# 17. TARGET
# ============================================================
#
# Predict NEXT DAY SPY return.
#
# Target at date t:
#
#     SPY return at t+1
#
# Therefore:
#
#     shift(-1)
#
# ============================================================

features["Target_SPY_Next_Day_Return"] = (
    log_returns["SPY"]
    .shift(-1)
)


# ============================================================
# 18. CLASSIFICATION TARGET
# ============================================================
#
# 1 = positive next-day return
# 0 = non-positive next-day return
#
# This will be useful for XGBoost classification.
#
# ============================================================

features["Target_SPY_Next_Day_Direction"] = (
    (
        features[
            "Target_SPY_Next_Day_Return"
        ]
        > 0
    )
    .astype(int)
)


# ============================================================
# 19. CLEAN FEATURE DATASET
# ============================================================

feature_dataset = (
    features
    .copy()
)


# Replace infinity

feature_dataset = (
    feature_dataset
    .replace(
        [np.inf, -np.inf],
        np.nan
    )
)


# ============================================================
# 20. FEATURE DATASET SUMMARY
# ============================================================

print("=" * 80)
print("01.9 -- FEATURE ENGINEERING")
print("=" * 80)


print("\nNumber of rows:")
print(
    feature_dataset.shape[0]
)


print("\nNumber of columns:")
print(
    feature_dataset.shape[1]
)


print("\nMissing values:")
print(
    feature_dataset.isna()
    .sum()
    .sort_values(
        ascending=False
    )
    .head(20)
)


# ============================================================
# 21. SAVE RAW FEATURE DATASET
# ============================================================

feature_dataset.to_csv(
    DATA_DIR /
    "01_9_feature_dataset_raw.csv"
)


# ============================================================
# 22. CREATE ML-READY DATASET
# ============================================================
#
# For classical ML:
#
# Remove rows where required features or target are missing.
#
# ============================================================

target_columns = [

    "Target_SPY_Next_Day_Return",

    "Target_SPY_Next_Day_Direction"
]


ml_dataset = (
    feature_dataset
    .dropna(
        subset=target_columns
    )
    .copy()
)


# Remove remaining rows with missing feature values

ml_dataset = (
    ml_dataset
    .dropna()
)


# ============================================================
# 23. SAVE ML DATASET
# ============================================================

ml_dataset.to_csv(
    DATA_DIR /
    "01_9_ml_ready_dataset.csv"
)


# ============================================================
# 24. FEATURE LIST
# ============================================================

feature_columns = [

    column

    for column in ml_dataset.columns

    if column not in target_columns
]


feature_list = pd.DataFrame({

    "Feature":
        feature_columns,

    "Data_Type":
        [
            str(
                ml_dataset[column].dtype
            )

            for column in feature_columns
        ],

    "Missing_Count":
        [
            ml_dataset[column]
            .isna()
            .sum()

            for column in feature_columns
        ]
})


feature_list.to_csv(
    DATA_DIR /
    "01_9_feature_list.csv",
    index=False
)


# ============================================================
# 25. FEATURE SUMMARY STATISTICS
# ============================================================

feature_summary = (
    ml_dataset[
        feature_columns
    ]
    .describe()
    .T
)


feature_summary.to_csv(
    DATA_DIR /
    "01_9_feature_summary_statistics.csv"
)


# ============================================================
# 26. FEATURE CORRELATION WITH TARGET
# ============================================================

target_correlation = (
    ml_dataset[
        feature_columns
        +
        [
            "Target_SPY_Next_Day_Return"
        ]
    ]
    .corr()
    [
        "Target_SPY_Next_Day_Return"
    ]
    .drop(
        "Target_SPY_Next_Day_Return"
    )
    .sort_values()
)


target_correlation_df = (
    target_correlation
    .reset_index()
)


target_correlation_df.columns = [

    "Feature",

    "Correlation_with_Next_Day_SPY_Return"
]


target_correlation_df.to_csv(
    DATA_DIR /
    "01_9_feature_target_correlation.csv",
    index=False
)


# ============================================================
# 27. FEATURE-TARGET CORRELATION PLOT
# ============================================================

top_features = (
    target_correlation
    .abs()
    .sort_values(
        ascending=False
    )
    .head(20)
    .index
)


top_correlations = (
    target_correlation
    .loc[
        top_features
    ]
    .sort_values()
)


plt.figure(
    figsize=(10, 8)
)


plt.barh(
    range(
        len(top_correlations)
    ),
    top_correlations.values
)


plt.yticks(
    range(
        len(top_correlations)
    ),
    top_correlations.index
)


plt.title(
    "Top 20 Features by Absolute Correlation with Next-Day SPY Return"
)


plt.xlabel(
    "Correlation"
)


plt.grid(
    axis="x",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_019_DIR /
    "top_feature_target_correlations.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# ============================================================
# 28. TARGET DISTRIBUTION
# ============================================================

plt.figure(
    figsize=(11, 6)
)


plt.hist(
    ml_dataset[
        "Target_SPY_Next_Day_Return"
    ],
    bins=80,
    density=True,
    alpha=0.75
)


plt.axvline(
    0,
    linestyle="--",
    linewidth=1.5
)


plt.title(
    "Distribution of Next-Day SPY Log Returns"
)


plt.xlabel(
    "Next-Day SPY Log Return"
)


plt.ylabel(
    "Density"
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_019_DIR /
    "next_day_SPY_return_distribution.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# ============================================================
# 29. CLASS BALANCE
# ============================================================

class_balance = (
    ml_dataset[
        "Target_SPY_Next_Day_Direction"
    ]
    .value_counts()
    .sort_index()
    .rename_axis("Class")
    .reset_index(
        name="Observations"
    )
)


class_balance["Percentage"] = (
    class_balance["Observations"]
    /
    class_balance["Observations"].sum()
    *
    100
)


class_balance.to_csv(
    DATA_DIR /
    "01_9_target_class_balance.csv",
    index=False
)


print("\n")
print("=" * 80)
print("TARGET CLASS BALANCE")
print("=" * 80)


print(
    class_balance
    .round(2)
    .to_string(index=False)
)


# ============================================================
# 30. TIME-ORDERED TRAIN/VALIDATION/TEST SPLIT
# ============================================================
#
# IMPORTANT:
#
# We DO NOT randomly shuffle financial time series.
#
# Chronological split:
#
# 70%  Train
# 15%  Validation
# 15%  Test
#
# ============================================================

n = len(
    ml_dataset
)


train_end = int(
    n * 0.70
)


validation_end = int(
    n * 0.85
)


train_data = (
    ml_dataset
    .iloc[:train_end]
    .copy()
)


validation_data = (
    ml_dataset
    .iloc[
        train_end:
        validation_end
    ]
    .copy()
)


test_data = (
    ml_dataset
    .iloc[
        validation_end:
    ]
    .copy()
)


print("\n")
print("=" * 80)
print("TIME-ORDERED DATA SPLIT")
print("=" * 80)


print(
    f"Train:      {len(train_data):,}"
)


print(
    f"Validation: {len(validation_data):,}"
)


print(
    f"Test:       {len(test_data):,}"
)


print(
    "\nTrain period:"
)


print(
    train_data.index.min(),
    "to",
    train_data.index.max()
)


print(
    "\nValidation period:"
)


print(
    validation_data.index.min(),
    "to",
    validation_data.index.max()
)


print(
    "\nTest period:"
)


print(
    test_data.index.min(),
    "to",
    test_data.index.max()
)


# ============================================================
# 31. SAVE SPLITS
# ============================================================

train_data.to_csv(
    DATA_DIR /
    "01_9_train_dataset.csv"
)


validation_data.to_csv(
    DATA_DIR /
    "01_9_validation_dataset.csv"
)


test_data.to_csv(
    DATA_DIR /
    "01_9_test_dataset.csv"
)


# ============================================================
# 32. FEATURE MATRIX AND TARGETS
# ============================================================

X_train = (
    train_data[
        feature_columns
    ]
)


X_validation = (
    validation_data[
        feature_columns
    ]
)


X_test = (
    test_data[
        feature_columns
    ]
)


y_train_regression = (
    train_data[
        "Target_SPY_Next_Day_Return"
    ]
)


y_validation_regression = (
    validation_data[
        "Target_SPY_Next_Day_Return"
    ]
)


y_test_regression = (
    test_data[
        "Target_SPY_Next_Day_Return"
    ]
)


y_train_classification = (
    train_data[
        "Target_SPY_Next_Day_Direction"
    ]
)


y_validation_classification = (
    validation_data[
        "Target_SPY_Next_Day_Direction"
    ]
)


y_test_classification = (
    test_data[
        "Target_SPY_Next_Day_Direction"
    ]
)


# ============================================================
# 33. FINAL DATA LEAKAGE CHECK
# ============================================================

print("\n")
print("=" * 80)
print("LOOK-AHEAD / DATA LEAKAGE CHECK")
print("=" * 80)


print(
    "Latest training date:",
    X_train.index.max()
)


print(
    "Earliest validation date:",
    X_validation.index.min()
)


print(
    "Latest validation date:",
    X_validation.index.max()
)


print(
    "Earliest test date:",
    X_test.index.min()
)


if (
    X_train.index.max()
    <
    X_validation.index.min()
    <
    X_test.index.min()
):

    print(
        "\n Chronological split verified."
    )

else:

    print(
        "\n Check chronological ordering."
    )


# ============================================================
# 34. FINAL FEATURE ENGINEERING SUMMARY
# ============================================================

print("\n")
print("=" * 80)
print("01.9 FINAL SUMMARY")
print("=" * 80)


print(
    f"\nTotal ML features: {len(feature_columns)}"
)


print(
    f"Total ML observations: {len(ml_dataset):,}"
)


print(
    f"Training observations: {len(train_data):,}"
)


print(
    f"Validation observations: {len(validation_data):,}"
)


print(
    f"Testing observations: {len(test_data):,}"
)


print(
    "\nTarget:"
)


print(
    "Regression-->  Next-day SPY log return"
)


print(
    "Classification-->  Next-day SPY direction"
)
