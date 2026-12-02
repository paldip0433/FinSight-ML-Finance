"""FinSight experiment: 03_volatility_risk.
Exported from the executed research notebook.
Requires the original sequential experiment context.
"""


# Notebook cell 249
# ============================================================
# FinSight -- 03.1
# GARCH & VOLATILITY
# RETURN-SERIES PREPARATION
#

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats

from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf

print("=" * 80)
print("03.1 -- RETURN-SERIES PREPARATION")
print("=" * 80)


# Notebook cell 250
# ============================================================
# 03.1.2 -- FIND MASTER DATASET
# ============================================================

print("=" * 80)
print("SEARCHING FOR MASTER DATASET")
print("=" * 80)


candidate_dataframes = []


for variable_name, variable_value in list(globals().items()):

    if isinstance(variable_value, pd.DataFrame):

        columns_as_text = " ".join(
            [str(col) for col in variable_value.columns]
        ).upper()

        if "SPY" in columns_as_text:

            candidate_dataframes.append(
                (
                    variable_name,
                    variable_value.shape,
                    list(variable_value.columns)
                )
            )


for item in candidate_dataframes:

    print(
        f"\nDataFrame: {item[0]}"
    )

    print(
        f"Shape: {item[1]}"
    )

    print(
        "SPY-related columns:"
    )

    print(
        [
            col
            for col in item[2]
            if "SPY" in str(col).upper()
        ]
    )


# Notebook cell 251
# ============================================================
# 03.1.3 -- SELECT MASTER DATASET
# ============================================================


preferred_names = [
    "master_dataset",
    "master_data",
    "master_df",
    "df_master",
    "data_master",
    "master"
]


master_df = None


for name in preferred_names:

    if name in globals():

        if isinstance(
            globals()[name],
            pd.DataFrame
        ):

            master_df = globals()[name].copy()

            print(
                f"Master dataset found: {name}"
            )

            break




if master_df is None:

    for variable_name, variable_value in list(
        globals().items()
    ):

        if isinstance(
            variable_value,
            pd.DataFrame
        ):

            columns_as_text = " ".join(
                [
                    str(col)
                    for col in variable_value.columns
                ]
            ).upper()

            if (
                "SPY" in columns_as_text
                and
                any(
                    "RETURN" in str(col).upper()
                    for col in variable_value.columns
                )
            ):

                master_df = (
                    variable_value.copy()
                )

                print(
                    f"Master dataset automatically "
                    f"identified as: {variable_name}"
                )

                break


if master_df is None:

    raise ValueError(
        "Could not automatically identify the "
        "master dataset. Please check the DataFrame "
        "name used earlier in the notebook."
    )


print(
    "\nMaster dataset shape:",
    master_df.shape
)


# Notebook cell 252
# ============================================================
# 03.1.4 -- SPY COLUMN INSPECTION
# ============================================================

spy_columns = [

    col
    for col in master_df.columns
    if "SPY" in str(col).upper()
]


print("=" * 80)
print("SPY-RELATED COLUMNS")
print("=" * 80)


for i, col in enumerate(
    spy_columns,
    start=1
):

    print(
        f"{i:3d}. {col}"
    )


# Notebook cell 253
# ============================================================
# 03.1.5 -- IDENTIFY RAW SPY RETURN
# ============================================================

return_candidates = [

    col
    for col in master_df.columns

    if (
        "SPY" in str(col).upper()
        and
        "RETURN" in str(col).upper()
        and
        "LAG" not in str(col).upper()
        and
        "ROLLING" not in str(col).upper()
        and
        "MOMENTUM" not in str(col).upper()
    )
]


print("=" * 80)
print("POSSIBLE RAW SPY RETURN COLUMNS")
print("=" * 80)


for col in return_candidates:

    print(
        col
    )


# Notebook cell 254
# ============================================================
# 03.1.6 -- SELECT RAW SPY RETURN
# ============================================================

preferred_return_names = [

    "SPY_Return",

    "SPY_Log_Return",

    "SPY_Daily_Return",

    "SPY_LogReturn"
]


spy_return_column = None


for name in preferred_return_names:

    if name in master_df.columns:

        spy_return_column = name

        break


if spy_return_column is None:

    if len(return_candidates) == 1:

        spy_return_column = (
            return_candidates[0]
        )

    else:

        raise ValueError(
            "Could not uniquely identify the raw "
            "SPY return column. Check the output "
            "of 03.1.5 and set spy_return_column "
            "manually."
        )


print(
    "Selected SPY return column:",
    spy_return_column
)


# Notebook cell 255
# ============================================================
# 03.1.7 -- IDENTIFY DATE COLUMN
# ============================================================

date_candidates = [

    col
    for col in master_df.columns

    if str(col).lower()
    in [
        "date",
        "datetime",
        "timestamp",
        "time"
    ]
]


print("=" * 80)
print("DATE CANDIDATES")
print("=" * 80)


print(
    date_candidates
)


# Notebook cell 256
# ============================================================
# 03.1.8 -- CREATE GARCH DATAFRAME
# ============================================================

if len(date_candidates) > 0:

    date_column = date_candidates[0]

    garch_df = master_df[
        [
            date_column,
            spy_return_column
        ]
    ].copy()

    garch_df[
        date_column
    ] = pd.to_datetime(
        garch_df[
            date_column
        ]
    )

    garch_df = (
        garch_df
        .sort_values(
            date_column
        )
        .reset_index(drop=True)
    )

    garch_df = (
        garch_df
        .set_index(
            date_column
        )
    )

else:

    # If date is already the index
    garch_df = master_df[
        [
            spy_return_column
        ]
    ].copy()

    garch_df.index = pd.to_datetime(
        garch_df.index
    )

    garch_df = (
        garch_df
        .sort_index()
    )


garch_df = garch_df.rename(
    columns={
        spy_return_column:
            "SPY_Return"
    }
)


print("=" * 80)
print("GARCH DATASET CREATED")
print("=" * 80)


print(
    garch_df.head()
)


print(
    "\nShape:",
    garch_df.shape
)


# Notebook cell 257
# ============================================================
# 03.1.9 -- DATA QUALITY CHECKS
# ============================================================

print("=" * 80)
print("GARCH DATA QUALITY CHECKS")
print("=" * 80)


print(
    "\nNumber of observations:",
    len(garch_df)
)


print(
    "\nStart date:",
    garch_df.index.min()
)


print(
    "End date:",
    garch_df.index.max()
)


print(
    "\nMissing returns:",
    garch_df[
        "SPY_Return"
    ].isna().sum()
)


print(
    "Infinite returns:",
    np.isinf(
        garch_df[
            "SPY_Return"
        ]
    ).sum()
)


print(
    "Duplicate dates:",
    garch_df.index.duplicated().sum()
)


print(
    "Non-monotonic dates:",
    not garch_df.index.is_monotonic_increasing
)


# Notebook cell 258
# ============================================================
# 03.1.10 -- CLEAN RETURN SERIES
# ============================================================

before_cleaning = len(
    garch_df
)


garch_df = (
    garch_df[
        [
            "SPY_Return"
        ]
    ]
    .replace(
        [np.inf, -np.inf],
        np.nan
    )
    .dropna()
)


after_cleaning = len(
    garch_df
)


print("=" * 80)
print("RETURN SERIES CLEANING")
print("=" * 80)


print(
    "Observations before cleaning:",
    before_cleaning
)


print(
    "Observations after cleaning:",
    after_cleaning
)


print(
    "Observations removed:",
    before_cleaning - after_cleaning
)


# Notebook cell 259
# ============================================================
# 03.1.11 -- RETURN SCALE CHECK
# ============================================================

return_summary = (
    garch_df[
        "SPY_Return"
    ]
    .describe(
        percentiles=[
            0.01,
            0.05,
            0.25,
            0.50,
            0.75,
            0.95,
            0.99
        ]
    )
)


print("=" * 80)
print("SPY RETURN SCALE CHECK")
print("=" * 80)


print(
    return_summary
    .to_string()
)


print(
    "\nMaximum absolute return:",
    garch_df[
        "SPY_Return"
    ].abs().max()
)


# Notebook cell 260
# ============================================================
# 03.1.12 -- GARCH RETURN SCALE
# ============================================================

garch_df[
    "SPY_Return_Pct"
] = (
    garch_df[
        "SPY_Return"
    ]
    * 100
)


print("=" * 80)
print("GARCH RETURN SERIES")
print("=" * 80)


print(
    garch_df[
        [
            "SPY_Return",
            "SPY_Return_Pct"
        ]
    ]
    .head(10)
)

# ============================================================
# FinSight -- 03.1.5 SECTION OUTPUT DIRECTORY
# ============================================================

FIGURE_03_DIR = (
    FIGURE_DIR.parent /
    "03 -- GARCH & Volatility" /
    "figures"
)

RESULTS_03_DIR = (
    FIGURE_DIR.parent /
    "03 -- GARCH & Volatility" /
    "results"
)


FIGURE_03_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_03_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# Notebook cell 261
# ============================================================
# 03.1.13 -- RETURN DESCRIPTIVE STATISTICS
# ============================================================

returns = (
    garch_df[
        "SPY_Return_Pct"
    ]
)


garch_statistics = pd.Series({

    "Observations":
        returns.count(),

    "Mean":
        returns.mean(),

    "Std_Dev":
        returns.std(),

    "Variance":
        returns.var(),

    "Minimum":
        returns.min(),

    "Maximum":
        returns.max(),

    "Skewness":
        stats.skew(
            returns,
            bias=False
        ),

    "Kurtosis":
        stats.kurtosis(
            returns,
            fisher=True,
            bias=False
        ),

    "Jarque_Bera":
        stats.jarque_bera(
            returns
        ).statistic,

    "Jarque_Bera_pvalue":
        stats.jarque_bera(
            returns
        ).pvalue
})


print("=" * 80)
print("SPY RETURN DESCRIPTIVE STATISTICS")
print("=" * 80)


print(
    garch_statistics
    .round(8)
    .to_string()
)


# Notebook cell 262
# ============================================================
# 03.1.14 -- AUGMENTED DICKEY-FULLER TEST
# ============================================================

adf_result = adfuller(
    returns,
    autolag="AIC"
)


adf_statistic = adf_result[0]
adf_pvalue = adf_result[1]


print("=" * 80)
print("ADF STATIONARITY TEST")
print("=" * 80)


print(
    "ADF statistic:",
    round(
        adf_statistic,
        6
    )
)


print(
    "p-value:",
    round(
        adf_pvalue,
        6
    )
)


print(
    "Used lags:",
    adf_result[2]
)


print(
    "Number of observations:",
    adf_result[3]
)


print("\nCritical values:")


for key, value in (
    adf_result[4]
).items():

    print(
        f"{key}: {value:.6f}"
    )


# Notebook cell 263
# ============================================================
# 03.1.15 -- SPY RETURN SERIES
# ============================================================

plt.figure(
    figsize=(14, 6)
)


plt.plot(
    garch_df.index,
    garch_df[
        "SPY_Return_Pct"
    ],
    linewidth=0.8
)


plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "Daily Return (%)"
)


plt.title(
    "SPY Daily Returns"
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_1_SPY_daily_returns.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 264
# ============================================================
# 03.1.16 -- SQUARED RETURNS
# ============================================================

garch_df[
    "Squared_Return"
] = (
    garch_df[
        "SPY_Return_Pct"
    ] ** 2
)


plt.figure(
    figsize=(14, 6)
)


plt.plot(
    garch_df.index,
    garch_df[
        "Squared_Return"
    ],
    linewidth=0.8
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "Squared Return"
)


plt.title(
    "SPY Squared Returns -- Volatility Clustering Diagnostic"
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_1_SPY_squared_returns.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 265
# ============================================================
# 03.1.17 -- ROLLING VOLATILITY
# ============================================================

garch_df[
    "Rolling_Vol_20D"
] = (

    garch_df[
        "SPY_Return_Pct"
    ]
    .rolling(
        20
    )
    .std()

    *
    np.sqrt(252)
)


plt.figure(
    figsize=(14, 6)
)


plt.plot(
    garch_df.index,
    garch_df[
        "Rolling_Vol_20D"
    ],
    linewidth=1
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "Annualized Volatility (%)"
)


plt.title(
    "SPY 20-Day Rolling Annualized Volatility"
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_1_SPY_rolling_volatility_20D.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 266
# ============================================================
# 03.1.18 -- ACF OF RETURNS
# ============================================================

fig, ax = plt.subplots(
    figsize=(11, 6)
)


plot_acf(
    returns,
    lags=30,
    alpha=0.05,
    ax=ax
)


ax.set_title(
    "SPY Returns -- Autocorrelation"
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_1_SPY_returns_ACF.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 267
# ============================================================
# 03.1.19 -- ACF OF SQUARED RETURNS
# ============================================================

fig, ax = plt.subplots(
    figsize=(11, 6)
)


plot_acf(
    garch_df[
        "Squared_Return"
    ].dropna(),
    lags=30,
    alpha=0.05,
    ax=ax
)


ax.set_title(
    "SPY Squared Returns -- Autocorrelation"
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_1_SPY_squared_returns_ACF.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 268
# ============================================================
# 03.1.20 -- EXTREME RETURNS
# ============================================================

largest_positive_returns = (
    garch_df[
        "SPY_Return_Pct"
    ]
    .nlargest(10)
)


largest_negative_returns = (
    garch_df[
        "SPY_Return_Pct"
    ]
    .nsmallest(10)
)


print("=" * 80)
print("10 LARGEST POSITIVE SPY RETURNS")
print("=" * 80)


print(
    largest_positive_returns
    .round(4)
    .to_string()
)


print("\n")


print("=" * 80)
print("10 LARGEST NEGATIVE SPY RETURNS")
print("=" * 80)


print(
    largest_negative_returns
    .round(4)
    .to_string()
)


# Notebook cell 269
# ============================================================
# 03.1.21 -- SAVE GARCH PREPARATION RESULTS
# ============================================================

garch_df.to_csv(
    RESULTS_03_DIR /
    "03_1_garch_return_series.csv"
)


garch_statistics.to_csv(
    RESULTS_03_DIR /
    "03_1_return_statistics.csv"
)


pd.DataFrame({

    "Test":
        [
            "ADF"
        ],

    "Statistic":
        [
            adf_statistic
        ],

    "P_Value":
        [
            adf_pvalue
        ],

    "Used_Lags":
        [
            adf_result[2]
        ],

    "Observations":
        [
            adf_result[3]
        ]
}).to_csv(
    RESULTS_03_DIR /
    "03_1_stationarity_test.csv",
    index=False
)


largest_positive_returns.to_csv(
    RESULTS_03_DIR /
    "03_1_largest_positive_returns.csv"
)


largest_negative_returns.to_csv(
    RESULTS_03_DIR /
    "03_1_largest_negative_returns.csv"
)


print(
    " 03.1 result files saved."
)


# Notebook cell 270
# ============================================================
# 03.1.22 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 03.1 RETURN SERIES PREPARATION COMPLETE")
print("=" * 80)


print(
    "\nObservations:",
    len(garch_df)
)


print(
    "Start:",
    garch_df.index.min()
)


print(
    "End:",
    garch_df.index.max()
)


print(
    "\nMean daily return (%):",
    round(
        returns.mean(),
        6
    )
)


print(
    "Daily volatility (%):",
    round(
        returns.std(),
        6
    )
)


print(
    "Skewness:",
    round(
        stats.skew(
            returns,
            bias=False
        ),
        6
    )
)


print(
    "Excess kurtosis:",
    round(
        stats.kurtosis(
            returns,
            fisher=True,
            bias=False
        ),
        6
    )
)


print(
    "\nADF p-value:",
    round(
        adf_pvalue,
        8
    )
)


print(
    "\nMissing values:",
    garch_df[
        "SPY_Return_Pct"
    ].isna().sum()
)


print(
    "Infinite values:",
    np.isinf(
        garch_df[
            "SPY_Return_Pct"
        ]
    ).sum()
)


print("\n")


print("=" * 80)
print("03.1 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 03.2 -- VOLATILITY CLUSTERING & ARCH EFFECT"
)


# Notebook cell 271
# ============================================================
# FinSight -- 03.2
# FORMAL ARCH EFFECT TESTING
# ============================================================

from statsmodels.stats.diagnostic import (
    het_arch,
    acorr_ljungbox
)

from statsmodels.graphics.tsaplots import (
    plot_pacf
)

print("=" * 80)
print("03.2 -- FORMAL ARCH EFFECT TESTING")
print("=" * 80)


# Notebook cell 272
# ============================================================
# 03.2.2 -- PREPARE RETURN SERIES
# ============================================================

arch_returns = (
    garch_df[
        "SPY_Return_Pct"
    ]
    .dropna()
)


arch_squared_returns = (
    arch_returns ** 2
)


print(
    "Observations:",
    len(arch_returns)
)


print(
    "Mean return (%):",
    round(
        arch_returns.mean(),
        6
    )
)


print(
    "Standard deviation (%):",
    round(
        arch_returns.std(),
        6
    )
)


# Notebook cell 273
# ============================================================
# 03.2.3 -- LJUNG-BOX TEST: RAW RETURNS
# ============================================================

raw_return_lags = [
    1,
    5,
    10,
    20,
    30
]


ljung_box_returns = (
    acorr_ljungbox(
        arch_returns,
        lags=raw_return_lags,
        return_df=True
    )
)


print("=" * 80)
print("LJUNG-BOX TEST -- RAW RETURNS")
print("=" * 80)


print(
    ljung_box_returns
    .round(8)
    .to_string()
)


# Notebook cell 274
# ============================================================
# 03.2.4 -- LJUNG-BOX TEST: SQUARED RETURNS
# ============================================================

ljung_box_squared_returns = (
    acorr_ljungbox(
        arch_squared_returns,
        lags=raw_return_lags,
        return_df=True
    )
)


print("=" * 80)
print("LJUNG-BOX TEST -- SQUARED RETURNS")
print("=" * 80)


print(
    ljung_box_squared_returns
    .round(8)
    .to_string()
)


# Notebook cell 275
# ============================================================
# 03.2.5 -- ENGLE ARCH LM TEST
# ============================================================

arch_lags = [
    1,
    5,
    10,
    20,
    30
]


arch_test_results = []


for lag in arch_lags:

    lm_statistic, lm_pvalue, f_statistic, f_pvalue = (
        het_arch(
            arch_returns,
            nlags=lag
        )
    )


    arch_test_results.append({

        "Lag":
            lag,

        "LM_Statistic":
            lm_statistic,

        "LM_P_Value":
            lm_pvalue,

        "F_Statistic":
            f_statistic,

        "F_P_Value":
            f_pvalue
    })


arch_test_results = pd.DataFrame(
    arch_test_results
)


print("=" * 80)
print("ENGLE ARCH LM TEST")
print("=" * 80)


print(
    arch_test_results
    .round(8)
    .to_string(index=False)
)


# Notebook cell 276
# ============================================================
# 03.2.6 -- SQUARED RETURN ACF
# ============================================================

fig, ax = plt.subplots(
    figsize=(12, 6)
)


plot_acf(
    arch_squared_returns,
    lags=40,
    alpha=0.05,
    ax=ax
)


ax.set_title(
    "SPY Squared Returns -- ACF"
)


ax.set_xlabel(
    "Lag"
)


ax.set_ylabel(
    "Autocorrelation"
)


ax.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_2_squared_returns_ACF_40_lags.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 277
# ============================================================
# 03.2.7 -- PACF OF SQUARED RETURNS
# ============================================================

fig, ax = plt.subplots(
    figsize=(12, 6)
)


plot_pacf(
    arch_squared_returns,
    lags=40,
    alpha=0.05,
    method="ywm",
    ax=ax
)


ax.set_title(
    "SPY Squared Returns -- PACF"
)


ax.set_xlabel(
    "Lag"
)


ax.set_ylabel(
    "Partial Autocorrelation"
)


ax.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_2_squared_returns_PACF_40_lags.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 278
# ============================================================
# 03.2.8 -- ARCH TEST DECISION
# ============================================================

arch_test_summary = arch_test_results.copy()


arch_test_summary[
    "Reject_H0_at_5pct"
] = (
    arch_test_summary[
        "LM_P_Value"
    ] < 0.05
)


arch_test_summary[
    "Reject_H0_at_1pct"
] = (
    arch_test_summary[
        "LM_P_Value"
    ] < 0.01
)


print("=" * 80)
print("ARCH TEST DECISION SUMMARY")
print("=" * 80)


print(
    arch_test_summary[
        [
            "Lag",
            "LM_Statistic",
            "LM_P_Value",
            "Reject_H0_at_5pct",
            "Reject_H0_at_1pct"
        ]
    ]
    .round(8)
    .to_string(index=False)
)


# Notebook cell 279
# ============================================================
# 03.2.9 -- AUTOMATIC ARCH CONCLUSION
# ============================================================

minimum_arch_pvalue = (
    arch_test_results[
        "LM_P_Value"
    ].min()
)


print("=" * 80)
print("ARCH EFFECT CONCLUSION")
print("=" * 80)


print(
    "Minimum ARCH LM p-value:",
    f"{minimum_arch_pvalue:.10g}"
)


if minimum_arch_pvalue < 0.05:

    print(
        "\nConclusion:"
    )

    print(
        "Reject the null hypothesis of "
        "no ARCH effects."
    )

    print(
        "There is statistical evidence of "
        "conditional heteroskedasticity."
    )

    print(
        "GARCH-family volatility models are "
        "therefore justified."
    )

else:

    print(
        "\nConclusion:"
    )

    print(
        "The ARCH LM test does not reject "
        "the null at the 5% level."
    )


# Notebook cell 280
# ============================================================
# 03.2.10 -- AUTOCORRELATION COMPARISON
# ============================================================

acf_comparison = []


for lag in raw_return_lags:

    raw_acf = (
        arch_returns
        .autocorr(
            lag=lag
        )
    )


    squared_acf = (
        arch_squared_returns
        .autocorr(
            lag=lag
        )
    )


    acf_comparison.append({

        "Lag":
            lag,

        "Return_ACF":
            raw_acf,

        "Squared_Return_ACF":
            squared_acf
    })


acf_comparison = pd.DataFrame(
    acf_comparison
)


print("=" * 80)
print("RETURN VS SQUARED-RETURN AUTOCORRELATION")
print("=" * 80)


print(
    acf_comparison
    .round(8)
    .to_string(index=False)
)


# Notebook cell 281
# ============================================================
# 03.2.11 -- RETURN VS SQUARED RETURN ACF
# ============================================================

plt.figure(
    figsize=(11, 6)
)


plt.plot(
    acf_comparison[
        "Lag"
    ],
    acf_comparison[
        "Return_ACF"
    ],
    marker="o",
    label="Returns"
)


plt.plot(
    acf_comparison[
        "Lag"
    ],
    acf_comparison[
        "Squared_Return_ACF"
    ],
    marker="o",
    label="Squared Returns"
)


plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)


plt.xlabel(
    "Lag"
)


plt.ylabel(
    "Autocorrelation"
)


plt.title(
    "SPY Returns vs Squared Returns -- Autocorrelation"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_2_returns_vs_squared_returns_ACF.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 282
# ============================================================
# 03.2.12 -- SAVE ARCH DIAGNOSTICS
# ============================================================

ljung_box_returns.to_csv(
    RESULTS_03_DIR /
    "03_2_ljung_box_raw_returns.csv"
)


ljung_box_squared_returns.to_csv(
    RESULTS_03_DIR /
    "03_2_ljung_box_squared_returns.csv"
)


arch_test_results.to_csv(
    RESULTS_03_DIR /
    "03_2_arch_lm_test.csv",
    index=False
)


acf_comparison.to_csv(
    RESULTS_03_DIR /
    "03_2_return_vs_squared_return_acf.csv",
    index=False
)


print(
    " 03.2 diagnostic files saved."
)


# Notebook cell 283
# ============================================================
# 03.2.13 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 03.2 ARCH EFFECT TESTING COMPLETE")
print("=" * 80)


print("\nARCH LM TEST:")


print(
    arch_test_results[
        [
            "Lag",
            "LM_Statistic",
            "LM_P_Value"
        ]
    ]
    .round(8)
    .to_string(index=False)
)


print("\n")


print(
    "Squared-return Ljung-Box p-values:"
)


print(
    ljung_box_squared_returns[
        "lb_pvalue"
    ]
    .round(10)
    .to_string()
)


print("\n")


if minimum_arch_pvalue < 0.05:

    print(
        " ARCH effects detected."
    )

    print(
        " GARCH modelling is statistically justified."
    )

else:

    print(
        " No significant ARCH effect detected "
        "at the 5% level."
    )


print("\n")
print("=" * 80)
print("03.2 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 03.3 -- GARCH(1,1) MODEL"
)


# Notebook cell 284
# ============================================================
# FinSight -- 03.3
# GARCH(1,1)
# ============================================================

try:
    from arch import arch_model

    print(" arch package is available.")

except ImportError:

    print("arch package not found.")
    print("Installing arch package...")
    get_ipython().run_line_magic('pip', 'install arch')
    from arch import arch_model
    print(" arch package has been installed and imported.")


# Notebook cell 285
# ============================================================
# 03.3.2 -- PREPARE GARCH SERIES
# ============================================================

garch_returns = (
    garch_df[
        "SPY_Return_Pct"
    ]
    .dropna()
    .copy()
)


print("=" * 80)
print("GARCH(1,1) DATA")
print("=" * 80)

print(
    "Observations:",
    len(garch_returns)
)

print(
    "Start:",
    garch_returns.index.min()
)

print(
    "End:",
    garch_returns.index.max()
)

print(
    "Mean return (%):",
    round(
        garch_returns.mean(),
        6
    )
)

print(
    "Std deviation (%):",
    round(
        garch_returns.std(),
        6
    )
)


# Notebook cell 286
# ============================================================
# 03.3.3 -- FIT GARCH(1,1)
# ============================================================

garch11_model = arch_model(

    garch_returns,

    mean="Constant",

    vol="GARCH",

    p=1,

    q=1,

    dist="normal",

    rescale=False
)


garch11_result = (
    garch11_model.fit(
        update_freq=0,
        disp="off"
    )
)


print("=" * 80)
print("GARCH(1,1) -- MODEL SUMMARY")
print("=" * 80)


print(
    garch11_result.summary()
)


# Notebook cell 287
# ============================================================
# 03.3.4 -- GARCH PARAMETERS
# ============================================================

garch11_parameters = (
    garch11_result.params
)


print("=" * 80)
print("GARCH(1,1) PARAMETER ESTIMATES")
print("=" * 80)


print(
    garch11_parameters
    .round(8)
    .to_string()
)


# Notebook cell 288
# ============================================================
# 03.3.5 -- VOLATILITY PERSISTENCE
# ============================================================

omega = (
    garch11_result.params[
        "omega"
    ]
)


alpha = (
    garch11_result.params[
        "alpha[1]"
    ]
)


beta = (
    garch11_result.params[
        "beta[1]"
    ]
)


volatility_persistence = (
    alpha + beta
)


print("=" * 80)
print("GARCH(1,1) VOLATILITY PERSISTENCE")
print("=" * 80)


print(
    "Omega:",
    round(
        omega,
        8
    )
)


print(
    "Alpha:",
    round(
        alpha,
        8
    )
)


print(
    "Beta:",
    round(
        beta,
        8
    )
)


print(
    "Alpha + Beta:",
    round(
        volatility_persistence,
        8
    )
)


# Notebook cell 289
# ============================================================
# 03.3.6 -- VOLATILITY SHOCK HALF-LIFE
# ============================================================

if (
    0 < volatility_persistence < 1
):

    volatility_half_life = (
        np.log(0.5)
        /
        np.log(
            volatility_persistence
        )
    )

else:

    volatility_half_life = np.nan


print("=" * 80)
print("VOLATILITY SHOCK HALF-LIFE")
print("=" * 80)


print(
    "Alpha + Beta:",
    round(
        volatility_persistence,
        8
    )
)


print(
    "Approximate half-life:",
    round(
        volatility_half_life,
        4
    ),
    "trading days"
)


# Notebook cell 290
# ============================================================
# 03.3.7 -- CONDITIONAL VOLATILITY
# ============================================================

garch11_conditional_variance = (
    garch11_result
    .conditional_volatility
    ** 2
)


garch11_conditional_volatility = (
    garch11_result
    .conditional_volatility
)


garch_df[
    "GARCH11_Volatility"
] = (
    garch11_conditional_volatility
)


print("=" * 80)
print("GARCH(1,1) CONDITIONAL VOLATILITY")
print("=" * 80)


print(
    garch_df[
        [
            "SPY_Return_Pct",
            "GARCH11_Volatility"
        ]
    ]
    .tail(10)
    .round(6)
)


# Notebook cell 291
# ============================================================
# 03.3.8 -- GARCH CONDITIONAL VOLATILITY PLOT
# ============================================================

fig, ax1 = plt.subplots(
    figsize=(14, 7)
)


ax1.plot(
    garch_df.index,
    garch_df[
        "SPY_Return_Pct"
    ],
    linewidth=0.7,
    alpha=0.6,
    label="SPY Return (%)"
)


ax1.set_xlabel(
    "Date"
)


ax1.set_ylabel(
    "SPY Return (%)"
)


ax2 = ax1.twinx()


ax2.plot(
    garch_df.index,
    garch_df[
        "GARCH11_Volatility"
    ],
    linewidth=1.2,
    label="GARCH Conditional Volatility"
)


ax2.set_ylabel(
    "Conditional Volatility (%)"
)


ax1.set_title(
    "SPY Returns and GARCH(1,1) Conditional Volatility"
)


ax1.grid(
    alpha=0.20
)


fig.tight_layout()


fig.savefig(
    FIGURE_03_DIR /
    "03_3_GARCH11_conditional_volatility.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 292
# ============================================================
# 03.3.9 -- STANDARDIZED RESIDUALS
# ============================================================

garch11_standardized_residuals = (
    garch11_result
    .std_resid
    .dropna()
)


print("=" * 80)
print("GARCH(1,1) STANDARDIZED RESIDUALS")
print("=" * 80)


print(
    garch11_standardized_residuals
    .describe()
    .round(6)
)


# Notebook cell 293
# ============================================================
# 03.3.10 -- ACF STANDARDIZED RESIDUALS
# ============================================================

fig, ax = plt.subplots(
    figsize=(12, 6)
)


plot_acf(
    garch11_standardized_residuals,
    lags=30,
    alpha=0.05,
    ax=ax
)


ax.set_title(
    "GARCH(1,1) Standardized Residuals -- ACF"
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_3_GARCH11_standardized_residuals_ACF.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 294
# ============================================================
# 03.3.11 -- ACF SQUARED STANDARDIZED RESIDUALS
# ============================================================

standardized_residuals_squared = (
    garch11_standardized_residuals ** 2
)


fig, ax = plt.subplots(
    figsize=(12, 6)
)


plot_acf(
    standardized_residuals_squared,
    lags=30,
    alpha=0.05,
    ax=ax
)


ax.set_title(
    "GARCH(1,1) Squared Standardized Residuals -- ACF"
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_3_GARCH11_squared_standardized_residuals_ACF.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 295
# ============================================================
# 03.3.12 -- POST-GARCH ARCH TEST
# ============================================================

post_garch_arch_results = []


for lag in [
    5,
    10,
    20,
    30
]:

    lm_stat, lm_pvalue, f_stat, f_pvalue = (
        het_arch(
            garch11_standardized_residuals,
            nlags=lag
        )
    )


    post_garch_arch_results.append({

        "Lag":
            lag,

        "LM_Statistic":
            lm_stat,

        "LM_P_Value":
            lm_pvalue,

        "F_Statistic":
            f_stat,

        "F_P_Value":
            f_pvalue
    })


post_garch_arch_results = pd.DataFrame(
    post_garch_arch_results
)


print("=" * 80)
print("POST-GARCH ARCH LM TEST")
print("=" * 80)


print(
    post_garch_arch_results
    .round(8)
    .to_string(index=False)
)


# Notebook cell 296
# ============================================================
# 03.3.13 -- POST-GARCH LJUNG-BOX TESTS
# ============================================================

lb_standardized = (
    acorr_ljungbox(
        garch11_standardized_residuals,
        lags=[
            5,
            10,
            20,
            30
        ],
        return_df=True
    )
)


lb_squared_standardized = (
    acorr_ljungbox(
        standardized_residuals_squared,
        lags=[
            5,
            10,
            20,
            30
        ],
        return_df=True
    )
)


print("=" * 80)
print("POST-GARCH LJUNG-BOX -- STANDARDIZED RESIDUALS")
print("=" * 80)


print(
    lb_standardized
    .round(8)
    .to_string()
)


print("\n")


print("=" * 80)
print("POST-GARCH LJUNG-BOX -- SQUARED STANDARDIZED RESIDUALS")
print("=" * 80)


print(
    lb_squared_standardized
    .round(8)
    .to_string()
)


# Notebook cell 297
# ============================================================
# 03.3.14-- STANDARDIZED RESIDUAL NORMALITY
# ============================================================

standardized_skewness = stats.skew(
    garch11_standardized_residuals,
    bias=False
)


standardized_kurtosis = stats.kurtosis(
    garch11_standardized_residuals,
    fisher=True,
    bias=False
)


jb_result = stats.jarque_bera(
    garch11_standardized_residuals
)


print("=" * 80)
print("GARCH(1,1) STANDARDIZED RESIDUAL NORMALITY")
print("=" * 80)


print(
    "Skewness:",
    round(
        standardized_skewness,
        6
    )
)


print(
    "Excess kurtosis:",
    round(
        standardized_kurtosis,
        6
    )
)


print(
    "Jarque-Bera statistic:",
    round(
        jb_result.statistic,
        6
    )
)


print(
    "Jarque-Bera p-value:",
    f"{jb_result.pvalue:.10g}"
)


# Notebook cell 298
# ============================================================
# 03.3.15 -- Q-Q PLOT
# ============================================================

plt.figure(
    figsize=(8, 8)
)


stats.probplot(
    garch11_standardized_residuals,
    dist="norm",
    plot=plt
)


plt.title(
    "GARCH(1,1) Standardized Residuals -- Normal Q-Q Plot"
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_3_GARCH11_standardized_residuals_QQ.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 299
# ============================================================
# 03.3.16 -- GARCH MODEL SUMMARY TABLE
# ============================================================

garch11_summary_table = pd.DataFrame({

    "Parameter": [
        "mu",
        "omega",
        "alpha[1]",
        "beta[1]"
    ],

    "Estimate": [

        garch11_result.params["mu"],

        garch11_result.params["omega"],

        garch11_result.params["alpha[1]"],

        garch11_result.params["beta[1]"]
    ],

    "P_Value": [

        garch11_result.pvalues["mu"],

        garch11_result.pvalues["omega"],

        garch11_result.pvalues["alpha[1]"],

        garch11_result.pvalues["beta[1]"]
    ]
})


print("=" * 80)
print("GARCH(1,1) PARAMETER TABLE")
print("=" * 80)


print(
    garch11_summary_table
    .round(8)
    .to_string(index=False)
)


# Notebook cell 300
# ============================================================
# 03.3.17 -- INFORMATION CRITERIA
# ============================================================

garch11_information_criteria = pd.DataFrame({

    "Model": [
        "GARCH(1,1)"
    ],

    "Log_Likelihood": [
        garch11_result.loglikelihood
    ],

    "AIC": [
        garch11_result.aic
    ],

    "BIC": [
        garch11_result.bic
    ],

    "Num_Parameters": [
        len(
            garch11_result.params
        )
    ]
})


print("=" * 80)
print("GARCH(1,1) INFORMATION CRITERIA")
print("=" * 80)


print(
    garch11_information_criteria
    .round(6)
    .to_string(index=False)
)


# Notebook cell 301
# ============================================================
# 03.3.18 -- SAVE GARCH RESULTS
# ============================================================

garch11_summary_table.to_csv(
    RESULTS_03_DIR /
    "03_3_GARCH11_parameters.csv",
    index=False
)


garch11_information_criteria.to_csv(
    RESULTS_03_DIR /
    "03_3_GARCH11_information_criteria.csv",
    index=False
)


post_garch_arch_results.to_csv(
    RESULTS_03_DIR /
    "03_3_GARCH11_post_ARCH_test.csv",
    index=False
)


lb_standardized.to_csv(
    RESULTS_03_DIR /
    "03_3_GARCH11_LjungBox_standardized.csv"
)


lb_squared_standardized.to_csv(
    RESULTS_03_DIR /
    "03_3_GARCH11_LjungBox_squared_standardized.csv"
)


garch_df[
    [
        "SPY_Return_Pct",
        "GARCH11_Volatility"
    ]
].to_csv(
    RESULTS_03_DIR /
    "03_3_GARCH11_conditional_volatility.csv"
)


print(
    " GARCH(1,1) results saved."
)


# Notebook cell 302
# ============================================================
# 03.3.19 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 03.3 GARCH(1,1) COMPLETE")
print("=" * 80)


print("\nPARAMETERS")


print(
    "Omega:",
    f"{omega:.8f}"
)


print(
    "Alpha:",
    f"{alpha:.8f}"
)


print(
    "Beta:",
    f"{beta:.8f}"
)


print(
    "Alpha + Beta:",
    f"{volatility_persistence:.8f}"
)


print(
    "Volatility half-life:",
    f"{volatility_half_life:.4f} trading days"
)


print("\nMODEL FIT")


print(
    "Log-likelihood:",
    f"{garch11_result.loglikelihood:.6f}"
)


print(
    "AIC:",
    f"{garch11_result.aic:.6f}"
)


print(
    "BIC:",
    f"{garch11_result.bic:.6f}"
)


print("\nSTANDARDIZED RESIDUALS")


print(
    "Skewness:",
    f"{standardized_skewness:.6f}"
)


print(
    "Excess kurtosis:",
    f"{standardized_kurtosis:.6f}"
)


print(
    "Jarque-Bera p-value:",
    f"{jb_result.pvalue:.10g}"
)


print("\n")


print("=" * 80)
print("03.3 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 03.4 -- GARCH MODEL DIAGNOSTICS & DISTRIBUTION CHECK"
)


# Notebook cell 303
# ============================================================
# FinSight -- 03.4
# GARCH DISTRIBUTION & RESIDUAL DIAGNOSTICS
# ============================================================

from arch import arch_model

from statsmodels.stats.diagnostic import (
    het_arch,
    acorr_ljungbox
)

print("=" * 80)
print("03.4 -- GARCH DISTRIBUTION & RESIDUAL DIAGNOSTICS")
print("=" * 80)


# Notebook cell 304
# ============================================================
# 03.4.1 -- STUDENT-t GARCH(1,1)
# ============================================================

garch11_t_model = arch_model(

    garch_returns,

    mean="Constant",

    vol="GARCH",

    p=1,

    q=1,

    dist="t",

    rescale=False
)


garch11_t_result = (
    garch11_t_model.fit(
        update_freq=0,
        disp="off"
    )
)


print("=" * 80)
print("STUDENT-t GARCH(1,1)")
print("=" * 80)


print(
    garch11_t_result.summary()
)


# Notebook cell 305
# ============================================================
# 03.4.2 -- MODEL COMPARISON
# ============================================================

garch_distribution_comparison = pd.DataFrame({

    "Model": [
        "Normal GARCH(1,1)",
        "Student-t GARCH(1,1)"
    ],

    "Log_Likelihood": [
        garch11_result.loglikelihood,
        garch11_t_result.loglikelihood
    ],

    "AIC": [
        garch11_result.aic,
        garch11_t_result.aic
    ],

    "BIC": [
        garch11_result.bic,
        garch11_t_result.bic
    ],

    "Num_Parameters": [
        len(garch11_result.params),
        len(garch11_t_result.params)
    ]
})


print("=" * 80)
print("NORMAL VS STUDENT-t GARCH(1,1)")
print("=" * 80)


print(
    garch_distribution_comparison
    .round(6)
    .to_string(index=False)
)


# Notebook cell 306
# ============================================================
# 03.4.3 -- STUDENT-t PARAMETERS
# ============================================================

t_params = (
    garch11_t_result.params
)


print("=" * 80)
print("STUDENT-t GARCH PARAMETERS")
print("=" * 80)


print(
    t_params
    .round(8)
    .to_string()
)


# Notebook cell 307
# ============================================================
# 03.4.4 -- STUDENT-t VOLATILITY PERSISTENCE
# ============================================================

t_omega = (
    garch11_t_result.params[
        "omega"
    ]
)


t_alpha = (
    garch11_t_result.params[
        "alpha[1]"
    ]
)


t_beta = (
    garch11_t_result.params[
        "beta[1]"
    ]
)


t_nu = (
    garch11_t_result.params[
        "nu"
    ]
)


t_persistence = (
    t_alpha + t_beta
)


if 0 < t_persistence < 1:

    t_half_life = (
        np.log(0.5)
        /
        np.log(t_persistence)
    )

else:

    t_half_life = np.nan


print("=" * 80)
print("STUDENT-t GARCH VOLATILITY PERSISTENCE")
print("=" * 80)


print(
    "Omega:",
    f"{t_omega:.8f}"
)


print(
    "Alpha:",
    f"{t_alpha:.8f}"
)


print(
    "Beta:",
    f"{t_beta:.8f}"
)


print(
    "Alpha + Beta:",
    f"{t_persistence:.8f}"
)


print(
    "Half-life:",
    f"{t_half_life:.4f} trading days"
)


print(
    "Degrees of freedom (nu):",
    f"{t_nu:.6f}"
)


# Notebook cell 308
# ============================================================
# 03.4.5 -- STUDENT-t STANDARDIZED RESIDUALS
# ============================================================

t_standardized_residuals = (
    garch11_t_result
    .std_resid
    .dropna()
)


print("=" * 80)
print("STUDENT-t STANDARDIZED RESIDUALS")
print("=" * 80)


print(
    t_standardized_residuals
    .describe()
    .round(6)
)


# Notebook cell 309
# ============================================================
# 03.4.6 -- STUDENT-t RESIDUAL STATISTICS
# ============================================================

t_residual_skewness = stats.skew(
    t_standardized_residuals,
    bias=False
)


t_residual_kurtosis = stats.kurtosis(
    t_standardized_residuals,
    fisher=True,
    bias=False
)


t_jb_result = stats.jarque_bera(
    t_standardized_residuals
)


print("=" * 80)
print("STUDENT-t GARCH RESIDUAL DIAGNOSTICS")
print("=" * 80)


print(
    "Skewness:",
    f"{t_residual_skewness:.6f}"
)


print(
    "Excess kurtosis:",
    f"{t_residual_kurtosis:.6f}"
)


print(
    "Jarque-Bera statistic:",
    f"{t_jb_result.statistic:.6f}"
)


print(
    "Jarque-Bera p-value:",
    f"{t_jb_result.pvalue:.10g}"
)


# Notebook cell 310
# ============================================================
# 03.4.7 -- STUDENT-t LJUNG-BOX TESTS
# ============================================================

t_lb_residuals = (
    acorr_ljungbox(

        t_standardized_residuals,

        lags=[
            5,
            10,
            20,
            30
        ],

        return_df=True
    )
)


t_squared_residuals = (
    t_standardized_residuals ** 2
)


t_lb_squared_residuals = (
    acorr_ljungbox(

        t_squared_residuals,

        lags=[
            5,
            10,
            20,
            30
        ],

        return_df=True
    )
)


print("=" * 80)
print("STUDENT-t GARCH -- LJUNG-BOX STANDARDIZED RESIDUALS")
print("=" * 80)


print(
    t_lb_residuals
    .round(8)
    .to_string()
)


print("\n")


print("=" * 80)
print("STUDENT-t GARCH -- LJUNG-BOX SQUARED RESIDUALS")
print("=" * 80)


print(
    t_lb_squared_residuals
    .round(8)
    .to_string()
)


# Notebook cell 311
# ============================================================
# 03.4.8 -- POST STUDENT-t ARCH LM TEST
# ============================================================

t_arch_results = []


for lag in [
    5,
    10,
    20,
    30
]:

    lm_stat, lm_pvalue, f_stat, f_pvalue = (
        het_arch(
            t_standardized_residuals,
            nlags=lag
        )
    )


    t_arch_results.append({

        "Lag":
            lag,

        "LM_Statistic":
            lm_stat,

        "LM_P_Value":
            lm_pvalue,

        "F_Statistic":
            f_stat,

        "F_P_Value":
            f_pvalue
    })


t_arch_results = pd.DataFrame(
    t_arch_results
)


print("=" * 80)
print("POST STUDENT-t GARCH -- ARCH LM TEST")
print("=" * 80)


print(
    t_arch_results
    .round(8)
    .to_string(index=False)
)


# Notebook cell 312
# ============================================================
# 03.4.9 -- RESIDUAL DIAGNOSTIC COMPARISON
# ============================================================

normal_lb_squared_pvalue = (
    lb_squared_standardized[
        "lb_pvalue"
    ].iloc[-1]
)


t_lb_squared_pvalue = (
    t_lb_squared_residuals[
        "lb_pvalue"
    ].iloc[-1]
)


normal_arch_pvalue = (
    post_garch_arch_results[
        "LM_P_Value"
    ].min()
)


t_arch_pvalue = (
    t_arch_results[
        "LM_P_Value"
    ].min()
)


garch_residual_comparison = pd.DataFrame({

    "Model": [
        "Normal GARCH(1,1)",
        "Student-t GARCH(1,1)"
    ],

    "AIC": [
        garch11_result.aic,
        garch11_t_result.aic
    ],

    "BIC": [
        garch11_result.bic,
        garch11_t_result.bic
    ],

    "Residual_Skewness": [
        standardized_skewness,
        t_residual_skewness
    ],

    "Residual_Excess_Kurtosis": [
        standardized_kurtosis,
        t_residual_kurtosis
    ],

    "Min_ARCH_LM_P_Value": [
        normal_arch_pvalue,
        t_arch_pvalue
    ],

    "LB_Squared_Residual_P_Value_Lag30": [
        normal_lb_squared_pvalue,
        t_lb_squared_pvalue
    ]
})


print("=" * 80)
print("GARCH RESIDUAL DIAGNOSTIC COMPARISON")
print("=" * 80)


print(
    garch_residual_comparison
    .round(8)
    .to_string(index=False)
)


# Notebook cell 313
# ============================================================
# 03.4.10 -- NORMAL GARCH Q-Q PLOT
# ============================================================

plt.figure(
    figsize=(8, 8)
)


stats.probplot(
    garch11_standardized_residuals,
    dist="norm",
    plot=plt
)


plt.title(
    "Normal GARCH(1,1) -- Standardized Residual Q-Q Plot"
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_4_normal_GARCH_QQ.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 314
# ============================================================
# 03.4.11 -- STUDENT-t GARCH Q-Q PLOT
# ============================================================

plt.figure(
    figsize=(8, 8)
)


stats.probplot(
    t_standardized_residuals,
    dist="norm",
    plot=plt
)


plt.title(
    "Student-t GARCH(1,1) -- Standardized Residual Q-Q Plot"
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_4_student_t_GARCH_QQ.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 315
# ============================================================
# 03.4.12 -- NORMAL VS STUDENT-t CONDITIONAL VOLATILITY
# ============================================================

garch_df[
    "GARCH11_t_Volatility"
] = (
    garch11_t_result
    .conditional_volatility
)


plt.figure(
    figsize=(14, 7)
)


plt.plot(
    garch_df.index,
    garch_df[
        "GARCH11_Volatility"
    ],
    linewidth=1,
    label="Normal GARCH(1,1)"
)


plt.plot(
    garch_df.index,
    garch_df[
        "GARCH11_t_Volatility"
    ],
    linewidth=1,
    label="Student-t GARCH(1,1)"
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "Conditional Volatility (%)"
)


plt.title(
    "Normal vs Student-t GARCH(1,1) Conditional Volatility"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_4_normal_vs_student_t_conditional_volatility.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 316
# ============================================================
# 03.4.13 -- PREFERRED GARCH DISTRIBUTION
# ============================================================

if (
    garch11_t_result.aic
    <
    garch11_result.aic
):

    preferred_garch_distribution = (
        "Student-t"
    )

    preferred_garch_result = (
        garch11_t_result
    )

else:

    preferred_garch_distribution = (
        "Normal"
    )

    preferred_garch_result = (
        garch11_result
    )


print("=" * 80)
print("PREFERRED GARCH INNOVATION DISTRIBUTION")
print("=" * 80)


print(
    "Selected distribution:",
    preferred_garch_distribution
)


print(
    "AIC:",
    round(
        preferred_garch_result.aic,
        6
    )
)


print(
    "BIC:",
    round(
        preferred_garch_result.bic,
        6
    )
)


# Notebook cell 317
# ============================================================
# 03.4.14 -- SAVE DISTRIBUTION RESULTS
# ============================================================

garch_distribution_comparison.to_csv(
    RESULTS_03_DIR /
    "03_4_GARCH_distribution_comparison.csv",
    index=False
)


garch_residual_comparison.to_csv(
    RESULTS_03_DIR /
    "03_4_GARCH_residual_diagnostic_comparison.csv",
    index=False
)


t_arch_results.to_csv(
    RESULTS_03_DIR /
    "03_4_student_t_GARCH_ARCH_test.csv",
    index=False
)


t_lb_residuals.to_csv(
    RESULTS_03_DIR /
    "03_4_student_t_GARCH_LjungBox_residuals.csv"
)


t_lb_squared_residuals.to_csv(
    RESULTS_03_DIR /
    "03_4_student_t_GARCH_LjungBox_squared_residuals.csv"
)


garch_df[
    [
        "SPY_Return_Pct",
        "GARCH11_Volatility",
        "GARCH11_t_Volatility"
    ]
].to_csv(
    RESULTS_03_DIR /
    "03_4_GARCH_conditional_volatility_comparison.csv"
)


print(
    " 03.4 results saved."
)


# Notebook cell 318
# ============================================================
# 03.4.15 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 03.4 GARCH DISTRIBUTION COMPARISON COMPLETE")
print("=" * 80)


print("\nMODEL COMPARISON")


print(
    garch_distribution_comparison
    .round(6)
    .to_string(index=False)
)


print("\n")


print(
    "Preferred distribution:",
    preferred_garch_distribution
)


print("\nSTUDENT-t PARAMETERS")


print(
    "Alpha:",
    f"{t_alpha:.8f}"
)


print(
    "Beta:",
    f"{t_beta:.8f}"
)


print(
    "Alpha + Beta:",
    f"{t_persistence:.8f}"
)


print(
    "Half-life:",
    f"{t_half_life:.4f} trading days"
)


print(
    "Degrees of freedom:",
    f"{t_nu:.6f}"
)


print("\nRESIDUAL DIAGNOSTICS")


print(
    "Student-t residual skewness:",
    f"{t_residual_skewness:.6f}"
)


print(
    "Student-t residual excess kurtosis:",
    f"{t_residual_kurtosis:.6f}"
)


print(
    "Student-t ARCH LM minimum p-value:",
    f"{t_arch_pvalue:.10g}"
)


print(
    "Student-t squared-residual "
    "Ljung-Box p-value at lag 30:",
    f"{t_lb_squared_pvalue:.10g}"
)


print("\n")


print("=" * 80)
print("03.4 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 03.5 -- EGARCH & GJR-GARCH"
)


# Notebook cell 319
# ============================================================
# FinSight -- 03.5
# EGARCH & GJR-GARCH
# ============================================================

from arch import arch_model

from statsmodels.stats.diagnostic import (
    het_arch,
    acorr_ljungbox
)

print("=" * 80)
print("03.5 -- EGARCH & GJR-GARCH")
print("=" * 80)


# Notebook cell 320
# ============================================================
# 03.5.1 -- STUDENT-t EGARCH(1,1)
# ============================================================

egarch_model = arch_model(

    garch_returns,

    mean="Constant",

    vol="EGARCH",

    p=1,

    o=1,

    q=1,

    dist="t",

    rescale=False
)


egarch_result = (
    egarch_model.fit(
        update_freq=0,
        disp="off"
    )
)


print("=" * 80)
print("STUDENT-t EGARCH(1,1)")
print("=" * 80)


print(
    egarch_result.summary()
)


# Notebook cell 321
# ============================================================
# 03.5.2 -- STUDENT-t GJR-GARCH(1,1)
# ============================================================

gjr_model = arch_model(

    garch_returns,

    mean="Constant",

    vol="GARCH",

    p=1,

    o=1,

    q=1,

    dist="t",

    rescale=False
)


gjr_result = (
    gjr_model.fit(
        update_freq=0,
        disp="off"
    )
)


print("=" * 80)
print("STUDENT-t GJR-GARCH(1,1)")
print("=" * 80)


print(
    gjr_result.summary()
)


# Notebook cell 322
# ============================================================
# 03.5.3 -- MODEL COMPARISON
# ============================================================

volatility_model_comparison = pd.DataFrame({

    "Model": [

        "Student-t GARCH(1,1)",

        "Student-t EGARCH(1,1)",

        "Student-t GJR-GARCH(1,1)"
    ],

    "Log_Likelihood": [

        garch11_t_result.loglikelihood,

        egarch_result.loglikelihood,

        gjr_result.loglikelihood
    ],

    "AIC": [

        garch11_t_result.aic,

        egarch_result.aic,

        gjr_result.aic
    ],

    "BIC": [

        garch11_t_result.bic,

        egarch_result.bic,

        gjr_result.bic
    ],

    "Num_Parameters": [

        len(garch11_t_result.params),

        len(egarch_result.params),

        len(gjr_result.params)
    ]
})


print("=" * 80)
print("VOLATILITY MODEL COMPARISON")
print("=" * 80)


print(
    volatility_model_comparison
    .round(6)
    .to_string(index=False)
)


# Notebook cell 323
# ============================================================
# 03.5.4 -- EGARCH PARAMETERS
# ============================================================

egarch_params = (
    egarch_result.params
)


print("=" * 80)
print("EGARCH PARAMETERS")
print("=" * 80)


print(
    egarch_params
    .round(8)
    .to_string()
)


print("\nP-VALUES")


print(
    egarch_result.pvalues
    .round(8)
    .to_string()
)


# Notebook cell 324
# ============================================================
# 03.5.5 -- EGARCH ASYMMETRY
# ============================================================

egarch_gamma = (
    egarch_result.params[
        "gamma[1]"
    ]
)


egarch_gamma_pvalue = (
    egarch_result.pvalues[
        "gamma[1]"
    ]
)


print("=" * 80)
print("EGARCH ASYMMETRY")
print("=" * 80)


print(
    "Gamma:",
    f"{egarch_gamma:.8f}"
)


print(
    "Gamma p-value:",
    f"{egarch_gamma_pvalue:.10g}"
)


if egarch_gamma_pvalue < 0.05:

    print(
        "\n EGARCH asymmetry parameter is "
        "statistically significant."
    )

    if egarch_gamma < 0:

        print(
            "Negative shocks have a stronger "
            "effect on volatility than positive shocks."
        )

    else:

        print(
            "The estimated asymmetry is significant, "
            "but the sign indicates a stronger response "
            "to positive shocks."
        )

else:

    print(
        "\nNo statistically significant "
        "EGARCH asymmetry detected."
    )


# Notebook cell 325
# ============================================================
# 03.5.6 -- GJR-GARCH PARAMETERS
# ============================================================

gjr_params = (
    gjr_result.params
)


print("=" * 80)
print("GJR-GARCH PARAMETERS")
print("=" * 80)


print(
    gjr_params
    .round(8)
    .to_string()
)


print("\nP-VALUES")


print(
    gjr_result.pvalues
    .round(8)
    .to_string()
)


# Notebook cell 326
# ============================================================
# 03.5.7 -- GJR-GARCH ASYMMETRY
# ============================================================

gjr_gamma = (
    gjr_result.params[
        "gamma[1]"
    ]
)


gjr_gamma_pvalue = (
    gjr_result.pvalues[
        "gamma[1]"
    ]
)


gjr_alpha = (
    gjr_result.params[
        "alpha[1]"
    ]
)


gjr_beta = (
    gjr_result.params[
        "beta[1]"
    ]
)


gjr_persistence = (
    gjr_alpha
    +
    0.5 * gjr_gamma
    +
    gjr_beta
)


print("=" * 80)
print("GJR-GARCH ASYMMETRY")
print("=" * 80)


print(
    "Alpha:",
    f"{gjr_alpha:.8f}"
)


print(
    "Gamma:",
    f"{gjr_gamma:.8f}"
)


print(
    "Beta:",
    f"{gjr_beta:.8f}"
)


print(
    "Gamma p-value:",
    f"{gjr_gamma_pvalue:.10g}"
)


print(
    "Approximate persistence:",
    f"{gjr_persistence:.8f}"
)


if gjr_gamma_pvalue < 0.05:

    print(
        "\n GJR-GARCH asymmetry is statistically significant."
    )

    if gjr_gamma > 0:

        print(
            "Negative shocks have an additional "
            "positive effect on conditional variance."
        )

else:

    print(
        "\nNo statistically significant GJR-GARCH "
        "asymmetry detected."
    )


# Notebook cell 327
# ============================================================
# 03.5.8 -- EGARCH CONDITIONAL VOLATILITY
# ============================================================

egarch_volatility = (
    egarch_result
    .conditional_volatility
)


garch_df[
    "EGARCH_Volatility"
] = egarch_volatility


print(
    garch_df[
        [
            "GARCH11_t_Volatility",
            "EGARCH_Volatility"
        ]
    ]
    .tail(10)
    .round(6)
)


# Notebook cell 328
# ============================================================
# 03.5.9 -- GJR CONDITIONAL VOLATILITY
# ============================================================

gjr_volatility = (
    gjr_result
    .conditional_volatility
)


garch_df[
    "GJR_GARCH_Volatility"
] = gjr_volatility


print(
    garch_df[
        [
            "GARCH11_t_Volatility",
            "EGARCH_Volatility",
            "GJR_GARCH_Volatility"
        ]
    ]
    .tail(10)
    .round(6)
)


# Notebook cell 329
# ============================================================
# 03.5.10 -- VOLATILITY MODEL COMPARISON PLOT
# ============================================================

plt.figure(
    figsize=(14, 7)
)


plt.plot(
    garch_df.index,
    garch_df[
        "GARCH11_t_Volatility"
    ],
    linewidth=1,
    label="Student-t GARCH"
)


plt.plot(
    garch_df.index,
    garch_df[
        "EGARCH_Volatility"
    ],
    linewidth=1,
    label="Student-t EGARCH"
)


plt.plot(
    garch_df.index,
    garch_df[
        "GJR_GARCH_Volatility"
    ],
    linewidth=1,
    label="Student-t GJR-GARCH"
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "Conditional Volatility (%)"
)


plt.title(
    "Comparison of Student-t Volatility Models"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_5_volatility_model_comparison.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 330
# ============================================================
# 03.5.11 -- EGARCH RESIDUAL DIAGNOSTICS
# ============================================================

egarch_resid = (
    egarch_result
    .std_resid
    .dropna()
)


egarch_squared_resid = (
    egarch_resid ** 2
)


egarch_arch_results = []


for lag in [
    5,
    10,
    20,
    30
]:

    lm_stat, lm_pvalue, f_stat, f_pvalue = (
        het_arch(
            egarch_resid,
            nlags=lag
        )
    )


    egarch_arch_results.append({

        "Lag":
            lag,

        "LM_Statistic":
            lm_stat,

        "LM_P_Value":
            lm_pvalue,

        "F_Statistic":
            f_stat,

        "F_P_Value":
            f_pvalue
    })


egarch_arch_results = pd.DataFrame(
    egarch_arch_results
)


print("=" * 80)
print("EGARCH -- POST-FIT ARCH TEST")
print("=" * 80)


print(
    egarch_arch_results
    .round(8)
    .to_string(index=False)
)


# Notebook cell 331
# ============================================================
# 03.5.12 -- GJR RESIDUAL DIAGNOSTICS
# ============================================================

gjr_resid = (
    gjr_result
    .std_resid
    .dropna()
)


gjr_squared_resid = (
    gjr_resid ** 2
)


gjr_arch_results = []


for lag in [
    5,
    10,
    20,
    30
]:

    lm_stat, lm_pvalue, f_stat, f_pvalue = (
        het_arch(
            gjr_resid,
            nlags=lag
        )
    )


    gjr_arch_results.append({

        "Lag":
            lag,

        "LM_Statistic":
            lm_stat,

        "LM_P_Value":
            lm_pvalue,

        "F_Statistic":
            f_stat,

        "F_P_Value":
            f_pvalue
    })


gjr_arch_results = pd.DataFrame(
    gjr_arch_results
)


print("=" * 80)
print("GJR-GARCH -- POST-FIT ARCH TEST")
print("=" * 80)


print(
    gjr_arch_results
    .round(8)
    .to_string(index=False)
)


# Notebook cell 332
# ============================================================
# 03.5.13 -- LJUNG-BOX DIAGNOSTICS
# ============================================================

volatility_residuals = {

    "Student-t GARCH":
        garch11_t_result.std_resid.dropna(),

    "Student-t EGARCH":
        egarch_resid,

    "Student-t GJR-GARCH":
        gjr_resid
}


ljung_box_volatility_results = []


for model_name, residuals in (
    volatility_residuals.items()
):

    squared_residuals = (
        residuals ** 2
    )


    lb_result = acorr_ljungbox(

        squared_residuals,

        lags=[30],

        return_df=True
    )


    ljung_box_volatility_results.append({

        "Model":
            model_name,

        "LjungBox_Squared_Residual_PValue_Lag30":
            lb_result[
                "lb_pvalue"
            ].iloc[0]
    })


ljung_box_volatility_results = pd.DataFrame(
    ljung_box_volatility_results
)


print("=" * 80)
print("LJUNG-BOX TEST -- SQUARED STANDARDIZED RESIDUALS")
print("=" * 80)


print(
    ljung_box_volatility_results
    .round(8)
    .to_string(index=False)
)


# Notebook cell 333
# ============================================================
# 03.5.14 -- FINAL VOLATILITY MODEL COMPARISON
# ============================================================

volatility_final_comparison = pd.DataFrame({

    "Model": [

        "Student-t GARCH(1,1)",

        "Student-t EGARCH(1,1)",

        "Student-t GJR-GARCH(1,1)"
    ],

    "Log_Likelihood": [

        garch11_t_result.loglikelihood,

        egarch_result.loglikelihood,

        gjr_result.loglikelihood
    ],

    "AIC": [

        garch11_t_result.aic,

        egarch_result.aic,

        gjr_result.aic
    ],

    "BIC": [

        garch11_t_result.bic,

        egarch_result.bic,

        gjr_result.bic
    ],

    "Min_ARCH_LM_P_Value": [

        t_arch_results[
            "LM_P_Value"
        ].min(),

        egarch_arch_results[
            "LM_P_Value"
        ].min(),

        gjr_arch_results[
            "LM_P_Value"
        ].min()
    ],

    "Squared_LB_PValue_Lag30": [

        t_lb_squared_residuals[
            "lb_pvalue"
        ].iloc[-1],

        acorr_ljungbox(
            egarch_squared_resid,
            lags=[30],
            return_df=True
        )[
            "lb_pvalue"
        ].iloc[0],

        acorr_ljungbox(
            gjr_squared_resid,
            lags=[30],
            return_df=True
        )[
            "lb_pvalue"
        ].iloc[0]
    ]
})


print("=" * 80)
print("FINSIGHT -- FINAL VOLATILITY MODEL COMPARISON")
print("=" * 80)


print(
    volatility_final_comparison
    .round(8)
    .to_string(index=False)
)


# Notebook cell 334
# ============================================================
# 03.5.15 -- SELECT BEST VOLATILITY MODEL
# ============================================================

best_volatility_row = (
    volatility_final_comparison
    .sort_values(
        "AIC",
        ascending=True
    )
    .iloc[0]
)


best_volatility_model = (
    best_volatility_row[
        "Model"
    ]
)


print("=" * 80)
print("BEST VOLATILITY MODEL")
print("=" * 80)


print(
    "Selected model:",
    best_volatility_model
)


print(
    "AIC:",
    f"{best_volatility_row['AIC']:.6f}"
)


print(
    "BIC:",
    f"{best_volatility_row['BIC']:.6f}"
)


# Notebook cell 335
# ============================================================
# 03.5.16 -- SAVE RESULTS
# ============================================================

volatility_model_comparison.to_csv(
    RESULTS_03_DIR /
    "03_5_initial_volatility_model_comparison.csv",
    index=False
)


volatility_final_comparison.to_csv(
    RESULTS_03_DIR /
    "03_5_final_volatility_model_comparison.csv",
    index=False
)


egarch_arch_results.to_csv(
    RESULTS_03_DIR /
    "03_5_EGARCH_ARCH_test.csv",
    index=False
)


gjr_arch_results.to_csv(
    RESULTS_03_DIR /
    "03_5_GJR_GARCH_ARCH_test.csv",
    index=False
)


ljung_box_volatility_results.to_csv(
    RESULTS_03_DIR /
    "03_5_volatility_LjungBox_comparison.csv",
    index=False
)


garch_df[
    [
        "SPY_Return_Pct",
        "GARCH11_t_Volatility",
        "EGARCH_Volatility",
        "GJR_GARCH_Volatility"
    ]
].to_csv(
    RESULTS_03_DIR /
    "03_5_all_volatility_series.csv"
)


print(
    " 03.5 result files saved."
)


# Notebook cell 336
# ============================================================
# 03.5.17 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 03.5 EGARCH & GJR-GARCH COMPLETE")
print("=" * 80)


print("\nFINAL MODEL COMPARISON")


print(
    volatility_final_comparison
    .round(8)
    .to_string(index=False)
)


print("\n")


print(
    "Best model by AIC:",
    best_volatility_model
)


print("\nASYMMETRY")


print(
    "EGARCH gamma:",
    f"{egarch_gamma:.8f}"
)


print(
    "EGARCH gamma p-value:",
    f"{egarch_gamma_pvalue:.10g}"
)


print(
    "GJR gamma:",
    f"{gjr_gamma:.8f}"
)


print(
    "GJR gamma p-value:",
    f"{gjr_gamma_pvalue:.10g}"
)


print("\n")


print("=" * 80)
print("03.5 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 03.6 -- VOLATILITY FORECASTING"
)


# Notebook cell 337
# ============================================================
# FinSight -- 03.6
# OUT-OF-SAMPLE VOLATILITY FORECASTING
# ============================================================

print("=" * 80)
print("03.6 -- OUT-OF-SAMPLE VOLATILITY FORECASTING")
print("=" * 80)




forecast_df = (
    garch_df[
        [
            "SPY_Return_Pct"
        ]
    ]
    .dropna()
    .copy()
)


# ------------------------------------------------------------
# Chronological 80/20 split
# ------------------------------------------------------------

split_position = int(
    len(forecast_df) * 0.80
)


train_df = (
    forecast_df
    .iloc[
        :split_position
    ]
    .copy()
)


test_df = (
    forecast_df
    .iloc[
        split_position:
    ]
    .copy()
)


print("\nTRAINING PERIOD")

print(
    "Start:",
    train_df.index.min()
)

print(
    "End:",
    train_df.index.max()
)

print(
    "Observations:",
    len(train_df)
)


print("\nTEST PERIOD")

print(
    "Start:",
    test_df.index.min()
)

print(
    "End:",
    test_df.index.max()
)

print(
    "Observations:",
    len(test_df)
)


# Notebook cell 338
# ============================================================
# 03.6.2 -- REALIZED VOLATILITY PROXY
# ============================================================

forecast_df[
    "Realized_Variance"
] = (
    forecast_df[
        "SPY_Return_Pct"
    ] ** 2
)


forecast_df[
    "Realized_Volatility"
] = np.sqrt(
    forecast_df[
        "Realized_Variance"
    ]
)


print("=" * 80)
print("REALIZED VOLATILITY PROXY")
print("=" * 80)


print(
    forecast_df[
        [
            "SPY_Return_Pct",
            "Realized_Variance",
            "Realized_Volatility"
        ]
    ]
    .head(10)
    .round(6)
)


# Notebook cell 339
# ============================================================
# 03.6.3 -- FIT TRAINING MODELS
# ============================================================

train_returns = (
    train_df[
        "SPY_Return_Pct"
    ]
)


# ------------------------------------------------------------
# Student-t GARCH
# ------------------------------------------------------------

forecast_garch_model = arch_model(

    train_returns,

    mean="Constant",

    vol="GARCH",

    p=1,

    q=1,

    dist="t",

    rescale=False
)


forecast_garch_result = (
    forecast_garch_model.fit(
        update_freq=0,
        disp="off"
    )
)


# ------------------------------------------------------------
# Student-t EGARCH
# ------------------------------------------------------------

forecast_egarch_model = arch_model(

    train_returns,

    mean="Constant",

    vol="EGARCH",

    p=1,

    o=1,

    q=1,

    dist="t",

    rescale=False
)


forecast_egarch_result = (
    forecast_egarch_model.fit(
        update_freq=0,
        disp="off"
    )
)


# ------------------------------------------------------------
# Student-t GJR-GARCH
# ------------------------------------------------------------

forecast_gjr_model = arch_model(

    train_returns,

    mean="Constant",

    vol="GARCH",

    p=1,

    o=1,

    q=1,

    dist="t",

    rescale=False
)


forecast_gjr_result = (
    forecast_gjr_model.fit(
        update_freq=0,
        disp="off"
    )
)


print("=" * 80)
print("TRAINING MODELS FITTED")
print("=" * 80)


print(
    " Student-t GARCH"
)


print(
    " Student-t EGARCH"
)


print(
    " Student-t GJR-GARCH"
)


# Notebook cell 340
# ============================================================
# 03.6.4 -- ROLLING OUT-OF-SAMPLE FORECAST
# ============================================================

REFIT_EVERY = 20


test_indices = test_df.index


forecast_records = []


# ------------------------------------------------------------
# Initial training data
# ------------------------------------------------------------

expanding_returns = train_returns.copy()


for i, current_date in enumerate(
    test_indices
):

    # --------------------------------------------------------
    # Refit every REFIT_EVERY observations
    # --------------------------------------------------------

    if (
        i % REFIT_EVERY == 0
    ):

        print(
            f"Refitting models at "
            f"{current_date.date()} "
            f"({i + 1}/{len(test_indices)})"
        )


        # ----------------------------------------------------
        # GARCH
        # ----------------------------------------------------

        rolling_garch_model = arch_model(

            expanding_returns,

            mean="Constant",

            vol="GARCH",

            p=1,

            q=1,

            dist="t",

            rescale=False
        )


        rolling_garch_result = (
            rolling_garch_model.fit(
                update_freq=0,
                disp="off"
            )
        )


        # ----------------------------------------------------
        # EGARCH
        # ----------------------------------------------------

        rolling_egarch_model = arch_model(

            expanding_returns,

            mean="Constant",

            vol="EGARCH",

            p=1,

            o=1,

            q=1,

            dist="t",

            rescale=False
        )


        rolling_egarch_result = (
            rolling_egarch_model.fit(
                update_freq=0,
                disp="off"
            )
        )


        # ----------------------------------------------------
        # GJR-GARCH
        # ----------------------------------------------------

        rolling_gjr_model = arch_model(

            expanding_returns,

            mean="Constant",

            vol="GARCH",

            p=1,

            o=1,

            q=1,

            dist="t",

            rescale=False
        )


        rolling_gjr_result = (
            rolling_gjr_model.fit(
                update_freq=0,
                disp="off"
            )
        )


    # --------------------------------------------------------
    # Forecast one step ahead
    # --------------------------------------------------------

    garch_forecast = (
        rolling_garch_result
        .forecast(
            horizon=1,
            reindex=False
        )
    )


    egarch_forecast = (
        rolling_egarch_result
        .forecast(
            horizon=1,
            reindex=False
        )
    )


    gjr_forecast = (
        rolling_gjr_result
        .forecast(
            horizon=1,
            reindex=False
        )
    )


    # --------------------------------------------------------
    # Extract forecast variances
    # --------------------------------------------------------

    garch_variance = (
        garch_forecast
        .variance
        .iloc[-1, 0]
    )


    egarch_variance = (
        egarch_forecast
        .variance
        .iloc[-1, 0]
    )


    gjr_variance = (
        gjr_forecast
        .variance
        .iloc[-1, 0]
    )


    # --------------------------------------------------------
    # Actual next-day squared return
    # --------------------------------------------------------

    actual_return = (
        test_df.loc[
            current_date,
            "SPY_Return_Pct"
        ]
    )


    actual_variance = (
        actual_return ** 2
    )


    forecast_records.append({

        "Date":
            current_date,

        "Actual_Return":
            actual_return,

        "Actual_Variance":
            actual_variance,

        "GARCH_Variance":
            garch_variance,

        "EGARCH_Variance":
            egarch_variance,

        "GJR_GARCH_Variance":
            gjr_variance
    })


    # --------------------------------------------------------
    # Add the newly observed return to expanding sample
    # --------------------------------------------------------

    expanding_returns = pd.concat(
        [
            expanding_returns,

            pd.Series(
                [actual_return],
                index=[current_date],
                name="SPY_Return_Pct"
            )
        ]
    )


volatility_forecasts = pd.DataFrame(
    forecast_records
)


volatility_forecasts = (
    volatility_forecasts
    .set_index("Date")
)


print("=" * 80)
print("ROLLING FORECAST COMPLETE")
print("=" * 80)


print(
    volatility_forecasts
    .head()
    .round(6)
)


# Notebook cell 341
# ============================================================
# 03.6.5 -- FORECASTED VOLATILITY
# ============================================================

volatility_forecasts[
    "GARCH_Volatility"
] = np.sqrt(
    np.maximum(
        volatility_forecasts[
            "GARCH_Variance"
        ],
        0
    )
)


volatility_forecasts[
    "EGARCH_Volatility"
] = np.sqrt(
    np.maximum(
        volatility_forecasts[
            "EGARCH_Variance"
        ],
        0
    )
)


volatility_forecasts[
    "GJR_GARCH_Volatility"
] = np.sqrt(
    np.maximum(
        volatility_forecasts[
            "GJR_GARCH_Variance"
        ],
        0
    )
)


print(
    volatility_forecasts
    .head(10)
    .round(6)
)


# Notebook cell 342
# ============================================================
# 03.6.6 -- VOLATILITY FORECAST EVALUATION
# ============================================================

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)


def calculate_qlike(
    actual_variance,
    forecast_variance
):

    actual_variance = np.asarray(
        actual_variance
    )

    forecast_variance = np.maximum(
        np.asarray(
            forecast_variance
        ),
        1e-12
    )

    return np.mean(

        (
            actual_variance
            /
            forecast_variance
        )
        +
        np.log(
            forecast_variance
        )
    )


forecast_model_columns = {

    "Student-t GARCH":
        "GARCH_Variance",

    "Student-t EGARCH":
        "EGARCH_Variance",

    "Student-t GJR-GARCH":
        "GJR_GARCH_Variance"
}


forecast_evaluation = []


actual_variance = (
    volatility_forecasts[
        "Actual_Variance"
    ]
)


for model_name, forecast_column in (
    forecast_model_columns.items()
):

    predicted_variance = (
        volatility_forecasts[
            forecast_column
        ]
    )


    mse = mean_squared_error(

        actual_variance,

        predicted_variance
    )


    mae = mean_absolute_error(

        actual_variance,

        predicted_variance
    )


    qlike = calculate_qlike(

        actual_variance,

        predicted_variance
    )


    forecast_evaluation.append({

        "Model":
            model_name,

        "MSE":
            mse,

        "MAE":
            mae,

        "QLIKE":
            qlike
    })


forecast_evaluation = pd.DataFrame(
    forecast_evaluation
)


print("=" * 80)
print("OUT-OF-SAMPLE VOLATILITY FORECAST EVALUATION")
print("=" * 80)


print(
    forecast_evaluation
    .sort_values(
        "QLIKE"
    )
    .round(8)
    .to_string(index=False)
)


# Notebook cell 343
# ============================================================
# 03.6.7 -- FORECASTING WINNER
# ============================================================

best_forecasting_model = (
    forecast_evaluation
    .sort_values(
        "QLIKE",
        ascending=True
    )
    .iloc[0]
)


print("=" * 80)
print("BEST OUT-OF-SAMPLE VOLATILITY FORECASTER")
print("=" * 80)


print(
    "Model:",
    best_forecasting_model[
        "Model"
    ]
)


print(
    "QLIKE:",
    f"{best_forecasting_model['QLIKE']:.8f}"
)


print(
    "MSE:",
    f"{best_forecasting_model['MSE']:.8f}"
)


print(
    "MAE:",
    f"{best_forecasting_model['MAE']:.8f}"
)


# Notebook cell 344
# ============================================================
# 03.6.8 -- FORECAST VS ACTUAL VARIANCE
# ============================================================

plt.figure(
    figsize=(14, 7)
)


plt.plot(
    volatility_forecasts.index,
    volatility_forecasts[
        "Actual_Variance"
    ],
    linewidth=0.7,
    alpha=0.5,
    label="Realized Variance"
)


plt.plot(
    volatility_forecasts.index,
    volatility_forecasts[
        "GARCH_Variance"
    ],
    linewidth=1,
    label="Student-t GARCH"
)


plt.plot(
    volatility_forecasts.index,
    volatility_forecasts[
        "EGARCH_Variance"
    ],
    linewidth=1,
    label="Student-t EGARCH"
)


plt.plot(
    volatility_forecasts.index,
    volatility_forecasts[
        "GJR_GARCH_Variance"
    ],
    linewidth=1,
    label="Student-t GJR-GARCH"
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "Variance"
)


plt.title(
    "Out-of-Sample Volatility Forecasts vs Realized Variance"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_6_out_of_sample_variance_forecasts.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 345
# ============================================================
# 03.6.9 -- FORECASTED VOLATILITY
# ============================================================

plt.figure(
    figsize=(14, 7)
)


plt.plot(
    volatility_forecasts.index,
    volatility_forecasts[
        "Realized_Volatility"
    ]
    if "Realized_Volatility"
    in volatility_forecasts.columns
    else np.sqrt(
        volatility_forecasts[
            "Actual_Variance"
        ]
    ),
    linewidth=0.7,
    alpha=0.5,
    label="Realized Volatility Proxy"
)


plt.plot(
    volatility_forecasts.index,
    volatility_forecasts[
        "GARCH_Volatility"
    ],
    linewidth=1,
    label="Student-t GARCH"
)


plt.plot(
    volatility_forecasts.index,
    volatility_forecasts[
        "EGARCH_Volatility"
    ],
    linewidth=1,
    label="Student-t EGARCH"
)


plt.plot(
    volatility_forecasts.index,
    volatility_forecasts[
        "GJR_GARCH_Volatility"
    ],
    linewidth=1,
    label="Student-t GJR-GARCH"
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "Volatility (%)"
)


plt.title(
    "Out-of-Sample Volatility Forecasts"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_6_out_of_sample_volatility_forecasts.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 346
# ============================================================
# 03.6.10 -- SAVE FORECASTING RESULTS
# ============================================================

volatility_forecasts.to_csv(
    RESULTS_03_DIR /
    "03_6_out_of_sample_volatility_forecasts.csv"
)


forecast_evaluation.to_csv(
    RESULTS_03_DIR /
    "03_6_volatility_forecast_evaluation.csv",
    index=False
)


print(
    " 03.6 forecasting results saved."
)


# Notebook cell 347
# ============================================================
# 03.6.11 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 03.6 VOLATILITY FORECASTING COMPLETE")
print("=" * 80)


print("\nOUT-OF-SAMPLE PERIOD")


print(
    "Start:",
    volatility_forecasts.index.min()
)


print(
    "End:",
    volatility_forecasts.index.max()
)


print(
    "Forecast observations:",
    len(volatility_forecasts)
)


print("\n")


print(
    forecast_evaluation
    .sort_values(
        "QLIKE"
    )
    .round(8)
    .to_string(index=False)
)


print("\n")


print(
    "Best forecasting model by QLIKE:",
    best_forecasting_model[
        "Model"
    ]
)


print("=" * 80)
print("03.6 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 03.7 -- VOLATILITY FORECAST EVALUATION & REGIME ANALYSIS"
)


# Notebook cell 348
# ============================================================
# FinSight -- 03.7
# VOLATILITY FORECAST EVALUATION & VIX REGIMES
# ============================================================

print("=" * 80)
print("03.7 -- VOLATILITY FORECAST EVALUATION & VIX REGIMES")
print("=" * 80)


# ------------------------------------------------------------
# Start from the existing out-of-sample forecasts
# ------------------------------------------------------------

regime_forecast_df = (
    volatility_forecasts
    .copy()
)


print(
    "Forecast observations:",
    len(regime_forecast_df)
)


print(
    "Start:",
    regime_forecast_df.index.min()
)


print(
    "End:",
    regime_forecast_df.index.max()
)


# Notebook cell 349
# ============================================================
# 03.7.2 -- ADD VIX INFORMATION
# ============================================================

vix_candidates = [

    col
    for col in master_df.columns
    if (
        "VIX" in str(col).upper()
        and
        "RETURN" not in str(col).upper()
        and
        "LAG" not in str(col).upper()
        and
        "CHANGE" not in str(col).upper()
        and
        "RATIO" not in str(col).upper()
    )
]


print("=" * 80)
print("VIX CANDIDATES")
print("=" * 80)


for col in vix_candidates:
    print(col)


# Notebook cell 350
# ============================================================
# 03.7.3 -- SELECT VIX LEVEL
# ============================================================

preferred_vix_names = [
    "VIX_Close",
    "VIX",
    "VIX_Level",
    "VIX_Close_Price"
]


vix_column = None


for name in preferred_vix_names:

    if name in master_df.columns:

        vix_column = name
        break


if vix_column is None:

    # Search for a likely VIX level column
    possible_vix_levels = [

        col
        for col in master_df.columns

        if (
            "VIX" in str(col).upper()
            and
            "CHANGE" not in str(col).upper()
            and
            "RETURN" not in str(col).upper()
            and
            "LAG" not in str(col).upper()
            and
            "RATIO" not in str(col).upper()
        )
    ]

    if len(possible_vix_levels) > 0:

        vix_column = possible_vix_levels[0]

    else:

        raise ValueError(
            "Could not identify a VIX level column."
        )


print(
    "Selected VIX column:",
    vix_column
)


# Notebook cell 351
# ============================================================
# 03.7.4 -- ALIGN VIX WITH FORECAST DATES
# ============================================================

vix_data = (
    master_df[
        [vix_column]
    ]
    .copy()
)


vix_data.index = pd.to_datetime(
    vix_data.index
)


vix_data = (
    vix_data
    .sort_index()
)


vix_data = vix_data.rename(
    columns={
        vix_column:
            "VIX_Level"
    }
)


regime_forecast_df = (
    regime_forecast_df
    .join(
        vix_data[
            "VIX_Level"
        ],
        how="left"
    )
)


print(
    regime_forecast_df[
        [
            "VIX_Level"
        ]
    ]
    .describe()
    .round(4)
)


# Notebook cell 352
# ============================================================
# 03.7.5 -- VIX DATA QUALITY
# ============================================================

print("=" * 80)
print("VIX ALIGNMENT CHECK")
print("=" * 80)


print(
    "Missing VIX observations:",
    regime_forecast_df[
        "VIX_Level"
    ].isna().sum()
)


print(
    "Total observations:",
    len(regime_forecast_df)
)


if (
    regime_forecast_df[
        "VIX_Level"
    ].isna().sum()
    >
    0
):

    regime_forecast_df = (
        regime_forecast_df
        .dropna(
            subset=[
                "VIX_Level"
            ]
        )
    )


print(
    "Observations after VIX alignment:",
    len(regime_forecast_df)
)


# Notebook cell 353
# ============================================================
# 03.7.6 -- VIX REGIME DEFINITION
# ============================================================

vix_low_threshold = (
    regime_forecast_df[
        "VIX_Level"
    ]
    .quantile(
        1 / 3
    )
)


vix_high_threshold = (
    regime_forecast_df[
        "VIX_Level"
    ]
    .quantile(
        2 / 3
    )
)


def classify_vix_regime(vix):

    if vix <= vix_low_threshold:

        return "Low VIX"

    elif vix <= vix_high_threshold:

        return "Medium VIX"

    else:

        return "High VIX"


regime_forecast_df[
    "VIX_Regime"
] = (
    regime_forecast_df[
        "VIX_Level"
    ]
    .apply(
        classify_vix_regime
    )
)


print("=" * 80)
print("VIX REGIME THRESHOLDS")
print("=" * 80)


print(
    "Low/Medium threshold:",
    round(
        vix_low_threshold,
        4
    )
)


print(
    "Medium/High threshold:",
    round(
        vix_high_threshold,
        4
    )
)


print("\nRegime counts:")


print(
    regime_forecast_df[
        "VIX_Regime"
    ]
    .value_counts()
)


# Notebook cell 354
# ============================================================
# 03.7.7 -- FORECAST ERRORS
# ============================================================

model_variance_columns = {

    "Student-t GARCH":
        "GARCH_Variance",

    "Student-t EGARCH":
        "EGARCH_Variance",

    "Student-t GJR-GARCH":
        "GJR_GARCH_Variance"
}


for model_name, column in (
    model_variance_columns.items()
):

    error_column = (
        model_name
        .replace(
            "Student-t ",
            ""
        )
        .replace(
            "-",
            "_"
        )
        .replace(
            " ",
            "_"
        )
    )


    regime_forecast_df[
        f"{error_column}_Variance_Error"
    ] = (

        regime_forecast_df[
            "Actual_Variance"
        ]
        -
        regime_forecast_df[
            column
        ]
    )


    regime_forecast_df[
        f"{error_column}_Absolute_Error"
    ] = (

        regime_forecast_df[
            f"{error_column}_Variance_Error"
        ]
        .abs()
    )


print(
    " Forecast error columns created."
)


# Notebook cell 355
# ============================================================
# 03.7.8 -- FORECAST CORRELATIONS
# ============================================================

forecast_correlation_results = []


for model_name, column in (
    model_variance_columns.items()
):

    correlation = (
        regime_forecast_df[
            [
                "Actual_Variance",
                column
            ]
        ]
        .corr()
        .iloc[0, 1]
    )


    forecast_correlation_results.append({

        "Model":
            model_name,

        "Actual_Forecast_Correlation":
            correlation
    })


forecast_correlation_results = pd.DataFrame(
    forecast_correlation_results
)


print("=" * 80)
print("ACTUAL VS FORECAST VARIANCE CORRELATION")
print("=" * 80)


print(
    forecast_correlation_results
    .round(6)
    .to_string(index=False)
)


# Notebook cell 356
# ============================================================
# 03.7.9 -- FORECAST PERFORMANCE BY VIX REGIME
# ============================================================

regime_results = []


for regime_name, regime_data in (
    regime_forecast_df
    .groupby(
        "VIX_Regime"
    )
):

    actual = (
        regime_data[
            "Actual_Variance"
        ]
    )


    for model_name, forecast_column in (
        model_variance_columns.items()
    ):

        predicted = (
            regime_data[
                forecast_column
            ]
        )


        mse = mean_squared_error(
            actual,
            predicted
        )


        mae = mean_absolute_error(
            actual,
            predicted
        )


        qlike = calculate_qlike(
            actual,
            predicted
        )


        correlation = (
            pd.DataFrame({
                "Actual": actual,
                "Forecast": predicted
            })
            .corr()
            .iloc[0, 1]
        )


        regime_results.append({

            "VIX_Regime":
                regime_name,

            "Model":
                model_name,

            "Observations":
                len(regime_data),

            "MSE":
                mse,

            "MAE":
                mae,

            "QLIKE":
                qlike,

            "Correlation":
                correlation,

            "Average_VIX":
                regime_data[
                    "VIX_Level"
                ].mean()
        })


vix_regime_forecast_results = pd.DataFrame(
    regime_results
)


print("=" * 80)
print("VOLATILITY FORECAST PERFORMANCE BY VIX REGIME")
print("=" * 80)


print(
    vix_regime_forecast_results
    .sort_values(
        [
            "VIX_Regime",
            "QLIKE"
        ]
    )
    .round(8)
    .to_string(index=False)
)


# Notebook cell 357
# ============================================================
# 03.7.10 -- BEST MODEL BY VIX REGIME
# ============================================================

best_model_by_regime = (
    vix_regime_forecast_results
    .sort_values(
        "QLIKE"
    )
    .groupby(
        "VIX_Regime",
        as_index=False
    )
    .first()
)


print("=" * 80)
print("BEST VOLATILITY FORECASTER BY VIX REGIME")
print("=" * 80)


print(
    best_model_by_regime[
        [
            "VIX_Regime",
            "Model",
            "QLIKE",
            "MSE",
            "MAE",
            "Correlation",
            "Average_VIX"
        ]
    ]
    .round(8)
    .to_string(index=False)
)


# Notebook cell 358
# ============================================================
# 03.7.11 -- ERROR BY REGIME
# ============================================================

regime_error_summary = (
    vix_regime_forecast_results[
        [
            "VIX_Regime",
            "Model",
            "MAE",
            "QLIKE"
        ]
    ]
    .sort_values(
        [
            "VIX_Regime",
            "MAE"
        ]
    )
)


print("=" * 80)
print("FORECAST ERROR BY VIX REGIME")
print("=" * 80)


print(
    regime_error_summary
    .round(8)
    .to_string(index=False)
)


# Notebook cell 359
# ============================================================
# 03.7.12 -- QLIKE BY VIX REGIME
# ============================================================

regime_order = [
    "Low VIX",
    "Medium VIX",
    "High VIX"
]


plot_data = (
    vix_regime_forecast_results
    .pivot(
        index="VIX_Regime",
        columns="Model",
        values="QLIKE"
    )
    .reindex(
        regime_order
    )
)


ax = plot_data.plot(
    kind="bar",
    figsize=(12, 6)
)


ax.set_xlabel(
    "VIX Regime"
)


ax.set_ylabel(
    "QLIKE -- Lower is Better"
)


ax.set_title(
    "Volatility Forecast Performance Across VIX Regimes"
)


ax.grid(
    axis="y",
    alpha=0.20
)


plt.xticks(
    rotation=0
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_7_Qlike_by_VIX_regime.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 360
# ============================================================
# 03.7.13 -- FORECASTED VOLATILITY VS VIX
# ============================================================

fig, ax1 = plt.subplots(
    figsize=(14, 7)
)


ax1.plot(
    regime_forecast_df.index,
    np.sqrt(
        regime_forecast_df[
            "Actual_Variance"
        ]
    ),
    linewidth=0.6,
    alpha=0.4,
    label="Realized Volatility"
)


ax1.plot(
    regime_forecast_df.index,
    regime_forecast_df[
        "GJR_GARCH_Volatility"
    ],
    linewidth=1,
    label="Student-t GJR-GARCH"
)


ax1.set_xlabel(
    "Date"
)


ax1.set_ylabel(
    "Volatility (%)"
)


ax2 = ax1.twinx()


ax2.plot(
    regime_forecast_df.index,
    regime_forecast_df[
        "VIX_Level"
    ],
    linewidth=1,
    alpha=0.7,
    label="VIX"
)


ax2.set_ylabel(
    "VIX"
)


ax1.set_title(
    "Out-of-Sample Volatility Forecast and VIX"
)


ax1.grid(
    alpha=0.20
)


fig.tight_layout()


fig.savefig(
    FIGURE_03_DIR /
    "03_7_volatility_forecast_vs_VIX.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 361
# ============================================================
# 03.7.14 -- HIGH-VIX ERROR DETERIORATION
# ============================================================

high_vix_deterioration = []


for model_name in (
    model_variance_columns.keys()
):

    model_data = (
        vix_regime_forecast_results[
            vix_regime_forecast_results[
                "Model"
            ]
            ==
            model_name
        ]
    )


    low_mae = (
        model_data[
            model_data[
                "VIX_Regime"
            ]
            ==
            "Low VIX"
        ][
            "MAE"
        ]
        .iloc[0]
    )


    high_mae = (
        model_data[
            model_data[
                "VIX_Regime"
            ]
            ==
            "High VIX"
        ][
            "MAE"
        ]
        .iloc[0]
    )


    high_vix_deterioration.append({

        "Model":
            model_name,

        "Low_VIX_MAE":
            low_mae,

        "High_VIX_MAE":
            high_mae,

        "High_to_Low_MAE_Ratio":
            high_mae / low_mae
    })


high_vix_deterioration = pd.DataFrame(
    high_vix_deterioration
)


print("=" * 80)
print("HIGH-VIX FORECAST ERROR DETERIORATION")
print("=" * 80)


print(
    high_vix_deterioration
    .round(8)
    .to_string(index=False)
)


# Notebook cell 362
# ============================================================
# 03.7.15 -- SAVE RESULTS
# ============================================================

regime_forecast_df.to_csv(
    RESULTS_03_DIR /
    "03_7_forecasts_with_VIX_regimes.csv"
)


forecast_correlation_results.to_csv(
    RESULTS_03_DIR /
    "03_7_forecast_correlations.csv",
    index=False
)


vix_regime_forecast_results.to_csv(
    RESULTS_03_DIR /
    "03_7_vix_regime_forecast_performance.csv",
    index=False
)


best_model_by_regime.to_csv(
    RESULTS_03_DIR /
    "03_7_best_model_by_vix_regime.csv",
    index=False
)


high_vix_deterioration.to_csv(
    RESULTS_03_DIR /
    "03_7_high_vix_error_deterioration.csv",
    index=False
)


print(
    " 03.7 results saved."
)


# Notebook cell 363
# ============================================================
# 03.7.16 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 03.7 VOLATILITY REGIME ANALYSIS COMPLETE")
print("=" * 80)


print("\nVIX THRESHOLDS")


print(
    "Low VIX threshold:",
    f"{vix_low_threshold:.4f}"
)


print(
    "High VIX threshold:",
    f"{vix_high_threshold:.4f}"
)


print("\n")


print(
    "BEST MODEL BY VIX REGIME"
)


print(
    best_model_by_regime[
        [
            "VIX_Regime",
            "Model",
            "QLIKE",
            "MSE",
            "MAE"
        ]
    ]
    .round(8)
    .to_string(index=False)
)


print("\n")


print(
    "HIGH-VIX ERROR DETERIORATION"
)


print(
    high_vix_deterioration
    .round(4)
    .to_string(index=False)
)


print("\n")


print("=" * 80)
print("03.7 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 03.8 -- VaR & EXPECTED SHORTFALL"
)


# Notebook cell 364
# ============================================================
# FinSight -- 03.8
# VALUE-AT-RISK & EXPECTED SHORTFALL
# ============================================================

print("=" * 80)
print("03.8 -- VaR & EXPECTED SHORTFALL")
print("=" * 80)


# ------------------------------------------------------------
# Use the out-of-sample forecast data
# ------------------------------------------------------------

risk_df = (
    volatility_forecasts
    .copy()
)


print(
    "Observations:",
    len(risk_df)
)


print(
    "Start:",
    risk_df.index.min()
)


print(
    "End:",
    risk_df.index.max()
)


# Notebook cell 365
# ============================================================
# 03.8.2 -- SELECT RISK MODEL
# ============================================================

risk_variance_column = (
    "GJR_GARCH_Variance"
)


risk_volatility_column = (
    "GJR_GARCH_Volatility"
)


risk_df[
    "Forecast_Variance"
] = (
    risk_df[
        risk_variance_column
    ]
)


risk_df[
    "Forecast_Volatility"
] = (
    risk_df[
        risk_volatility_column
    ]
)


print(
    "Risk model:",
    "Student-t GJR-GARCH(1,1)"
)


print(
    " Forecast variance selected."
)


# Notebook cell 366
# ============================================================
# 03.8.3 -- STUDENT-t PARAMETERS
# ============================================================

risk_nu = (
    gjr_result.params[
        "nu"
    ]
)


risk_mu = (
    gjr_result.params[
        "mu"
    ]
)


print("=" * 80)
print("RISK MODEL PARAMETERS")
print("=" * 80)


print(
    "Mean:",
    f"{risk_mu:.8f}"
)


print(
    "Student-t degrees of freedom:",
    f"{risk_nu:.8f}"
)


# Notebook cell 367
# ============================================================
# 03.8.4 -- STUDENT-t VAR
# ============================================================

from scipy.stats import t


def student_t_quantile(
    probability,
    degrees_of_freedom
):

    # --------------------------------------------------------
    # arch uses a standardized Student-t distribution
    # with unit variance.
    # --------------------------------------------------------

    raw_quantile = t.ppf(
        probability,
        degrees_of_freedom
    )


    scale_factor = np.sqrt(
        (
            degrees_of_freedom - 2
        )
        /
        degrees_of_freedom
    )


    return (
        raw_quantile
        *
        scale_factor
    )


q_95 = student_t_quantile(
    0.05,
    risk_nu
)


q_99 = student_t_quantile(
    0.01,
    risk_nu
)


print("=" * 80)
print("STUDENT-t QUANTILES")
print("=" * 80)


print(
    "5% standardized quantile:",
    f"{q_95:.8f}"
)


print(
    "1% standardized quantile:",
    f"{q_99:.8f}"
)


# Notebook cell 368
# ============================================================
# 03.8.5 -- CALCULATE VaR
# ============================================================

risk_df[
    "VaR_95_Return"
] = (

    risk_mu
    +
    risk_df[
        "Forecast_Volatility"
    ]
    *
    q_95
)


risk_df[
    "VaR_99_Return"
] = (

    risk_mu
    +
    risk_df[
        "Forecast_Volatility"
    ]
    *
    q_99
)


# ------------------------------------------------------------
# Convert to positive loss thresholds
# ------------------------------------------------------------

risk_df[
    "VaR_95_Loss"
] = (
    -risk_df[
        "VaR_95_Return"
    ]
)


risk_df[
    "VaR_99_Loss"
] = (
    -risk_df[
        "VaR_99_Return"
    ]
)


print("=" * 80)
print("VaR SUMMARY")
print("=" * 80)


print(
    risk_df[
        [
            "VaR_95_Return",
            "VaR_99_Return",
            "VaR_95_Loss",
            "VaR_99_Loss"
        ]
    ]
    .describe()
    .round(6)
)


# Notebook cell 369
# ============================================================
# 03.8.6 -- STUDENT-t EXPECTED SHORTFALL
# ============================================================

def student_t_expected_shortfall_quantile(
    probability,
    degrees_of_freedom
):

    nu = degrees_of_freedom


    # Raw Student-t quantile
    q_raw = t.ppf(
        probability,
        nu
    )


    # Standardization used by arch
    scale_factor = np.sqrt(
        (nu - 2) / nu
    )


    # Density at raw quantile
    pdf_value = t.pdf(
        q_raw,
        nu
    )


    # Expected value below q_raw
    raw_es = -(
        (
            nu
            +
            q_raw ** 2
        )
        /
        (
            (nu - 1)
            *
            probability
        )
    ) * pdf_value


    # Standardized ES
    standardized_es = (
        raw_es
        *
        scale_factor
    )


    return standardized_es


es_95_quantile = (
    student_t_expected_shortfall_quantile(
        0.05,
        risk_nu
    )
)


es_99_quantile = (
    student_t_expected_shortfall_quantile(
        0.01,
        risk_nu
    )
)


print("=" * 80)
print("STUDENT-t EXPECTED SHORTFALL QUANTILES")
print("=" * 80)


print(
    "ES 95% standardized quantile:",
    f"{es_95_quantile:.8f}"
)


print(
    "ES 99% standardized quantile:",
    f"{es_99_quantile:.8f}"
)


# Notebook cell 370
# ============================================================
# 03.8.7 -- CALCULATE EXPECTED SHORTFALL
# ============================================================

risk_df[
    "ES_95_Return"
] = (

    risk_mu
    +
    risk_df[
        "Forecast_Volatility"
    ]
    *
    es_95_quantile
)


risk_df[
    "ES_99_Return"
] = (

    risk_mu
    +
    risk_df[
        "Forecast_Volatility"
    ]
    *
    es_99_quantile
)


risk_df[
    "ES_95_Loss"
] = (
    -risk_df[
        "ES_95_Return"
    ]
)


risk_df[
    "ES_99_Loss"
] = (
    -risk_df[
        "ES_99_Return"
    ]
)


print("=" * 80)
print("EXPECTED SHORTFALL SUMMARY")
print("=" * 80)


print(
    risk_df[
        [
            "ES_95_Return",
            "ES_99_Return",
            "ES_95_Loss",
            "ES_99_Loss"
        ]
    ]
    .describe()
    .round(6)
)


# Notebook cell 371
# ============================================================
# 03.8.8 -- VaR VIOLATIONS
# ============================================================

risk_df[
    "VaR_95_Violation"
] = (

    risk_df[
        "Actual_Return"
    ]
    <
    risk_df[
        "VaR_95_Return"
    ]
)


risk_df[
    "VaR_99_Violation"
] = (

    risk_df[
        "Actual_Return"
    ]
    <
    risk_df[
        "VaR_99_Return"
    ]
)


n_observations = len(
    risk_df
)


n_95_violations = int(
    risk_df[
        "VaR_95_Violation"
    ].sum()
)


n_99_violations = int(
    risk_df[
        "VaR_99_Violation"
    ].sum()
)


violation_rate_95 = (
    n_95_violations
    /
    n_observations
)


violation_rate_99 = (
    n_99_violations
    /
    n_observations
)


print("=" * 80)
print("VaR VIOLATIONS")
print("=" * 80)


print(
    "95% VaR violations:",
    n_95_violations
)


print(
    "95% violation rate:",
    f"{violation_rate_95:.6f}"
)


print(
    "Expected 95% violation rate:",
    "0.050000"
)


print()


print(
    "99% VaR violations:",
    n_99_violations
)


print(
    "99% violation rate:",
    f"{violation_rate_99:.6f}"
)


print(
    "Expected 99% violation rate:",
    "0.010000"
)


# Notebook cell 372
# ============================================================
# 03.8.9 -- EXPECTED SHORTFALL EXCEEDANCES
# ============================================================

es_95_exceedances = (
    risk_df[
        "Actual_Return"
    ]
    <
    risk_df[
        "VaR_95_Return"
    ]
)


es_99_exceedances = (
    risk_df[
        "Actual_Return"
    ]
    <
    risk_df[
        "VaR_99_Return"
    ]
)


actual_losses_95 = (
    -risk_df.loc[
        es_95_exceedances,
        "Actual_Return"
    ]
)


actual_losses_99 = (
    -risk_df.loc[
        es_99_exceedances,
        "Actual_Return"
    ]
)


print("=" * 80)
print("EXPECTED SHORTFALL EXCEEDANCES")
print("=" * 80)


print(
    "Observed mean loss beyond 95% VaR:",
    f"{actual_losses_95.mean():.6f}"
)


print(
    "Model ES 95% mean:",
    f"{risk_df.loc[es_95_exceedances, 'ES_95_Loss'].mean():.6f}"
)


print()


print(
    "Observed mean loss beyond 99% VaR:",
    f"{actual_losses_99.mean():.6f}"
)


print(
    "Model ES 99% mean:",
    f"{risk_df.loc[es_99_exceedances, 'ES_99_Loss'].mean():.6f}"
)


# Notebook cell 373
# ============================================================
# 03.8.10 -- VAR COVERAGE SUMMARY
# ============================================================

var_coverage = pd.DataFrame({

    "Confidence_Level": [
        "95%",
        "99%"
    ],

    "Expected_Violation_Rate": [
        0.05,
        0.01
    ],

    "Observed_Violation_Rate": [
        violation_rate_95,
        violation_rate_99
    ],

    "Number_of_Violations": [
        n_95_violations,
        n_99_violations
    ],

    "Observations": [
        n_observations,
        n_observations
    ]
})


var_coverage[
    "Violation_Rate_Error"
] = (
    var_coverage[
        "Observed_Violation_Rate"
    ]
    -
    var_coverage[
        "Expected_Violation_Rate"
    ]
)


print("=" * 80)
print("VaR COVERAGE SUMMARY")
print("=" * 80)


print(
    var_coverage
    .round(6)
    .to_string(index=False)
)


# Notebook cell 374
# ============================================================
# 03.8.11 -- VaR BACKTEST VISUALIZATION
# ============================================================

plt.figure(
    figsize=(15, 7)
)


plt.plot(
    risk_df.index,
    risk_df[
        "Actual_Return"
    ],
    linewidth=0.7,
    alpha=0.6,
    label="Actual SPY Return"
)


plt.plot(
    risk_df.index,
    risk_df[
        "VaR_95_Return"
    ],
    linewidth=1,
    label="95% VaR"
)


plt.plot(
    risk_df.index,
    risk_df[
        "VaR_99_Return"
    ],
    linewidth=1,
    label="99% VaR"
)


# ------------------------------------------------------------
# Highlight 95% violations
# ------------------------------------------------------------

violations_95 = (
    risk_df[
        "VaR_95_Violation"
    ]
)


plt.scatter(
    risk_df.index[
        violations_95
    ],
    risk_df.loc[
        violations_95,
        "Actual_Return"
    ],
    s=18,
    label="95% VaR Violation"
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "Return (%)"
)


plt.title(
    "SPY Returns vs Student-t GJR-GARCH VaR"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_8_SPY_VaR_backtest.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 375
# ============================================================
# 03.8.12 -- EXPECTED SHORTFALL VISUALIZATION
# ============================================================

plt.figure(
    figsize=(15, 7)
)


plt.plot(
    risk_df.index,
    risk_df[
        "Actual_Return"
    ],
    linewidth=0.7,
    alpha=0.6,
    label="Actual SPY Return"
)


plt.plot(
    risk_df.index,
    risk_df[
        "VaR_95_Return"
    ],
    linewidth=1,
    label="95% VaR"
)


plt.plot(
    risk_df.index,
    risk_df[
        "ES_95_Return"
    ],
    linewidth=1,
    label="95% Expected Shortfall"
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "Return (%)"
)


plt.title(
    "SPY Returns -- VaR and Expected Shortfall"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_8_VaR_ES.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 376
# ============================================================
# 03.8.13 -- VAR VIOLATIONS BY VIX REGIME
# ============================================================

if "VIX_Regime" in regime_forecast_df.columns:

    risk_df = risk_df.join(
        regime_forecast_df[
            [
                "VIX_Level",
                "VIX_Regime"
            ]
        ],
        how="left"
    )


var_regime_results = []


for regime_name, regime_data in (
    risk_df
    .groupby(
        "VIX_Regime"
    )
):

    n = len(
        regime_data
    )


    violations_95 = int(
        regime_data[
            "VaR_95_Violation"
        ].sum()
    )


    violations_99 = int(
        regime_data[
            "VaR_99_Violation"
        ].sum()
    )


    var_regime_results.append({

        "VIX_Regime":
            regime_name,

        "Observations":
            n,

        "VaR_95_Violations":
            violations_95,

        "VaR_95_Violation_Rate":
            violations_95 / n,

        "VaR_99_Violations":
            violations_99,

        "VaR_99_Violation_Rate":
            violations_99 / n,

        "Average_VIX":
            regime_data[
                "VIX_Level"
            ].mean()
    })


var_regime_results = pd.DataFrame(
    var_regime_results
)


print("=" * 80)
print("VaR VIOLATIONS BY VIX REGIME")
print("=" * 80)


print(
    var_regime_results
    .round(6)
    .to_string(index=False)
)


# Notebook cell 377
# ============================================================
# 03.8.14 -- SAVE RESULTS
# ============================================================

risk_df.to_csv(
    RESULTS_03_DIR /
    "03_8_VaR_ES_results.csv"
)


var_coverage.to_csv(
    RESULTS_03_DIR /
    "03_8_VaR_coverage.csv",
    index=False
)


var_regime_results.to_csv(
    RESULTS_03_DIR /
    "03_8_VaR_by_VIX_regime.csv",
    index=False
)


print(
    " 03.8 risk results saved."
)


# Notebook cell 378
# ============================================================
# 03.8.15 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 03.8 VaR & EXPECTED SHORTFALL COMPLETE")
print("=" * 80)


print("\nRISK MODEL")


print(
    "Model:",
    "Student-t GJR-GARCH(1,1)"
)


print(
    "Degrees of freedom:",
    f"{risk_nu:.6f}"
)


print("\nVAR COVERAGE")


print(
    var_coverage
    .round(6)
    .to_string(index=False)
)


print("\nEXPECTED SHORTFALL")


print(
    "ES 95% standardized quantile:",
    f"{es_95_quantile:.6f}"
)


print(
    "ES 99% standardized quantile:",
    f"{es_99_quantile:.6f}"
)


print("\nVIX REGIME VAR RESULTS")


print(
    var_regime_results
    .round(6)
    .to_string(index=False)
)


print("\n")


print("=" * 80)
print("03.8 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 03.9 -- FINAL VOLATILITY MODEL SELECTION"
)


# Notebook cell 379
# ============================================================
# FinSight -- 03.9
# FINAL VOLATILITY MODEL SELECTION
# ============================================================

print("=" * 80)
print("03.9 -- FINAL VOLATILITY MODEL SELECTION")
print("=" * 80)


# Notebook cell 380
# ============================================================
# 03.9.1 -- COMBINE MODEL PERFORMANCE
# ============================================================

final_model_selection = pd.DataFrame({

    "Model": [
        "Student-t GARCH(1,1)",
        "Student-t EGARCH(1,1)",
        "Student-t GJR-GARCH(1,1)"
    ],

    # --------------------------------------------------------
    # In-sample
    # --------------------------------------------------------

    "Log_Likelihood": [
        garch11_t_result.loglikelihood,
        egarch_result.loglikelihood,
        gjr_result.loglikelihood
    ],

    "AIC": [
        garch11_t_result.aic,
        egarch_result.aic,
        gjr_result.aic
    ],

    "BIC": [
        garch11_t_result.bic,
        egarch_result.bic,
        gjr_result.bic
    ],

    # --------------------------------------------------------
    # Out-of-sample
    # --------------------------------------------------------

    "Forecast_MSE": [
        forecast_evaluation.loc[
            forecast_evaluation["Model"]
            == "Student-t GARCH",
            "MSE"
        ].iloc[0],

        forecast_evaluation.loc[
            forecast_evaluation["Model"]
            == "Student-t EGARCH",
            "MSE"
        ].iloc[0],

        forecast_evaluation.loc[
            forecast_evaluation["Model"]
            == "Student-t GJR-GARCH",
            "MSE"
        ].iloc[0]
    ],

    "Forecast_MAE": [
        forecast_evaluation.loc[
            forecast_evaluation["Model"]
            == "Student-t GARCH",
            "MAE"
        ].iloc[0],

        forecast_evaluation.loc[
            forecast_evaluation["Model"]
            == "Student-t EGARCH",
            "MAE"
        ].iloc[0],

        forecast_evaluation.loc[
            forecast_evaluation["Model"]
            == "Student-t GJR-GARCH",
            "MAE"
        ].iloc[0]
    ],

    "Forecast_QLIKE": [
        forecast_evaluation.loc[
            forecast_evaluation["Model"]
            == "Student-t GARCH",
            "QLIKE"
        ].iloc[0],

        forecast_evaluation.loc[
            forecast_evaluation["Model"]
            == "Student-t EGARCH",
            "QLIKE"
        ].iloc[0],

        forecast_evaluation.loc[
            forecast_evaluation["Model"]
            == "Student-t GJR-GARCH",
            "QLIKE"
        ].iloc[0]
    ]
})


print(
    final_model_selection
    .round(6)
    .to_string(index=False)
)


# Notebook cell 381
# ============================================================
# 03.9.2 -- MODEL RANKINGS
# ============================================================

final_model_selection[
    "AIC_Rank"
] = (
    final_model_selection[
        "AIC"
    ]
    .rank(
        method="min",
        ascending=True
    )
)


final_model_selection[
    "BIC_Rank"
] = (
    final_model_selection[
        "BIC"
    ]
    .rank(
        method="min",
        ascending=True
    )
)


final_model_selection[
    "MSE_Rank"
] = (
    final_model_selection[
        "Forecast_MSE"
    ]
    .rank(
        method="min",
        ascending=True
    )
)


final_model_selection[
    "MAE_Rank"
] = (
    final_model_selection[
        "Forecast_MAE"
    ]
    .rank(
        method="min",
        ascending=True
    )
)


final_model_selection[
    "QLIKE_Rank"
] = (
    final_model_selection[
        "Forecast_QLIKE"
    ]
    .rank(
        method="min",
        ascending=True
    )
)


# ------------------------------------------------------------
# Equal-weight overall score
# ------------------------------------------------------------

final_model_selection[
    "Overall_Rank_Score"
] = (
    final_model_selection[
        [
            "AIC_Rank",
            "BIC_Rank",
            "MSE_Rank",
            "MAE_Rank",
            "QLIKE_Rank"
        ]
    ]
    .mean(axis=1)
)


final_model_selection = (
    final_model_selection
    .sort_values(
        "Overall_Rank_Score"
    )
)


print("=" * 80)
print("FINAL MODEL RANKING")
print("=" * 80)


print(
    final_model_selection
    .round(4)
    .to_string(index=False)
)


# Notebook cell 382
# ============================================================
# 03.9.3 -- INDIVIDUAL WINNERS
# ============================================================

best_aic_model = (
    final_model_selection
    .sort_values("AIC")
    .iloc[0]["Model"]
)


best_bic_model = (
    final_model_selection
    .sort_values("BIC")
    .iloc[0]["Model"]
)


best_mse_model = (
    final_model_selection
    .sort_values("Forecast_MSE")
    .iloc[0]["Model"]
)


best_mae_model = (
    final_model_selection
    .sort_values("Forecast_MAE")
    .iloc[0]["Model"]
)


best_qlike_model = (
    final_model_selection
    .sort_values("Forecast_QLIKE")
    .iloc[0]["Model"]
)


print("=" * 80)
print("MODEL SELECTION CRITERIA")
print("=" * 80)


print(
    "Best AIC:",
    best_aic_model
)


print(
    "Best BIC:",
    best_bic_model
)


print(
    "Best out-of-sample MSE:",
    best_mse_model
)


print(
    "Best out-of-sample MAE:",
    best_mae_model
)


print(
    "Best out-of-sample QLIKE:",
    best_qlike_model
)


# Notebook cell 383
# ============================================================
# 03.9.4 -- ASYMMETRY SUMMARY
# ============================================================

asymmetry_summary = pd.DataFrame({

    "Model": [
        "Student-t EGARCH(1,1)",
        "Student-t GJR-GARCH(1,1)"
    ],

    "Gamma": [
        egarch_gamma,
        gjr_gamma
    ],

    "Gamma_P_Value": [
        egarch_gamma_pvalue,
        gjr_gamma_pvalue
    ],

    "Asymmetry_Significant": [
        egarch_gamma_pvalue < 0.05,
        gjr_gamma_pvalue < 0.05
    ]
})


print("=" * 80)
print("ASYMMETRIC VOLATILITY EVIDENCE")
print("=" * 80)


print(
    asymmetry_summary
    .round(8)
    .to_string(index=False)
)


# Notebook cell 384
# ============================================================
# 03.9.5 -- FINAL PROJECT MODEL DECISION
# ============================================================

final_model_decision = pd.DataFrame({

    "Decision_Type": [

        "Best In-Sample Fit",

        "Best Out-of-Sample QLIKE",

        "Best Out-of-Sample MSE",

        "Best Out-of-Sample MAE",

        "Primary Asymmetric Model"
    ],

    "Selected_Model": [

        best_aic_model,

        best_qlike_model,

        best_mse_model,

        best_mae_model,

        "Student-t EGARCH(1,1)"
    ],

    "Reason": [

        "Lowest AIC",

        "Lowest out-of-sample QLIKE",

        "Lowest out-of-sample MSE",

        "Lowest out-of-sample MAE",

        "Significant negative EGARCH gamma"
    ]
})


print("=" * 80)
print("FINSIGHT -- FINAL VOLATILITY MODEL DECISION")
print("=" * 80)


print(
    final_model_decision
    .to_string(index=False)
)


# Notebook cell 385
# ============================================================
# 03.9.6 -- SAVE FINAL MODEL SELECTION
# ============================================================

final_model_selection.to_csv(
    RESULTS_03_DIR /
    "03_9_final_volatility_model_selection.csv",
    index=False
)


final_model_decision.to_csv(
    RESULTS_03_DIR /
    "03_9_final_volatility_model_decision.csv",
    index=False
)


asymmetry_summary.to_csv(
    RESULTS_03_DIR /
    "03_9_asymmetry_summary.csv",
    index=False
)


print(
    " 03.9 model-selection results saved."
)


# Notebook cell 386
# ============================================================
# 03.9.7 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- SECTION 03 VOLATILITY MODEL SELECTION")
print("=" * 80)


print("\nMODEL PERFORMANCE")


print(
    final_model_selection[
        [
            "Model",
            "AIC",
            "BIC",
            "Forecast_MSE",
            "Forecast_MAE",
            "Forecast_QLIKE",
            "Overall_Rank_Score"
        ]
    ]
    .round(6)
    .to_string(index=False)
)


print("\n")


print(
    "Best in-sample model:",
    best_aic_model
)


print(
    "Best QLIKE forecasting model:",
    best_qlike_model
)


print(
    "Best MSE forecasting model:",
    best_mse_model
)


print(
    "Best MAE forecasting model:",
    best_mae_model
)


print("\nASYMMETRY")


print(
    "EGARCH gamma:",
    f"{egarch_gamma:.8f}"
)


print(
    "EGARCH gamma p-value:",
    f"{egarch_gamma_pvalue:.10g}"
)


print(
    "GJR gamma:",
    f"{gjr_gamma:.8f}"
)


print(
    "GJR gamma p-value:",
    f"{gjr_gamma_pvalue:.10g}"
)


print("\n")


print("=" * 80)
print("03.9 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 03.10 -- FINAL VOLATILITY REPORT & SECTION 03 CHECKPOINT"
)


# Notebook cell 387
# ============================================================
# FinSight -- 03.10
# FINAL OUT-OF-SAMPLE VaR & EXPECTED SHORTFALL
#
# SAME NOTEBOOK
# ============================================================

print("=" * 80)
print("03.10 -- FINAL OUT-OF-SAMPLE VaR & EXPECTED SHORTFALL")
print("=" * 80)


# Notebook cell 388
# ============================================================
# 03.10.1 -- PREPARE TEST DATA
# ============================================================

final_risk_test = (
    test_df[
        ["SPY_Return_Pct"]
    ]
    .copy()
)


final_risk_test[
    "Actual_Return"
] = (
    final_risk_test[
        "SPY_Return_Pct"
    ]
)


print(
    "Test observations:",
    len(final_risk_test)
)


print(
    "Start:",
    final_risk_test.index.min()
)


print(
    "End:",
    final_risk_test.index.max()
)


# Notebook cell 389
# ============================================================
# 03.10.2 -- ROLLING STUDENT-t GJR-GARCH VaR
# ============================================================

REFIT_EVERY_RISK = 20

risk_expanding_returns = (
    train_returns.copy()
)


final_risk_records = []


for i, current_date in enumerate(
    final_risk_test.index
):

    # --------------------------------------------------------
    # Refit model
    # --------------------------------------------------------

    if (
        i % REFIT_EVERY_RISK == 0
    ):

        print(
            f"Risk model refit: "
            f"{current_date.date()} "
            f"({i + 1}/{len(final_risk_test)})"
        )


        rolling_risk_model = arch_model(

            risk_expanding_returns,

            mean="Constant",

            vol="GARCH",

            p=1,

            o=1,

            q=1,

            dist="t",

            rescale=False
        )


        rolling_risk_result = (
            rolling_risk_model.fit(
                update_freq=0,
                disp="off"
            )
        )


    # --------------------------------------------------------
    # Forecast one-step-ahead variance
    # --------------------------------------------------------

    rolling_forecast = (
        rolling_risk_result
        .forecast(
            horizon=1,
            reindex=False
        )
    )


    forecast_variance = (
        rolling_forecast
        .variance
        .iloc[-1, 0]
    )


    forecast_volatility = np.sqrt(
        max(
            forecast_variance,
            1e-12
        )
    )


    # --------------------------------------------------------
    # Extract parameters available at this point
    # --------------------------------------------------------

    current_mu = (
        rolling_risk_result.params[
            "mu"
        ]
    )


    current_nu = (
        rolling_risk_result.params[
            "nu"
        ]
    )


    # --------------------------------------------------------
    # Actual return
    # --------------------------------------------------------

    actual_return = (
        final_risk_test
        .loc[
            current_date,
            "Actual_Return"
        ]
    )


    final_risk_records.append({

        "Date":
            current_date,

        "Actual_Return":
            actual_return,

        "Forecast_Variance":
            forecast_variance,

        "Forecast_Volatility":
            forecast_volatility,

        "Forecast_Mu":
            current_mu,

        "Student_t_Nu":
            current_nu
    })


    # --------------------------------------------------------
    # Add newly observed return
    # --------------------------------------------------------

    risk_expanding_returns = pd.concat(
        [
            risk_expanding_returns,

            pd.Series(
                [actual_return],
                index=[current_date],
                name="SPY_Return_Pct"
            )
        ]
    )


final_risk_df = pd.DataFrame(
    final_risk_records
)


final_risk_df = (
    final_risk_df
    .set_index("Date")
)


print("=" * 80)
print("ROLLING GJR-GARCH RISK MODEL COMPLETE")
print("=" * 80)


print(
    final_risk_df
    .head()
    .round(6)
)


# Notebook cell 390
# ============================================================
# 03.10.3 -- DYNAMIC STUDENT-t QUANTILES
# ============================================================

final_risk_df[
    "Q_95"
] = final_risk_df[
    "Student_t_Nu"
].apply(
    lambda nu:
        student_t_quantile(
            0.05,
            nu
        )
)


final_risk_df[
    "Q_99"
] = final_risk_df[
    "Student_t_Nu"
].apply(
    lambda nu:
        student_t_quantile(
            0.01,
            nu
        )
)


print(
    final_risk_df[
        [
            "Student_t_Nu",
            "Q_95",
            "Q_99"
        ]
    ]
    .describe()
    .round(6)
)


# Notebook cell 391
# ============================================================
# 03.10.4 -- DYNAMIC VaR
# ============================================================

final_risk_df[
    "VaR_95_Return"
] = (

    final_risk_df[
        "Forecast_Mu"
    ]

    +

    final_risk_df[
        "Forecast_Volatility"
    ]

    *

    final_risk_df[
        "Q_95"
    ]
)


final_risk_df[
    "VaR_99_Return"
] = (

    final_risk_df[
        "Forecast_Mu"
    ]

    +

    final_risk_df[
        "Forecast_Volatility"
    ]

    *

    final_risk_df[
        "Q_99"
    ]
)


# Positive loss representation

final_risk_df[
    "VaR_95_Loss"
] = -final_risk_df[
    "VaR_95_Return"
]


final_risk_df[
    "VaR_99_Loss"
] = -final_risk_df[
    "VaR_99_Return"
]


print("=" * 80)
print("DYNAMIC VaR")
print("=" * 80)


print(
    final_risk_df[
        [
            "Actual_Return",
            "VaR_95_Return",
            "VaR_99_Return"
        ]
    ]
    .head(10)
    .round(6)
)


# Notebook cell 392
# ============================================================
# 03.10.5 -- DYNAMIC EXPECTED SHORTFALL
# ============================================================

final_risk_df[
    "ES_95_Quantile"
] = final_risk_df[
    "Student_t_Nu"
].apply(
    lambda nu:
        student_t_expected_shortfall_quantile(
            0.05,
            nu
        )
)


final_risk_df[
    "ES_99_Quantile"
] = final_risk_df[
    "Student_t_Nu"
].apply(
    lambda nu:
        student_t_expected_shortfall_quantile(
            0.01,
            nu
        )
)


final_risk_df[
    "ES_95_Return"
] = (

    final_risk_df[
        "Forecast_Mu"
    ]

    +

    final_risk_df[
        "Forecast_Volatility"
    ]

    *

    final_risk_df[
        "ES_95_Quantile"
    ]
)


final_risk_df[
    "ES_99_Return"
] = (

    final_risk_df[
        "Forecast_Mu"
    ]

    +

    final_risk_df[
        "Forecast_Volatility"
    ]

    *

    final_risk_df[
        "ES_99_Quantile"
    ]
)


final_risk_df[
    "ES_95_Loss"
] = -final_risk_df[
    "ES_95_Return"
]


final_risk_df[
    "ES_99_Loss"
] = -final_risk_df[
    "ES_99_Return"
]


print("=" * 80)
print("DYNAMIC EXPECTED SHORTFALL")
print("=" * 80)


print(
    final_risk_df[
        [
            "ES_95_Return",
            "ES_99_Return"
        ]
    ]
    .describe()
    .round(6)
)


# Notebook cell 393
# ============================================================
# 03.10.6 -- DYNAMIC VaR VIOLATIONS
# ============================================================

final_risk_df[
    "VaR_95_Violation"
] = (

    final_risk_df[
        "Actual_Return"
    ]

    <

    final_risk_df[
        "VaR_95_Return"
    ]
)


final_risk_df[
    "VaR_99_Violation"
] = (

    final_risk_df[
        "Actual_Return"
    ]

    <

    final_risk_df[
        "VaR_99_Return"
    ]
)


n_final = len(
    final_risk_df
)


violations_95_final = int(
    final_risk_df[
        "VaR_95_Violation"
    ].sum()
)


violations_99_final = int(
    final_risk_df[
        "VaR_99_Violation"
    ].sum()
)


rate_95_final = (
    violations_95_final
    /
    n_final
)


rate_99_final = (
    violations_99_final
    /
    n_final
)


print("=" * 80)
print("FINAL OUT-OF-SAMPLE VaR COVERAGE")
print("=" * 80)


print(
    "95% VaR violations:",
    violations_95_final
)


print(
    "95% observed rate:",
    f"{rate_95_final:.6f}"
)


print(
    "95% expected rate:",
    "0.050000"
)


print()


print(
    "99% VaR violations:",
    violations_99_final
)


print(
    "99% observed rate:",
    f"{rate_99_final:.6f}"
)


print(
    "99% expected rate:",
    "0.010000"
)


# Notebook cell 394
# ============================================================
# 03.10.7 -- FINAL VaR COVERAGE TABLE
# ============================================================

final_var_coverage = pd.DataFrame({

    "Confidence_Level": [
        "95%",
        "99%"
    ],

    "Expected_Rate": [
        0.05,
        0.01
    ],

    "Observed_Rate": [
        rate_95_final,
        rate_99_final
    ],

    "Violations": [
        violations_95_final,
        violations_99_final
    ],

    "Observations": [
        n_final,
        n_final
    ]
})


final_var_coverage[
    "Rate_Error"
] = (
    final_var_coverage[
        "Observed_Rate"
    ]
    -
    final_var_coverage[
        "Expected_Rate"
    ]
)


print("=" * 80)
print("FINAL VaR COVERAGE TABLE")
print("=" * 80)


print(
    final_var_coverage
    .round(6)
    .to_string(index=False)
)


# Notebook cell 395
# ============================================================
# 03.10.8 -- EXPECTED SHORTFALL VALIDATION
# ============================================================

actual_95_tail_losses = (
    -final_risk_df.loc[
        final_risk_df[
            "VaR_95_Violation"
        ],
        "Actual_Return"
    ]
)


actual_99_tail_losses = (
    -final_risk_df.loc[
        final_risk_df[
            "VaR_99_Violation"
        ],
        "Actual_Return"
    ]
)


model_es_95 = (
    final_risk_df.loc[
        final_risk_df[
            "VaR_95_Violation"
        ],
        "ES_95_Loss"
    ]
    .mean()
)


model_es_99 = (
    final_risk_df.loc[
        final_risk_df[
            "VaR_99_Violation"
        ],
        "ES_99_Loss"
    ]
    .mean()
)


es_validation = pd.DataFrame({

    "Confidence_Level": [
        "95%",
        "99%"
    ],

    "Observed_Average_Tail_Loss": [
        actual_95_tail_losses.mean(),
        actual_99_tail_losses.mean()
    ],

    "Model_Expected_Shortfall": [
        model_es_95,
        model_es_99
    ],

    "Tail_Observations": [
        len(actual_95_tail_losses),
        len(actual_99_tail_losses)
    ]
})


print("=" * 80)
print("EXPECTED SHORTFALL VALIDATION")
print("=" * 80)


print(
    es_validation
    .round(6)
    .to_string(index=False)
)


# Notebook cell 396
# ============================================================
# 03.10.9 -- ADD VIX REGIMES
# ============================================================

risk_vix_alignment = (
    regime_forecast_df[
        [
            "VIX_Level",
            "VIX_Regime"
        ]
    ]
)


final_risk_df = (
    final_risk_df
    .join(
        risk_vix_alignment,
        how="left"
    )
)


print(
    final_risk_df[
        [
            "VIX_Level",
            "VIX_Regime"
        ]
    ]
    .head()
)


# Notebook cell 397
# ============================================================
# 03.10.10 -- FINAL VaR BY VIX REGIME
# ============================================================

final_var_regime_results = []


for regime_name, regime_data in (
    final_risk_df
    .groupby(
        "VIX_Regime"
    )
):

    n = len(
        regime_data
    )


    v95 = int(
        regime_data[
            "VaR_95_Violation"
        ].sum()
    )


    v99 = int(
        regime_data[
            "VaR_99_Violation"
        ].sum()
    )


    final_var_regime_results.append({

        "VIX_Regime":
            regime_name,

        "Observations":
            n,

        "VaR_95_Violations":
            v95,

        "VaR_95_Rate":
            v95 / n,

        "VaR_99_Violations":
            v99,

        "VaR_99_Rate":
            v99 / n,

        "Average_VIX":
            regime_data[
                "VIX_Level"
            ].mean()
    })


final_var_regime_results = pd.DataFrame(
    final_var_regime_results
)


print("=" * 80)
print("FINAL VaR PERFORMANCE BY VIX REGIME")
print("=" * 80)


print(
    final_var_regime_results
    .round(6)
    .to_string(index=False)
)


# Notebook cell 398
# ============================================================
# 03.10.11 -- FINAL VaR VISUALIZATION
# ============================================================

plt.figure(
    figsize=(15, 7)
)


plt.plot(
    final_risk_df.index,
    final_risk_df[
        "Actual_Return"
    ],
    linewidth=0.7,
    alpha=0.6,
    label="Actual SPY Return"
)


plt.plot(
    final_risk_df.index,
    final_risk_df[
        "VaR_95_Return"
    ],
    linewidth=1,
    label="Dynamic 95% VaR"
)


plt.plot(
    final_risk_df.index,
    final_risk_df[
        "VaR_99_Return"
    ],
    linewidth=1,
    label="Dynamic 99% VaR"
)


violation_mask = (
    final_risk_df[
        "VaR_95_Violation"
    ]
)


plt.scatter(
    final_risk_df.index[
        violation_mask
    ],
    final_risk_df.loc[
        violation_mask,
        "Actual_Return"
    ],
    s=18,
    label="95% VaR Violation"
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "Return (%)"
)


plt.title(
    "Out-of-Sample Student-t GJR-GARCH VaR"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_03_DIR /
    "03_10_final_dynamic_VaR.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 399
# ============================================================
# 03.10.12 -- SAVE FINAL RISK RESULTS
# ============================================================

final_risk_df.to_csv(
    RESULTS_03_DIR /
    "03_10_final_dynamic_VaR_ES.csv"
)


final_var_coverage.to_csv(
    RESULTS_03_DIR /
    "03_10_final_VaR_coverage.csv",
    index=False
)


es_validation.to_csv(
    RESULTS_03_DIR /
    "03_10_final_ES_validation.csv",
    index=False
)


final_var_regime_results.to_csv(
    RESULTS_03_DIR /
    "03_10_final_VaR_by_VIX_regime.csv",
    index=False
)


print(
    " Final VaR/ES results saved."
)


# Notebook cell 400
# ============================================================
# 03.10.13 -- SECTION 03 FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- SECTION 03 FINAL CHECKPOINT")
print("=" * 80)


print("\nVOLATILITY MODEL SELECTION")


print(
    "Best in-sample AIC:",
    best_aic_model
)


print(
    "Best out-of-sample QLIKE:",
    best_qlike_model
)


print(
    "Best out-of-sample MSE:",
    best_mse_model
)


print(
    "Best out-of-sample MAE:",
    best_mae_model
)


print("\n")


print(
    final_model_selection[
        [
            "Model",
            "AIC",
            "BIC",
            "Forecast_MSE",
            "Forecast_MAE",
            "Forecast_QLIKE",
            "Overall_Rank_Score"
        ]
    ]
    .round(6)
    .to_string(index=False)
)


print("\nFINAL VaR COVERAGE")


print(
    final_var_coverage
    .round(6)
    .to_string(index=False)
)


print("\nFINAL VaR BY VIX REGIME")


print(
    final_var_regime_results
    .round(6)
    .to_string(index=False)
)


print("\nEXPECTED SHORTFALL")


print(
    es_validation
    .round(6)
    .to_string(index=False)
)


print("\n")


print("=" * 80)
print("SECTION 03 -- GARCH & VOLATILITY COMPLETE")
print("=" * 80)
