"""FinSight experiment: 06_statistical_comparison.
Exported from the executed research notebook.
Requires the original sequential experiment context.
"""


# Notebook cell 609
# ============================================================
# FinSight -- SECTION 06
# VOLATILITY + DEEP LEARNING INTEGRATION
# ============================================================

print("=" * 80)
print("SECTION 06 -- VOLATILITY + DEEP LEARNING INTEGRATION")
print("=" * 80)

print("\nAVAILABLE FINAL MODELS")

print(
    "1. Random Forest / XGBoost regression models"
)

print(
    "2. Student-t GARCH family"
)

print(
    "3. Final Stacked LSTM"
)

print(
    "4. Final Transformer"
)

print("\n")

print("=" * 80)
print("SECTION 06 INITIALIZATION COMPLETE")
print("=" * 80)


# Notebook cell 610
# ============================================================
# FinSight -- 06.1
# FINAL MODEL OUTPUT ALIGNMENT
# ============================================================

print("=" * 80)
print("06.1 -- FINAL MODEL OUTPUT ALIGNMENT")
print("=" * 80)


# ============================================================
# 06.1.1 -- BASIC CHECKS
# ============================================================

print("\nCHECKING FINAL MODEL OUTPUTS")

print(
    "Transformer observations:",
    len(final_transformer_actual)
)

print(
    "Transformer predictions:",
    len(final_transformer_predictions)
)

print(
    "Transformer dates:",
    len(transformer_test_dates)
)


assert len(final_transformer_actual) == len(
    final_transformer_predictions
)

assert len(final_transformer_actual) == len(
    transformer_test_dates
)


print("\nTransformer alignment: PASSED")


# ============================================================
# 06.1.2 -- CREATE TRANSFORMER OUTPUT TABLE
# ============================================================

final_transformer_aligned = pd.DataFrame({

    "Date":
        pd.to_datetime(
            transformer_test_dates
        ),

    "Actual_Return":
        final_transformer_actual,

    "Transformer":
        final_transformer_predictions
})


# ============================================================
# 06.1.3 -- CHECK DUPLICATES
# ============================================================

duplicate_dates = (

    final_transformer_aligned[
        "Date"
    ]
    .duplicated()
    .sum()
)


print(
    "Duplicate dates:",
    duplicate_dates
)


assert duplicate_dates == 0


# ============================================================
# 06.1.4 -- CHECK MISSING VALUES
# ============================================================

missing_values = (

    final_transformer_aligned
    .isna()
    .sum()
    .sum()
)


infinite_values = (

    np.isinf(
        final_transformer_aligned[
            [
                "Actual_Return",
                "Transformer"
            ]
        ]
        .to_numpy()
    )
    .sum()
)


print(
    "Missing values:",
    missing_values
)

print(
    "Infinite values:",
    infinite_values
)


assert missing_values == 0

assert infinite_values == 0


print("\nNaN/infinity check: PASSED")


# ============================================================
# 06.1.5 -- BASIC RETURN STATISTICS
# ============================================================

print("\n")
print("=" * 80)
print("FINAL TRANSFORMER OUTPUT SUMMARY")
print("=" * 80)


print(
    "\nStart date:",
    final_transformer_aligned[
        "Date"
    ].min()
)


print(
    "End date:",
    final_transformer_aligned[
        "Date"
    ].max()
)


print(
    "Observations:",
    len(final_transformer_aligned)
)


print(
    "\nActual return mean:",
    final_transformer_aligned[
        "Actual_Return"
    ].mean()
)


print(
    "Transformer prediction mean:",
    final_transformer_aligned[
        "Transformer"
    ].mean()
)


print(
    "Actual return std:",
    final_transformer_aligned[
        "Actual_Return"
    ].std()
)


print(
    "Transformer prediction std:",
    final_transformer_aligned[
        "Transformer"
    ].std()
)


# ============================================================
# 06.1.6 -- SAVE ALIGNED OUTPUT
# ============================================================

final_transformer_aligned.to_csv(

    "final_transformer_aligned_output.csv",

    index=False
)


print(
    "\nSaved: final_transformer_aligned_output.csv"
)


# ============================================================
# 06.1.7 -- COMPLETE
# ============================================================

print("\n")
print("=" * 80)
print("06.1 COMPLETE")
print("=" * 80)


# Notebook cell 611
# ============================================================
# FinSight -- 06.2
# FINAL LSTM OUTPUT ALIGNMENT
# ============================================================

print("=" * 80)
print("06.2 -- FINAL LSTM OUTPUT ALIGNMENT")
print("=" * 80)


# ============================================================
# 06.2.1 -- CHECK FINAL LSTM OUTPUTS
# ============================================================

print("\nCHECKING FINAL LSTM OUTPUTS")

# Assign the final LSTM test results from Section 04.7
final_lstm_actual = final_y_test_actual
final_lstm_predictions = final_y_test_pred
final_lstm_test_dates = lstm_test.index

# These should already exist from Section 04
print(
    "LSTM observations:",
    len(final_lstm_actual)
)

print(
    "LSTM predictions:",
    len(final_lstm_predictions)
)

print(
    "LSTM dates:",
    len(final_lstm_test_dates)
)


assert len(final_lstm_actual) == len(
    final_lstm_predictions
)

assert len(final_lstm_actual) == len(
    final_lstm_test_dates
)


print("\nLSTM alignment: PASSED")


# ============================================================
# 06.2.2 -- CREATE LSTM OUTPUT TABLE
# ============================================================

final_lstm_aligned = pd.DataFrame({

    "Date":
        pd.to_datetime(
            final_lstm_test_dates
        ),

    "Actual_Return":
        final_lstm_actual,

    "LSTM":
        final_lstm_predictions
})


# ============================================================
# 06.2.3 -- CHECK DUPLICATES
# ============================================================

lstm_duplicate_dates = (

    final_lstm_aligned[
        "Date"
    ]
    .duplicated()
    .sum()
)


print(
    "Duplicate dates:",
    lstm_duplicate_dates
)


assert lstm_duplicate_dates == 0


# ============================================================
# 06.2.4 -- CHECK MISSING / INFINITE VALUES
# ============================================================

lstm_missing_values = (

    final_lstm_aligned
    .isna()
    .sum()
    .sum()
)


lstm_infinite_values = (

    np.isinf(
        final_lstm_aligned[
            [
                "Actual_Return",
                "LSTM"
            ]
        ]
        .to_numpy()
    )
    .sum()
)


print(
    "Missing values:",
    lstm_missing_values
)

print(
    "Infinite values:",
    lstm_infinite_values
)


assert lstm_missing_values == 0

assert lstm_infinite_values == 0


print("\nNaN/infinity check: PASSED")


# ============================================================
# 06.2.5 -- CHECK DATE RANGE
# ============================================================

print("\n")
print("=" * 80)
print("FINAL LSTM OUTPUT SUMMARY")
print("=" * 80)


print(
    "\nStart date:",
    final_lstm_aligned[
        "Date"
    ].min()
)


print(
    "End date:",
    final_lstm_aligned[
        "Date"
    ].max()
)


print(
    "Observations:",
    len(final_lstm_aligned)
)


# ============================================================
# 06.2.6 -- LSTM STATISTICS
# ============================================================

print(
    "\nActual return mean:",
    final_lstm_aligned[
        "Actual_Return"
    ].mean()
)


print(
    "LSTM prediction mean:",
    final_lstm_aligned[
        "LSTM"
    ].mean()
)


print(
    "Actual return std:",
    final_lstm_aligned[
        "Actual_Return"
    ].std()
)


print(
    "LSTM prediction std:",
    final_lstm_aligned[
        "LSTM"
    ].std()
)


# ============================================================
# 06.2.7 -- VERIFY SAME TEST PERIOD AS TRANSFORMER
# ============================================================

lstm_dates = set(
    final_lstm_aligned[
        "Date"
    ]
)

transformer_dates = set(
    final_transformer_aligned[
        "Date"
    ]
)


common_dates = (

    lstm_dates
    &
    transformer_dates
)


print("\n")
print(
    "Common dates with Transformer:",
    len(common_dates)
)


print(
    "LSTM-only dates:",
    len(
        lstm_dates
        -
        transformer_dates
    )
)


print(
    "Transformer-only dates:",
    len(
        transformer_dates
        -
        lstm_dates
    )
)


# ============================================================
# 06.2.8 -- SAVE
# ============================================================

final_lstm_aligned.to_csv(

    "final_lstm_aligned_output.csv",

    index=False
)


print(
    "\nSaved: final_lstm_aligned_output.csv"
)


# ============================================================
# 06.2.9 -- COMPLETE
# ============================================================

print("\n")
print("=" * 80)
print("06.2 COMPLETE")
print("=" * 80)


# Notebook cell 612
# ============================================================
# FinSight -- 06.3
# MERGE FINAL LSTM + TRANSFORMER OUTPUTS
# ============================================================

print("=" * 80)
print("06.3 -- MERGE FINAL LSTM + TRANSFORMER OUTPUTS")
print("=" * 80)


# ============================================================
# 06.3.1 -- MERGE
# ============================================================

final_deep_learning_comparison = (

    final_lstm_aligned[
        [
            "Date",
            "Actual_Return",
            "LSTM"
        ]
    ]

    .merge(

        final_transformer_aligned[
            [
                "Date",
                "Transformer"
            ]
        ],

        on="Date",

        how="inner"

    )

    .sort_values(
        "Date"
    )

    .reset_index(
        drop=True
    )
)


# ============================================================
# 06.3.2 -- VERIFY MERGE
# ============================================================

print("\nMERGE CHECK")

print(
    "Observations:",
    len(final_deep_learning_comparison)
)


print(
    "Start date:",
    final_deep_learning_comparison[
        "Date"
    ].min()
)


print(
    "End date:",
    final_deep_learning_comparison[
        "Date"
    ].max()
)


assert len(
    final_deep_learning_comparison
) == 584


# ============================================================
# 06.3.3 -- VERIFY ACTUAL RETURNS
# ============================================================

lstm_actual_check = (

    final_deep_learning_comparison[
        "Actual_Return"
    ]
)


# Reconstruct Transformer actuals
transformer_actual_check = (

    final_transformer_aligned

    .set_index("Date")

    .loc[
        final_deep_learning_comparison[
            "Date"
        ],
        "Actual_Return"
    ]

    .to_numpy()
)


actual_difference = np.max(

    np.abs(

        lstm_actual_check.to_numpy()

        -

        transformer_actual_check
    )
)


print(
    "Maximum actual-return difference:",
    actual_difference
)


assert actual_difference < 1e-8


print(
    "Actual-return consistency: PASSED"
)


# ============================================================
# 06.3.4 -- CHECK MISSING VALUES
# ============================================================

print("\nMISSING VALUE CHECK")

print(
    final_deep_learning_comparison
    .isna()
    .sum()
)


assert (

    final_deep_learning_comparison
    .isna()
    .sum()
    .sum()

    == 0
)


# ============================================================
# 06.3.5 -- CHECK INFINITE VALUES
# ============================================================

numeric_columns = [

    "Actual_Return",

    "LSTM",

    "Transformer"
]


infinite_count = (

    np.isinf(

        final_deep_learning_comparison[
            numeric_columns
        ]
        .to_numpy()

    )
    .sum()
)


print(
    "\nInfinite values:",
    infinite_count
)


assert infinite_count == 0


print(
    "NaN/infinity check: PASSED"
)


# ============================================================
# 06.3.6 -- SUMMARY
# ============================================================

print("\n")
print("=" * 80)
print("FINAL DEEP LEARNING COMPARISON")
print("=" * 80)


print(
    final_deep_learning_comparison
    .head()
    .to_string(
        index=False
    )
)


print("\n...")


print(
    final_deep_learning_comparison
    .tail()
    .to_string(
        index=False
    )
)


# ============================================================
# 06.3.7 -- SAVE
# ============================================================

final_deep_learning_comparison.to_csv(

    "final_deep_learning_comparison.csv",

    index=False
)


print(
    "\nSaved: final_deep_learning_comparison.csv"
)


# ============================================================
# 06.3.8 -- COMPLETE
# ============================================================

print("\n")
print("=" * 80)
print("06.3 COMPLETE")
print("=" * 80)


# Notebook cell 613
# ============================================================
# FinSight -- 06.4
# FINAL LSTM VS TRANSFORMER PERFORMANCE
# ============================================================

print("=" * 80)
print("06.4 -- FINAL LSTM VS TRANSFORMER PERFORMANCE")
print("=" * 80)


# ============================================================
# 06.4.1 -- EXTRACT SERIES
# ============================================================

actual = (
    final_deep_learning_comparison[
        "Actual_Return"
    ]
    .to_numpy()
)

lstm_predictions = (
    final_deep_learning_comparison[
        "LSTM"
    ]
    .to_numpy()
)

transformer_predictions = (
    final_deep_learning_comparison[
        "Transformer"
    ]
    .to_numpy()
)


# ============================================================
# 06.4.2 -- ZERO-RETURN BENCHMARK
# ============================================================

zero_predictions = np.zeros_like(actual)


zero_mae = mean_absolute_error(
    actual,
    zero_predictions
)


zero_rmse = np.sqrt(
    mean_squared_error(
        actual,
        zero_predictions
    )
)


zero_r2 = r2_score(
    actual,
    zero_predictions
)


# ============================================================
# 06.4.3 -- LSTM METRICS
# ============================================================

lstm_mae = mean_absolute_error(
    actual,
    lstm_predictions
)


lstm_rmse = np.sqrt(
    mean_squared_error(
        actual,
        lstm_predictions
    )
)


lstm_r2 = r2_score(
    actual,
    lstm_predictions
)


if (
    np.std(actual) > 0
    and
    np.std(lstm_predictions) > 0
):

    lstm_correlation = np.corrcoef(
        actual,
        lstm_predictions
    )[0, 1]

else:

    lstm_correlation = np.nan


lstm_directional_accuracy = np.mean(

    np.sign(actual)
    ==
    np.sign(lstm_predictions)
)


lstm_actual_std = np.std(actual)

lstm_prediction_std = np.std(
    lstm_predictions
)


lstm_std_ratio = (
    lstm_prediction_std
    /
    lstm_actual_std
)


lstm_mae_improvement = (

    (
        zero_mae
        -
        lstm_mae
    )
    /
    zero_mae
    *
    100
)


lstm_rmse_improvement = (

    (
        zero_rmse
        -
        lstm_rmse
    )
    /
    zero_rmse
    *
    100
)


# ============================================================
# 06.4.4 -- TRANSFORMER METRICS
# ============================================================

transformer_mae = mean_absolute_error(
    actual,
    transformer_predictions
)


transformer_rmse = np.sqrt(
    mean_squared_error(
        actual,
        transformer_predictions
    )
)


transformer_r2 = r2_score(
    actual,
    transformer_predictions
)


if (
    np.std(actual) > 0
    and
    np.std(transformer_predictions) > 0
):

    transformer_correlation = np.corrcoef(
        actual,
        transformer_predictions
    )[0, 1]

else:

    transformer_correlation = np.nan


transformer_directional_accuracy = np.mean(

    np.sign(actual)
    ==
    np.sign(transformer_predictions)
)


transformer_actual_std = np.std(actual)

transformer_prediction_std = np.std(
    transformer_predictions
)


transformer_std_ratio = (

    transformer_prediction_std
    /
    transformer_actual_std
)


transformer_mae_improvement = (

    (
        zero_mae
        -
        transformer_mae
    )
    /
    zero_mae
    *
    100
)


transformer_rmse_improvement = (

    (
        zero_rmse
        -
        transformer_rmse
    )
    /
    zero_rmse
    *
    100
)


# ============================================================
# 06.4.5 -- CREATE FINAL PERFORMANCE TABLE
# ============================================================

final_deep_learning_performance = pd.DataFrame({

    "Model": [

        "Zero Return",

        "Final Stacked LSTM",

        "Final Transformer"
    ],

    "MAE": [

        zero_mae,

        lstm_mae,

        transformer_mae
    ],

    "RMSE": [

        zero_rmse,

        lstm_rmse,

        transformer_rmse
    ],

    "R2": [

        zero_r2,

        lstm_r2,

        transformer_r2
    ],

    "Correlation": [

        np.nan,

        lstm_correlation,

        transformer_correlation
    ],

    "Directional_Accuracy": [

        np.nan,

        lstm_directional_accuracy,

        transformer_directional_accuracy
    ],

    "Prediction_Std": [

        np.nan,

        lstm_prediction_std,

        transformer_prediction_std
    ],

    "Prediction_Std_Ratio": [

        np.nan,

        lstm_std_ratio,

        transformer_std_ratio
    ],

    "MAE_Improvement_Pct": [

        np.nan,

        lstm_mae_improvement,

        transformer_mae_improvement
    ],

    "RMSE_Improvement_Pct": [

        np.nan,

        lstm_rmse_improvement,

        transformer_rmse_improvement
    ]
})


# ============================================================
# 06.4.6 -- DISPLAY
# ============================================================

print("\n")
print("=" * 80)
print("FINAL DEEP LEARNING PERFORMANCE")
print("=" * 80)


print(
    final_deep_learning_performance
    .to_string(
        index=False,
        float_format=lambda x: f"{x:.8f}"
    )
)


# ============================================================
# 06.4.7 -- EXPLICIT MODEL WINNERS
# ============================================================

print("\n")
print("=" * 80)
print("MODEL COMPARISON")
print("=" * 80)


if lstm_mae < transformer_mae:

    print(
        "Best MAE: Final Stacked LSTM"
    )

else:

    print(
        "Best MAE: Final Transformer"
    )


if lstm_rmse < transformer_rmse:

    print(
        "Best RMSE: Final Stacked LSTM"
    )

else:

    print(
        "Best RMSE: Final Transformer"
    )


if lstm_directional_accuracy > transformer_directional_accuracy:

    print(
        "Best Directional Accuracy: Final Stacked LSTM"
    )

else:

    print(
        "Best Directional Accuracy: Final Transformer"
    )


if lstm_correlation > transformer_correlation:

    print(
        "Higher Correlation: Final Stacked LSTM"
    )

else:

    print(
        "Higher Correlation: Final Transformer"
    )


# ============================================================
# 06.4.8 -- SAVE
# ============================================================

final_deep_learning_performance.to_csv(

    "final_deep_learning_performance.csv",

    index=False
)


print(
    "\nSaved: final_deep_learning_performance.csv"
)


# ============================================================
# 06.4.9 -- COMPLETE
# ============================================================

print("\n")
print("=" * 80)
print("06.4 COMPLETE")
print("=" * 80)


# Notebook cell 614
# ============================================================
# FinSight -- 06.5
# LSTM VS TRANSFORMER ERROR ANALYSIS
# ============================================================

print("=" * 80)
print("06.5 -- LSTM VS TRANSFORMER ERROR ANALYSIS")
print("=" * 80)


# ============================================================
# 06.5.1 -- CALCULATE DAILY ERRORS
# ============================================================

comparison_errors = final_deep_learning_comparison.copy()


comparison_errors["LSTM_Error"] = (

    comparison_errors["Actual_Return"]
    -
    comparison_errors["LSTM"]
)


comparison_errors["Transformer_Error"] = (

    comparison_errors["Actual_Return"]
    -
    comparison_errors["Transformer"]
)


comparison_errors["LSTM_Absolute_Error"] = (

    np.abs(
        comparison_errors["LSTM_Error"]
    )
)


comparison_errors["Transformer_Absolute_Error"] = (

    np.abs(
        comparison_errors["Transformer_Error"]
    )
)

comparison_errors["LSTM_Squared_Error"] = (

    comparison_errors["LSTM_Error"] ** 2
)


comparison_errors["Transformer_Squared_Error"] = (

    comparison_errors["Transformer_Error"] ** 2
)


# ============================================================
# 06.5.2 -- ERROR DIFFERENCE
# ============================================================

comparison_errors["MAE_Error_Difference"] = (

    comparison_errors["LSTM_Absolute_Error"]
    -
    comparison_errors["Transformer_Absolute_Error"]
)


comparison_errors["RMSE_Loss_Difference"] = (

    comparison_errors["LSTM_Squared_Error"]
    -
    comparison_errors["Transformer_Squared_Error"]
)


# Positive MAE difference:
# Transformer has smaller absolute error.
#
# Negative MAE difference:
# LSTM has smaller absolute error.


# ============================================================
# 06.5.3 -- WHICH MODEL WINS EACH DAY?
# ============================================================

comparison_errors["Daily_MAE_Winner"] = np.where(

    comparison_errors["LSTM_Absolute_Error"]
    <
    comparison_errors["Transformer_Absolute_Error"],

    "LSTM",

    np.where(

        comparison_errors["LSTM_Absolute_Error"]
        >
        comparison_errors["Transformer_Absolute_Error"],

        "Transformer",

        "Tie"
    )
)


# ============================================================
# 06.5.4 -- COUNT DAILY WINS
# ============================================================

lstm_daily_wins = (

    comparison_errors[
        "Daily_MAE_Winner"
    ]
    ==
    "LSTM"
).sum()


transformer_daily_wins = (

    comparison_errors[
        "Daily_MAE_Winner"
    ]
    ==
    "Transformer"
).sum()


daily_ties = (

    comparison_errors[
        "Daily_MAE_Winner"
    ]
    ==
    "Tie"
).sum()


total_observations = len(
    comparison_errors
)


lstm_win_rate = (

    lstm_daily_wins
    /
    total_observations
)


transformer_win_rate = (

    transformer_daily_wins
    /
    total_observations
)


# ============================================================
# 06.5.5 -- PRINT ERROR COMPARISON
# ============================================================

print("\n")
print("=" * 80)
print("DAILY ERROR COMPARISON")
print("=" * 80)


print(
    f"LSTM mean absolute error: "
    f"{comparison_errors['LSTM_Absolute_Error'].mean():.8f}"
)


print(
    f"Transformer mean absolute error: "
    f"{comparison_errors['Transformer_Absolute_Error'].mean():.8f}"
)


print(
    f"LSTM median absolute error: "
    f"{comparison_errors['LSTM_Absolute_Error'].median():.8f}"
)


print(
    f"Transformer median absolute error: "
    f"{comparison_errors['Transformer_Absolute_Error'].median():.8f}"
)


print(
    f"\nLSTM daily wins: "
    f"{lstm_daily_wins}"
)


print(
    f"Transformer daily wins: "
    f"{transformer_daily_wins}"
)


print(
    f"Ties: "
    f"{daily_ties}"
)


print(
    f"\nLSTM win rate: "
    f"{lstm_win_rate:.2%}"
)


print(
    f"Transformer win rate: "
    f"{transformer_win_rate:.2%}"
)


# ============================================================
# 06.5.6 -- ERROR DISTRIBUTION
# ============================================================

print("\n")
print("=" * 80)
print("ERROR DISTRIBUTION COMPARISON")
print("=" * 80)


print(
    "\nLSTM absolute error:"
)


print(
    comparison_errors[
        "LSTM_Absolute_Error"
    ]
    .describe()
    .to_string()
)


print(
    "\nTransformer absolute error:"
)


print(
    comparison_errors[
        "Transformer_Absolute_Error"
    ]
    .describe()
    .to_string()
)


# ============================================================
# 06.5.7 -- ERROR CORRELATION
# ============================================================

error_correlation = np.corrcoef(

    comparison_errors[
        "LSTM_Absolute_Error"
    ],

    comparison_errors[
        "Transformer_Absolute_Error"
    ]

)[0, 1]


print("\n")
print(
    f"Correlation between LSTM and Transformer "
    f"absolute errors: {error_correlation:.6f}"
)


# ============================================================
# 06.5.8 -- PAIRED LOSS COMPARISON
# ============================================================

mae_loss_difference = (

    comparison_errors[
        "LSTM_Absolute_Error"
    ]
    -
    comparison_errors[
        "Transformer_Absolute_Error"
    ]
)


print("\n")
print("=" * 80)
print("PAIRED LOSS COMPARISON")
print("=" * 80)


print(
    f"Mean loss difference: "
    f"{mae_loss_difference.mean():.8f}"
)


print(
    f"Median loss difference: "
    f"{mae_loss_difference.median():.8f}"
)


print(
    f"Std loss difference: "
    f"{mae_loss_difference.std():.8f}"
)


# ============================================================
# 06.5.9 -- SAVE ERROR COMPARISON
# ============================================================

comparison_errors.to_csv(

    "lstm_vs_transformer_error_comparison.csv",

    index=False
)


print(
    "\nSaved: lstm_vs_transformer_error_comparison.csv"
)


# ============================================================
# 06.5.10 -- COMPLETE
# ============================================================

print("\n")
print("=" * 80)
print("06.5 COMPLETE")
print("=" * 80)


# Notebook cell 615
# ============================================================
# FinSight -- 06.6
# STATISTICAL COMPARISON — LSTM VS TRANSFORMER
# ============================================================

print("=" * 80)
print("06.6 -- STATISTICAL COMPARISON")
print("=" * 80)


# ============================================================
# 06.6.1 -- IMPORT STATISTICAL TOOLS
# ============================================================

from scipy import stats


# ============================================================
# 06.6.2 -- PAIRED ABSOLUTE-ERROR TEST
# ============================================================

lstm_abs_errors = (

    comparison_errors[
        "LSTM_Absolute_Error"
    ]
    .to_numpy()
)


transformer_abs_errors = (

    comparison_errors[
        "Transformer_Absolute_Error"
    ]
    .to_numpy()
)


error_difference = (

    lstm_abs_errors
    -
    transformer_abs_errors
)


# ============================================================
# 06.6.3 -- PAIRED T-TEST
# ============================================================

paired_t_statistic, paired_t_pvalue = (

    stats.ttest_rel(

        lstm_abs_errors,

        transformer_abs_errors
    )
)


print("\n")
print("=" * 80)
print("PAIRED T-TEST -- ABSOLUTE ERRORS")
print("=" * 80)


print(
    f"t-statistic: "
    f"{paired_t_statistic:.8f}"
)


print(
    f"p-value: "
    f"{paired_t_pvalue:.8f}"
)


# ============================================================
# 06.6.4 -- WILCOXON SIGNED-RANK TEST
# ============================================================

try:

    wilcoxon_statistic, wilcoxon_pvalue = (

        stats.wilcoxon(

            lstm_abs_errors,

            transformer_abs_errors,

            alternative="two-sided"
        )
    )

except ValueError:

    wilcoxon_statistic = np.nan

    wilcoxon_pvalue = np.nan


print("\n")
print("=" * 80)
print("WILCOXON SIGNED-RANK TEST")
print("=" * 80)


print(
    f"Statistic: "
    f"{wilcoxon_statistic:.8f}"
)


print(
    f"p-value: "
    f"{wilcoxon_pvalue:.8f}"
)


# ============================================================
# 06.6.5 -- EFFECT SIZE
# ============================================================

difference_mean = np.mean(
    error_difference
)


difference_std = np.std(
    error_difference,
    ddof=1
)


if difference_std > 0:

    cohens_d = (

        difference_mean
        /
        difference_std
    )

else:

    cohens_d = np.nan


print("\n")
print("=" * 80)
print("ERROR DIFFERENCE / EFFECT SIZE")
print("=" * 80)


print(
    f"Mean error difference: "
    f"{difference_mean:.8f}"
)


print(
    f"Std error difference: "
    f"{difference_std:.8f}"
)


print(
    f"Cohen's d: "
    f"{cohens_d:.8f}"
)


# ============================================================
# 06.6.6 -- BOOTSTRAP CONFIDENCE INTERVAL
# ============================================================

rng = np.random.default_rng(
    42
)


bootstrap_means = []


n_bootstrap = 5000


n_observations = len(
    error_difference
)


for _ in range(
    n_bootstrap
):

    sampled_difference = rng.choice(

        error_difference,

        size=n_observations,

        replace=True
    )


    bootstrap_means.append(

        np.mean(
            sampled_difference
        )
    )


bootstrap_means = np.array(
    bootstrap_means
)


bootstrap_ci_lower = np.percentile(

    bootstrap_means,

    2.5
)


bootstrap_ci_upper = np.percentile(

    bootstrap_means,

    97.5
)


print("\n")
print("=" * 80)
print("BOOTSTRAP 95% CONFIDENCE INTERVAL")
print("=" * 80)


print(
    f"Mean MAE difference: "
    f"{difference_mean:.8f}"
)


print(
    f"95% CI lower: "
    f"{bootstrap_ci_lower:.8f}"
)


print(
    f"95% CI upper: "
    f"{bootstrap_ci_upper:.8f}"
)


# ============================================================
# 06.6.7 -- INTERPRETATION
# ============================================================

print("\n")
print("=" * 80)
print("STATISTICAL INTERPRETATION")
print("=" * 80)


alpha = 0.05


if paired_t_pvalue < alpha:

    print(
        "Paired t-test: statistically significant "
        "difference at the 5% level."
    )

else:

    print(
        "Paired t-test: NOT statistically significant "
        "at the 5% level."
    )


if wilcoxon_pvalue < alpha:

    print(
        "Wilcoxon test: statistically significant "
        "difference at the 5% level."
    )

else:

    print(
        "Wilcoxon test: NOT statistically significant "
        "at the 5% level."
    )


if (

    bootstrap_ci_lower > 0
    or
    bootstrap_ci_upper < 0

):

    print(
        "Bootstrap CI: zero is outside the 95% CI."
    )

else:

    print(
        "Bootstrap CI: zero is inside the 95% CI."
    )


# ============================================================
# 06.6.8 -- SAVE STATISTICAL RESULTS
# ============================================================

statistical_comparison_df = pd.DataFrame({

    "Comparison": [
        "LSTM vs Transformer"
    ],

    "Mean_MAE_Difference": [
        difference_mean
    ],

    "Std_MAE_Difference": [
        difference_std
    ],

    "Paired_t_Statistic": [
        paired_t_statistic
    ],

    "Paired_t_pvalue": [
        paired_t_pvalue
    ],

    "Wilcoxon_Statistic": [
        wilcoxon_statistic
    ],

    "Wilcoxon_pvalue": [
        wilcoxon_pvalue
    ],

    "Cohens_d": [
        cohens_d
    ],

    "Bootstrap_CI_Lower": [
        bootstrap_ci_lower
    ],

    "Bootstrap_CI_Upper": [
        bootstrap_ci_upper
    ]
})


statistical_comparison_df.to_csv(

    "lstm_vs_transformer_statistical_comparison.csv",

    index=False
)


print(
    "\nSaved: "
    "lstm_vs_transformer_statistical_comparison.csv"
)


# ============================================================
# 06.6.9 -- COMPLETE
# ============================================================

print("\n")
print("=" * 80)
print("06.6 COMPLETE")
print("=" * 80)


# Notebook cell 616
# ============================================================
# FinSight -- 06.7
# FINAL DEEP-LEARNING MODEL SELECTION
# ============================================================

print("=" * 80)
print("06.7 -- FINAL DEEP-LEARNING MODEL SELECTION")
print("=" * 80)


# ============================================================
# 06.7.1 -- CREATE FINAL MODEL TABLE
# ============================================================

final_model_selection = final_deep_learning_performance.copy()


# ------------------------------------------------------------
# Extract model rows
# ------------------------------------------------------------

zero_row = final_model_selection[
    final_model_selection["Model"]
    .str.contains(
        "Zero",
        case=False,
        na=False
    )
].iloc[0]


lstm_row = final_model_selection[
    final_model_selection["Model"]
    .str.contains(
        "LSTM",
        case=False,
        na=False
    )
].iloc[0]


transformer_row = final_model_selection[
    final_model_selection["Model"]
    .str.contains(
        "Transformer",
        case=False,
        na=False
    )
].iloc[0]


# ============================================================
# 06.7.2 -- DISPLAY FINAL PERFORMANCE
# ============================================================

print("\n")
print("=" * 80)
print("FINAL DEEP-LEARNING PERFORMANCE")
print("=" * 80)


display_columns = [
    "Model",
    "MAE",
    "RMSE",
    "R2",
    "Correlation",
    "Directional_Accuracy",
    "Prediction_Std_Ratio"
]


print(
    final_model_selection[
        [
            c for c in display_columns
            if c in final_model_selection.columns
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# 06.7.3 -- IDENTIFY BEST MODELS BY INDIVIDUAL METRICS
# ============================================================

non_zero_models = final_model_selection[
    ~final_model_selection["Model"]
    .str.contains(
        "Zero",
        case=False,
        na=False
    )
].copy()


best_mae_model = (

    non_zero_models
    .loc[
        non_zero_models["MAE"].idxmin(),
        "Model"
    ]
)


best_rmse_model = (

    non_zero_models
    .loc[
        non_zero_models["RMSE"].idxmin(),
        "Model"
    ]
)


best_r2_model = (

    non_zero_models
    .loc[
        non_zero_models["R2"].idxmax(),
        "Model"
    ]
)


best_correlation_model = (

    non_zero_models
    .loc[
        non_zero_models["Correlation"].idxmax(),
        "Model"
    ]
)


best_direction_model = (

    non_zero_models
    .loc[
        non_zero_models[
            "Directional_Accuracy"
        ].idxmax(),
        "Model"
    ]
)


# ============================================================
# 06.7.4 -- PRINT INDIVIDUAL WINNERS
# ============================================================

print("\n")
print("=" * 80)
print("INDIVIDUAL METRIC WINNERS")
print("=" * 80)


print(
    f"Best MAE: {best_mae_model}"
)


print(
    f"Best RMSE: {best_rmse_model}"
)


print(
    f"Best R2: {best_r2_model}"
)


print(
    f"Best correlation: "
    f"{best_correlation_model}"
)


print(
    f"Best directional accuracy: "
    f"{best_direction_model}"
)


# ============================================================
# 06.7.5 -- CALCULATE BENCHMARK IMPROVEMENTS
# ============================================================

zero_mae = zero_row["MAE"]
zero_rmse = zero_row["RMSE"]


non_zero_models["MAE_Improvement_Pct"] = (

    (
        zero_mae
        -
        non_zero_models["MAE"]
    )
    /
    zero_mae
    *
    100
)


non_zero_models["RMSE_Improvement_Pct"] = (

    (
        zero_rmse
        -
        non_zero_models["RMSE"]
    )
    /
    zero_rmse
    *
    100
)


# ============================================================
# 06.7.6 -- PRINT BENCHMARK IMPROVEMENTS
# ============================================================

print("\n")
print("=" * 80)
print("IMPROVEMENT OVER ZERO-RETURN BENCHMARK")
print("=" * 80)


for _, row in non_zero_models.iterrows():

    print(
        f"\n{row['Model']}"
    )

    print(
        f"MAE improvement: "
        f"{row['MAE_Improvement_Pct']:.4f}%"
    )

    print(
        f"RMSE improvement: "
        f"{row['RMSE_Improvement_Pct']:.4f}%"
    )


# ============================================================
# 06.7.7 -- DAILY LSTM VS TRANSFORMER EVIDENCE
# ============================================================

lstm_mean_mae = (

    comparison_errors[
        "LSTM_Absolute_Error"
    ].mean()
)


transformer_mean_mae = (

    comparison_errors[
        "Transformer_Absolute_Error"
    ].mean()
)


transformer_daily_win_rate = (

    (
        comparison_errors[
            "Daily_MAE_Winner"
        ]
        ==
        "Transformer"
    ).mean()
)


lstm_daily_win_rate = (

    (
        comparison_errors[
            "Daily_MAE_Winner"
        ]
        ==
        "LSTM"
    ).mean()
)


print("\n")
print("=" * 80)
print("PAIRED DAILY ERROR EVIDENCE")
print("=" * 80)


print(
    f"LSTM MAE: "
    f"{lstm_mean_mae:.8f}"
)


print(
    f"Transformer MAE: "
    f"{transformer_mean_mae:.8f}"
)


print(
    f"LSTM daily win rate: "
    f"{lstm_daily_win_rate:.2%}"
)


print(
    f"Transformer daily win rate: "
    f"{transformer_daily_win_rate:.2%}"
)


print(
    f"Paired t-test p-value: "
    f"{paired_t_pvalue:.8f}"
)


print(
    f"Wilcoxon p-value: "
    f"{wilcoxon_pvalue:.8f}"
)


print(
    f"Cohen's d: "
    f"{cohens_d:.8f}"
)


print(
    f"Bootstrap 95% CI: "
    f"[{bootstrap_ci_lower:.8f}, "
    f"{bootstrap_ci_upper:.8f}]"
)


# ============================================================
# 06.7.8 -- FINAL MODEL DECISION
# ============================================================

# The Transformer has the lowest MAE/RMSE and best
# directional accuracy, but statistical evidence is mixed.
#
# Therefore we distinguish:
#
# 1. BEST POINT-FORECAST MODEL
# 2. MOST RELIABLE STATISTICAL CONCLUSION


best_point_forecast_model = best_mae_model


if (

    paired_t_pvalue < 0.05
    and
    wilcoxon_pvalue < 0.05
    and
    bootstrap_ci_lower > 0

):

    statistical_evidence = (
        "Strong evidence that the Transformer "
        "outperforms the LSTM."
    )

elif (

    wilcoxon_pvalue < 0.05

):

    statistical_evidence = (
        "Mixed evidence: Wilcoxon detects a "
        "difference, but the t-test and bootstrap "
        "do not provide uniform 5% significance."
    )

else:

    statistical_evidence = (
        "No statistically significant evidence "
        "of a difference between the models."
    )


print("\n")
print("=" * 80)
print("FINAL MODEL DECISION")
print("=" * 80)


print(
    f"Best point-forecast model: "
    f"{best_point_forecast_model}"
)


print(
    "\nStatistical conclusion:"
)


print(
    statistical_evidence
)


# ============================================================
# 06.7.9 -- FINAL RESEARCH INTERPRETATION
# ============================================================

print("\n")
print("=" * 80)
print("RESEARCH INTERPRETATION")
print("=" * 80)


print(
    "\nThe Transformer achieves the lowest MAE "
    "and RMSE among the deep-learning models."
)


print(
    "It also achieves the highest directional "
    "accuracy."
)


print(
    "However, the improvement in absolute error "
    "over the LSTM is small."
)


print(
    "The effect size is very small, and the "
    "bootstrap confidence interval includes zero."
)


print(
    "Therefore, the Transformer should be selected "
    "as the best point-forecast model, but its "
    "superiority over the LSTM should NOT be "
    "described as statistically definitive."
)


print(
    "\nThe final model selection is therefore "
    "performance-based rather than based on a "
    "strong statistical claim of superiority."
)


# ============================================================
# 06.7.10 -- SAVE FINAL SELECTION
# ============================================================

final_model_selection_output = (
    non_zero_models.copy()
)


final_model_selection_output[
    "Statistical_Evidence"
] = statistical_evidence


final_model_selection_output[
    "Selected_Best_Point_Forecast_Model"
] = (
    best_point_forecast_model
)


final_model_selection_output[
    "Transformer_Daily_Win_Rate"
] = (
    transformer_daily_win_rate
)


final_model_selection_output[
    "LSTM_Daily_Win_Rate"
] = (
    lstm_daily_win_rate
)


final_model_selection_output[
    "Paired_t_pvalue"
] = (
    paired_t_pvalue
)


final_model_selection_output[
    "Wilcoxon_pvalue"
] = (
    wilcoxon_pvalue
)


final_model_selection_output[
    "Cohens_d"
] = (
    cohens_d
)


final_model_selection_output[
    "Bootstrap_CI_Lower"
] = (
    bootstrap_ci_lower
)


final_model_selection_output[
    "Bootstrap_CI_Upper"
] = (
    bootstrap_ci_upper
)


final_model_selection_output.to_csv(

    "final_deep_learning_model_selection.csv",

    index=False
)


print(
    "\nSaved: "
    "lstm_vs_transformer_statistical_comparison.csv"
)


# ============================================================
# 06.7 COMPLETE
# ============================================================

print("\n")
print("=" * 80)
print("06.7 COMPLETE")
print("=" * 80)


# Notebook cell 617
# ============================================================
# FinSight -- 06.8
# FINAL DEEP-LEARNING VISUALIZATION
# ============================================================

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

print("=" * 80)
print("06.8 -- FINAL DEEP-LEARNING VISUALIZATION")
print("=" * 80)


# ============================================================
# 06.8.1 -- PREPARE COMMON COMPARISON DATA
# ============================================================

# Use the already-created comparison_errors dataframe
viz_df = comparison_errors.copy()


# ------------------------------------------------------------
# Detect the actual return/prediction columns
# ------------------------------------------------------------

possible_actual_columns = [
    "Actual_Return",
    "Actual",
    "actual",
    "y_true"
]

possible_lstm_columns = [
    "LSTM",
    "LSTM_Prediction",
    "LSTM_Return",
    "LSTM_Predicted_Return"
]

possible_transformer_columns = [
    "Transformer",
    "Transformer_Prediction",
    "Transformer_Return",
    "Transformer_Predicted_Return"
]


def find_column(df, candidates):

    for col in candidates:

        if col in df.columns:
            return col

    return None


actual_col = find_column(
    viz_df,
    possible_actual_columns
)

lstm_col = find_column(
    viz_df,
    possible_lstm_columns
)

transformer_col = find_column(
    viz_df,
    possible_transformer_columns
)


# ============================================================
# 06.8.2 -- FALLBACK TO ALIGNED OUTPUT DATA
# ============================================================

if actual_col is None or lstm_col is None or transformer_col is None:

    print(
        "\nPrimary comparison dataframe does not contain "
        "all required prediction columns."
    )

    print(
        "Attempting to reconstruct visualization data "
        "from aligned model outputs..."
    )



    if (
        "final_lstm_aligned_output" in globals()
        and
        "final_transformer_aligned_output" in globals()
    ):

        lstm_viz = final_lstm_aligned_output.copy()

        transformer_viz = final_transformer_aligned_output.copy()


        # Normalize column names

        lstm_viz.columns = [
            str(c).strip()
            for c in lstm_viz.columns
        ]

        transformer_viz.columns = [
            str(c).strip()
            for c in transformer_viz.columns
        ]


        # Identify columns

        actual_lstm_col = find_column(
            lstm_viz,
            [
                "Actual_Return",
                "Actual",
                "actual"
            ]
        )

        lstm_prediction_col = find_column(
            lstm_viz,
            [
                "LSTM",
                "Prediction",
                "Predicted_Return"
            ]
        )

        actual_transformer_col = find_column(
            transformer_viz,
            [
                "Actual_Return",
                "Actual",
                "actual"
            ]
        )

        transformer_prediction_col = find_column(
            transformer_viz,
            [
                "Transformer",
                "Prediction",
                "Predicted_Return"
            ]
        )


        # Merge using date if available

        if "Date" in lstm_viz.columns:

            viz_df = pd.DataFrame({

                "Date": pd.to_datetime(
                    lstm_viz["Date"]
                ),

                "Actual_Return":
                    lstm_viz[
                        actual_lstm_col
                    ].values,

                "LSTM":
                    lstm_viz[
                        lstm_prediction_col
                    ].values,

                "Transformer":
                    transformer_viz[
                        transformer_prediction_col
                    ].values

            })

        else:

            viz_df = pd.DataFrame({

                "Actual_Return":
                    lstm_viz[
                        actual_lstm_col
                    ].values,

                "LSTM":
                    lstm_viz[
                        lstm_prediction_col
                    ].values,

                "Transformer":
                    transformer_viz[
                        transformer_prediction_col
                    ].values

            })


        actual_col = "Actual_Return"
        lstm_col = "LSTM"
        transformer_col = "Transformer"


# ============================================================
# 06.8.3 -- FINAL VALIDATION
# ============================================================

required_columns = [
    actual_col,
    lstm_col,
    transformer_col
]


if any(
    col is None
    for col in required_columns
):

    print("\nAvailable columns:")
    print(viz_df.columns.tolist())

    raise ValueError(
        "Could not identify Actual/LSTM/Transformer "
        "columns automatically."
    )


# Remove invalid observations

viz_df = viz_df[
    np.isfinite(
        viz_df[actual_col]
    )
    &
    np.isfinite(
        viz_df[lstm_col]
    )
    &
    np.isfinite(
        viz_df[transformer_col]
    )
].copy()


print(
    f"\nVisualization observations: "
    f"{len(viz_df)}"
)


# ============================================================
# 06.8.4 -- CREATE ERROR SERIES
# ============================================================

viz_df["LSTM_Error"] = (

    viz_df[actual_col]
    -
    viz_df[lstm_col]
)


viz_df["Transformer_Error"] = (

    viz_df[actual_col]
    -
    viz_df[transformer_col]
)


viz_df["LSTM_Absolute_Error"] = (

    np.abs(
        viz_df["LSTM_Error"]
    )
)


viz_df["Transformer_Absolute_Error"] = (

    np.abs(
        viz_df["Transformer_Error"]
    )
)


# ============================================================
# 06.8.5 -- FIGURE 1
# ACTUAL VS MODEL PREDICTIONS
# ============================================================

plt.figure(
    figsize=(15, 6)
)

plt.plot(
    viz_df[actual_col].values,
    label="Actual Return",
    linewidth=1.2
)

plt.plot(
    viz_df[lstm_col].values,
    label="Final Stacked LSTM",
    linewidth=1.0
)

plt.plot(
    viz_df[transformer_col].values,
    label="Final Transformer",
    linewidth=1.0
)

plt.title(
    "SPY Returns -- Actual vs LSTM vs Transformer"
)

plt.xlabel(
    "Test Observation"
)

plt.ylabel(
    "Return"
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()

plt.savefig(
    "06_8_actual_vs_deep_learning_predictions.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 06.8.6 -- FIGURE 2
# ABSOLUTE ERROR COMPARISON
# ============================================================

plt.figure(
    figsize=(15, 6)
)

plt.plot(
    viz_df["LSTM_Absolute_Error"].values,
    label="LSTM Absolute Error",
    linewidth=1.0
)

plt.plot(
    viz_df["Transformer_Absolute_Error"].values,
    label="Transformer Absolute Error",
    linewidth=1.0
)

plt.title(
    "Daily Absolute Forecast Error -- LSTM vs Transformer"
)

plt.xlabel(
    "Test Observation"
)

plt.ylabel(
    "Absolute Error"
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()

plt.savefig(
    "06_8_absolute_error_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 06.8.7 -- FIGURE 3
# ROLLING MAE
# ============================================================

rolling_window = 30


viz_df["LSTM_Rolling_MAE"] = (

    viz_df[
        "LSTM_Absolute_Error"
    ]
    .rolling(
        rolling_window
    )
    .mean()
)


viz_df["Transformer_Rolling_MAE"] = (

    viz_df[
        "Transformer_Absolute_Error"
    ]
    .rolling(
        rolling_window
    )
    .mean()
)


plt.figure(
    figsize=(15, 6)
)

plt.plot(
    viz_df[
        "LSTM_Rolling_MAE"
    ].values,
    label="LSTM 30-Day Rolling MAE",
    linewidth=1.2
)

plt.plot(
    viz_df[
        "Transformer_Rolling_MAE"
    ].values,
    label="Transformer 30-Day Rolling MAE",
    linewidth=1.2
)

plt.title(
    "30-Day Rolling Forecast Error"
)

plt.xlabel(
    "Test Observation"
)

plt.ylabel(
    "Rolling MAE"
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()

plt.savefig(
    "06_8_rolling_mae_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 06.8.8 -- FIGURE 4
# PREDICTION VOLATILITY
# ============================================================

actual_std = np.std(
    viz_df[actual_col],
    ddof=1
)

lstm_std = np.std(
    viz_df[lstm_col],
    ddof=1
)

transformer_std = np.std(
    viz_df[transformer_col],
    ddof=1
)


volatility_df = pd.DataFrame({

    "Model": [
        "Actual",
        "Final Stacked LSTM",
        "Final Transformer"
    ],

    "Prediction_Std": [
        actual_std,
        lstm_std,
        transformer_std
    ]

})


plt.figure(
    figsize=(9, 6)
)

plt.bar(
    volatility_df["Model"],
    volatility_df["Prediction_Std"]
)

plt.title(
    "Return Volatility -- Actual vs Deep-Learning Predictions"
)

plt.xlabel(
    "Series"
)

plt.ylabel(
    "Standard Deviation"
)

plt.xticks(
    rotation=15
)

plt.tight_layout()

plt.savefig(
    "06_8_prediction_volatility_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 06.8.9 -- FIGURE 5
# DIRECTIONAL ACCURACY
# ============================================================

actual_direction = (

    np.sign(
        viz_df[actual_col]
    )
)


lstm_direction = (

    np.sign(
        viz_df[lstm_col]
    )
)


transformer_direction = (

    np.sign(
        viz_df[transformer_col]
    )
)


lstm_directional_accuracy = (

    actual_direction
    ==
    lstm_direction
).mean()


transformer_directional_accuracy = (

    actual_direction
    ==
    transformer_direction
).mean()


directional_df = pd.DataFrame({

    "Model": [
        "Random Benchmark",
        "Final Stacked LSTM",
        "Final Transformer"
    ],

    "Directional_Accuracy": [
        0.50,
        lstm_directional_accuracy,
        transformer_directional_accuracy
    ]

})


plt.figure(
    figsize=(9, 6)
)

plt.bar(
    directional_df["Model"],
    directional_df[
        "Directional_Accuracy"
    ]
)

plt.axhline(
    0.50,
    linestyle="--",
    linewidth=1
)

plt.title(
    "Directional Accuracy -- Deep-Learning Models"
)

plt.xlabel(
    "Model"
)

plt.ylabel(
    "Directional Accuracy"
)

plt.ylim(
    0,
    1
)

plt.xticks(
    rotation=15
)

plt.tight_layout()

plt.savefig(
    "06_8_directional_accuracy_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 06.8.10 -- FIGURE 6
# CUMULATIVE ABSOLUTE ERROR
# ============================================================

viz_df["LSTM_Cumulative_Absolute_Error"] = (

    viz_df[
        "LSTM_Absolute_Error"
    ]
    .cumsum()
)


viz_df["Transformer_Cumulative_Absolute_Error"] = (

    viz_df[
        "Transformer_Absolute_Error"
    ]
    .cumsum()
)


plt.figure(
    figsize=(15, 6)
)

plt.plot(
    viz_df[
        "LSTM_Cumulative_Absolute_Error"
    ].values,
    label="LSTM",
    linewidth=1.2
)

plt.plot(
    viz_df[
        "Transformer_Cumulative_Absolute_Error"
    ].values,
    label="Transformer",
    linewidth=1.2
)

plt.title(
    "Cumulative Absolute Forecast Error"
)

plt.xlabel(
    "Test Observation"
)

plt.ylabel(
    "Cumulative Absolute Error"
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()

plt.savefig(
    "06_8_cumulative_error_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 06.8.11 -- VISUALIZATION SUMMARY
# ============================================================

print("\n")
print("=" * 80)
print("06.8 -- VISUALIZATION SUMMARY")
print("=" * 80)


print(
    f"Actual return standard deviation: "
    f"{actual_std:.8f}"
)


print(
    f"LSTM prediction standard deviation: "
    f"{lstm_std:.8f}"
)


print(
    f"Transformer prediction standard deviation: "
    f"{transformer_std:.8f}"
)


print(
    f"LSTM prediction/std ratio: "
    f"{lstm_std / actual_std:.6f}"
)


print(
    f"Transformer prediction/std ratio: "
    f"{transformer_std / actual_std:.6f}"
)


print(
    f"LSTM directional accuracy: "
    f"{lstm_directional_accuracy:.2%}"
)


print(
    f"Transformer directional accuracy: "
    f"{transformer_directional_accuracy:.2%}"
)


print("\nSaved figures:")

print(
    "06_8_actual_vs_deep_learning_predictions.png"
)

print(
    "06_8_absolute_error_comparison.png"
)

print(
    "06_8_rolling_mae_comparison.png"
)

print(
    "06_8_prediction_volatility_comparison.png"
)

print(
    "06_8_directional_accuracy_comparison.png"
)

print(
    "06_8_cumulative_error_comparison.png"
)


# ============================================================
# 06.8.12 -- SAVE VISUALIZATION DATA
# ============================================================

visualization_data = viz_df.copy()

visualization_data.to_csv(
    "final_deep_learning_visualization_data.csv",
    index=False
)


volatility_df.to_csv(
    "deep_learning_prediction_volatility.csv",
    index=False
)


directional_df.to_csv(
    "deep_learning_directional_accuracy.csv",
    index=False
)


print(
    "\nSaved:"
)

print(
    "final_deep_learning_visualization_data.csv"
)

print(
    "deep_learning_prediction_volatility.csv"
)

print(
    "deep_learning_directional_accuracy.csv"
)


# ============================================================
# 06.8 COMPLETE
# ============================================================

print("\n")
print("=" * 80)
print("06.8 COMPLETE")
print("=" * 80)
