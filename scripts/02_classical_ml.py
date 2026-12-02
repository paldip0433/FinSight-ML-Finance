"""FinSight experiment: 02_classical_ml.
Exported from the executed research notebook.
Requires the original sequential experiment context.
"""


# Notebook cell 5
# ============================================================
# FinSight -- 02.1
# CLASSICAL ML & XGBOOST
# PROBLEM DEFINITION & BASELINES
#
# SAME NOTEBOOK
#
# Uses variables already created in 01.9:
#
# X_train
# X_validation
# X_test
#
# y_train_regression
# y_validation_regression
# y_test_regression
#
# y_train_classification
# y_validation_classification
# y_test_classification
#
# feature_columns
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


print("=" * 80)
print("02 -- CLASSICAL ML & XGBOOST")
print("=" * 80)

print("\nExisting training data:")
print("X_train:", X_train.shape)
print("X_validation:", X_validation.shape)
print("X_test:", X_test.shape)

print("\nRegression targets:")
print("y_train:", y_train_regression.shape)
print("y_validation:", y_validation_regression.shape)
print("y_test:", y_test_regression.shape)

print("\nClassification targets:")
print("y_train:", y_train_classification.shape)
print("y_validation:", y_validation_classification.shape)
print("y_test:", y_test_classification.shape)

print("\nNumber of features:")
print(len(feature_columns))


# Notebook cell 6
# ============================================================
# 02.1.1 -- CHRONOLOGICAL SPLIT VALIDATION
# ============================================================

print("=" * 80)
print("CHRONOLOGICAL DATA SPLIT CHECK")
print("=" * 80)


train_start = X_train.index.min()
train_end = X_train.index.max()

validation_start = X_validation.index.min()
validation_end = X_validation.index.max()

test_start = X_test.index.min()
test_end = X_test.index.max()


print("\nTrain:")
print(train_start, "-->", train_end)

print("\nValidation:")
print(validation_start, "-->", validation_end)

print("\nTest:")
print(test_start, "-->", test_end)


chronological_check = (

    train_end
    <
    validation_start
    <
    test_start

)


if chronological_check:

    print(
        "\n Chronological ordering verified."
    )

else:

    raise ValueError(
        "Chronological ordering is incorrect."
    )


# Notebook cell 7
# ============================================================
# 02.1.2 -- BASELINE 1
# ZERO-RETURN PREDICTION
# ============================================================

baseline_zero_prediction = np.zeros(
    len(y_test_regression)
)


baseline_zero_mae = mean_absolute_error(
    y_test_regression,
    baseline_zero_prediction
)


baseline_zero_rmse = np.sqrt(
    mean_squared_error(
        y_test_regression,
        baseline_zero_prediction
    )
)


baseline_zero_r2 = r2_score(
    y_test_regression,
    baseline_zero_prediction
)


print("=" * 80)
print("BASELINE 1 -- ZERO RETURN")
print("=" * 80)

print(
    f"\nMAE  : {baseline_zero_mae:.8f}"
)

print(
    f"RMSE : {baseline_zero_rmse:.8f}"
)

print(
    f"R²   : {baseline_zero_r2:.8f}"
)


# Notebook cell 8
# ============================================================
# 02.1.3 -- BASELINE 2
# HISTORICAL TRAINING MEAN
# ============================================================

training_mean_return = (
    y_train_regression.mean()
)


baseline_mean_prediction = np.full(
    len(y_test_regression),
    training_mean_return
)


baseline_mean_mae = mean_absolute_error(
    y_test_regression,
    baseline_mean_prediction
)


baseline_mean_rmse = np.sqrt(
    mean_squared_error(
        y_test_regression,
        baseline_mean_prediction
    )
)


baseline_mean_r2 = r2_score(
    y_test_regression,
    baseline_mean_prediction
)


print("=" * 80)
print("BASELINE 2 -- TRAINING MEAN")
print("=" * 80)

print(
    f"\nTraining mean return: "
    f"{training_mean_return:.8f}"
)

print(
    f"\nMAE  : {baseline_mean_mae:.8f}"
)

print(
    f"RMSE : {baseline_mean_rmse:.8f}"
)

print(
    f"R²   : {baseline_mean_r2:.8f}"
)


# Notebook cell 9
# ============================================================
# 02.1.4 -- CLASSIFICATION BASELINE
# MAJORITY CLASS
# ============================================================

majority_class = (
    y_train_classification
    .value_counts()
    .idxmax()
)


baseline_direction_prediction = np.full(
    len(y_test_classification),
    majority_class
)


baseline_accuracy = accuracy_score(
    y_test_classification,
    baseline_direction_prediction
)


baseline_precision = precision_score(
    y_test_classification,
    baseline_direction_prediction,
    zero_division=0
)


baseline_recall = recall_score(
    y_test_classification,
    baseline_direction_prediction,
    zero_division=0
)


baseline_f1 = f1_score(
    y_test_classification,
    baseline_direction_prediction,
    zero_division=0
)


print("=" * 80)
print("CLASSIFICATION BASELINE -- MAJORITY CLASS")
print("=" * 80)

print(
    f"\nMajority class: {majority_class}"
)

print(
    f"\nAccuracy : {baseline_accuracy:.4f}"
)

print(
    f"Precision: {baseline_precision:.4f}"
)

print(
    f"Recall   : {baseline_recall:.4f}"
)

print(
    f"F1 Score : {baseline_f1:.4f}"
)


# Notebook cell 10
# ============================================================
# 02.1.5 -- BASELINE REGRESSION COMPARISON
# ============================================================

baseline_regression_results = pd.DataFrame({

    "Model": [
        "Zero Return",
        "Training Mean"
    ],

    "MAE": [
        baseline_zero_mae,
        baseline_mean_mae
    ],

    "RMSE": [
        baseline_zero_rmse,
        baseline_mean_rmse
    ],

    "R2": [
        baseline_zero_r2,
        baseline_mean_r2
    ]
})


print(
    baseline_regression_results
    .round(8)
    .to_string(index=False)
)


# Notebook cell 11
# ============================================================
# 02.1.6 -- BASELINE CLASSIFICATION RESULTS
# ============================================================

baseline_classification_results = pd.DataFrame({

    "Model": [
        "Majority Class"
    ],

    "Accuracy": [
        baseline_accuracy
    ],

    "Precision": [
        baseline_precision
    ],

    "Recall": [
        baseline_recall
    ],

    "F1": [
        baseline_f1
    ]
})


print(
    baseline_classification_results
    .round(4)
    .to_string(index=False)
)


# Notebook cell 12
# ============================================================
# 02.1.7 -- SECTION 02 OUTPUT DIRECTORY
# ============================================================

FIGURE_02_DIR = (
    FIGURE_DIR.parent /
    "02 -- Classical ML & XGBoost" /
    "figures"
)

RESULTS_02_DIR = (
    FIGURE_DIR.parent /
    "02 -- Classical ML & XGBoost" /
    "results"
)


FIGURE_02_DIR.mkdir(
    parents=True,
    exist_ok=True
)


RESULTS_02_DIR.mkdir(
    parents=True,
    exist_ok=True
)


baseline_regression_results.to_csv(
    RESULTS_02_DIR /
    "02_1_regression_baselines.csv",
    index=False
)


baseline_classification_results.to_csv(
    RESULTS_02_DIR /
    "02_1_classification_baseline.csv",
    index=False
)


print(
    "\n Baseline results saved."
)


# Notebook cell 13
# ============================================================
# 02.1.8 -- TARGET DISTRIBUTION
# ============================================================

plt.figure(
    figsize=(11, 6)
)


plt.hist(
    y_train_regression,
    bins=80,
    alpha=0.75
)


plt.axvline(
    0,
    linestyle="--",
    linewidth=1.5
)


plt.title(
    "Training Distribution of Next-Day SPY Log Returns"
)


plt.xlabel(
    "Next-Day SPY Log Return"
)


plt.ylabel(
    "Frequency"
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_1_training_target_distribution.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 14
# ============================================================
# 02.1.9 -- CLASS DISTRIBUTION
# ============================================================

class_distribution = (
    y_train_classification
    .value_counts()
    .sort_index()
)


print("=" * 80)
print("TRAINING CLASS DISTRIBUTION")
print("=" * 80)


print(
    class_distribution
)


print("\nPercentages:")


print(
    (
        class_distribution
        /
        class_distribution.sum()
        *
        100
    )
    .round(2)
)


# Notebook cell 15
# ============================================================
# 02.1.10 -- BASELINE SUMMARY
# ============================================================

print("\n")
print("=" * 80)
print("02.1 COMPLETE -- BASELINE SUMMARY")
print("=" * 80)


print("\nRegression:")

print(
    baseline_regression_results
    .round(8)
    .to_string(index=False)
)


print("\nClassification:")

print(
    baseline_classification_results
    .round(4)
    .to_string(index=False)
)


print("\nNext models:")

print(
    """
1. Linear Regression
2. Logistic Regression
3. Random Forest
4. XGBoost Regression
5. XGBoost Classification
"""
)


# Notebook cell 16
# ============================================================
# FinSight -- 02.2
# LINEAR REGRESSION
# ============================================================

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from scipy import stats
from statsmodels.tsa.stattools import acf


print("=" * 80)
print("02.2 -- LINEAR REGRESSION")
print("=" * 80)


# Notebook cell 17
# ============================================================
# 02.2.2 -- INPUT DATA CHECK
# ============================================================

print("X_train:")
print(X_train.shape)

print("\nX_validation:")
print(X_validation.shape)

print("\nX_test:")
print(X_test.shape)

print("\ny_train:")
print(y_train_regression.shape)

print("\ny_validation:")
print(y_validation_regression.shape)

print("\ny_test:")
print(y_test_regression.shape)


# Check missing values

print("\nMissing values in X_train:")
print(X_train.isna().sum().sum())

print("\nMissing values in X_validation:")
print(X_validation.isna().sum().sum())

print("\nMissing values in X_test:")
print(X_test.isna().sum().sum())


# Notebook cell 18
# ============================================================
# 02.2.3 -- STANDARDIZE FEATURES
# ============================================================

scaler_linear = StandardScaler()


X_train_scaled = (
    scaler_linear
    .fit_transform(X_train)
)


X_validation_scaled = (
    scaler_linear
    .transform(X_validation)
)


X_test_scaled = (
    scaler_linear
    .transform(X_test)
)


print(" Feature scaling completed.")

print("\nScaled training shape:")
print(X_train_scaled.shape)

print("\nScaled validation shape:")
print(X_validation_scaled.shape)

print("\nScaled test shape:")
print(X_test_scaled.shape)


# Notebook cell 19
# ============================================================
# 02.2.4 -- TRAIN LINEAR REGRESSION
# ============================================================

linear_regression = LinearRegression()


linear_regression.fit(
    X_train_scaled,
    y_train_regression
)


print(" Linear Regression trained.")


print("\nIntercept:")
print(
    linear_regression.intercept_
)


print("\nNumber of coefficients:")
print(
    len(linear_regression.coef_)
)


# Notebook cell 20
# ============================================================
# 02.2.5 -- GENERATE PREDICTIONS
# ============================================================

linear_train_pred = (
    linear_regression
    .predict(
        X_train_scaled
    )
)


linear_validation_pred = (
    linear_regression
    .predict(
        X_validation_scaled
    )
)


linear_test_pred = (
    linear_regression
    .predict(
        X_test_scaled
    )
)


print(" Predictions generated.")


# Notebook cell 21
# ============================================================
# 02.2.6 -- REGRESSION METRIC FUNCTION
# ============================================================

def calculate_regression_metrics(
    actual,
    predicted
):

    mae = mean_absolute_error(
        actual,
        predicted
    )


    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )


    r2 = r2_score(
        actual,
        predicted
    )


    correlation = np.corrcoef(
        actual,
        predicted
    )[0, 1]


    return {

        "MAE":
            mae,

        "RMSE":
            rmse,

        "R2":
            r2,

        "Actual_Predicted_Correlation":
            correlation
    }


# Notebook cell 22
# ============================================================
# 02.2.7 -- LINEAR REGRESSION PERFORMANCE
# ============================================================

linear_train_metrics = (
    calculate_regression_metrics(
        y_train_regression,
        linear_train_pred
    )
)


linear_validation_metrics = (
    calculate_regression_metrics(
        y_validation_regression,
        linear_validation_pred
    )
)


linear_test_metrics = (
    calculate_regression_metrics(
        y_test_regression,
        linear_test_pred
    )
)


linear_metrics_table = pd.DataFrame({

    "Dataset": [
        "Train",
        "Validation",
        "Test"
    ],

    "MAE": [
        linear_train_metrics["MAE"],
        linear_validation_metrics["MAE"],
        linear_test_metrics["MAE"]
    ],

    "RMSE": [
        linear_train_metrics["RMSE"],
        linear_validation_metrics["RMSE"],
        linear_test_metrics["RMSE"]
    ],

    "R2": [
        linear_train_metrics["R2"],
        linear_validation_metrics["R2"],
        linear_test_metrics["R2"]
    ],

    "Actual_Predicted_Correlation": [
        linear_train_metrics[
            "Actual_Predicted_Correlation"
        ],

        linear_validation_metrics[
            "Actual_Predicted_Correlation"
        ],

        linear_test_metrics[
            "Actual_Predicted_Correlation"
        ]
    ]
})


print(
    linear_metrics_table
    .round(8)
    .to_string(index=False)
)


# Notebook cell 23
# ============================================================
# 02.2.8 -- BASELINE VS LINEAR REGRESSION
# ============================================================

linear_vs_baseline = pd.DataFrame({

    "Model": [

        "Zero Return",
        "Training Mean",
        "Linear Regression"
    ],

    "MAE": [

        baseline_zero_mae,
        baseline_mean_mae,
        linear_test_metrics["MAE"]
    ],

    "RMSE": [

        baseline_zero_rmse,
        baseline_mean_rmse,
        linear_test_metrics["RMSE"]
    ],

    "R2": [

        baseline_zero_r2,
        baseline_mean_r2,
        linear_test_metrics["R2"]
    ],

    "Actual_Predicted_Correlation": [

        np.nan,
        np.nan,
        linear_test_metrics[
            "Actual_Predicted_Correlation"
        ]
    ]
})


print(
    linear_vs_baseline
    .round(8)
    .to_string(index=False)
)


# Notebook cell 24
# ============================================================
# 02.2.9 -- ACTUAL VS PREDICTED
# ============================================================

plt.figure(
    figsize=(11, 7)
)


plt.scatter(
    y_test_regression,
    linear_test_pred,
    alpha=0.35
)


# 45-degree reference line

min_value = min(
    y_test_regression.min(),
    linear_test_pred.min()
)


max_value = max(
    y_test_regression.max(),
    linear_test_pred.max()
)


plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--",
    linewidth=1.5
)


plt.xlabel(
    "Actual Next-Day SPY Log Return"
)


plt.ylabel(
    "Predicted Next-Day SPY Log Return"
)


plt.title(
    "Linear Regression -- Actual vs Predicted Returns"
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_2_linear_actual_vs_predicted.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 25
# ============================================================
# 02.2.10 -- ACTUAL VS PREDICTED THROUGH TIME
# ============================================================

plt.figure(
    figsize=(14, 7)
)


plt.plot(
    y_test_regression.index,
    y_test_regression.values,
    label="Actual",
    alpha=0.75
)


plt.plot(
    y_test_regression.index,
    linear_test_pred,
    label="Predicted",
    alpha=0.75
)


plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)


plt.title(
    "Linear Regression -- Actual vs Predicted Next-Day SPY Returns"
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "Log Return"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_2_linear_predictions_through_time.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 26
# ============================================================
# 02.2.11 -- RESIDUALS
# ============================================================

linear_test_residuals = (
    y_test_regression
    -
    linear_test_pred
)


print("=" * 80)
print("LINEAR REGRESSION RESIDUALS")
print("=" * 80)


print("\nResidual mean:")
print(
    linear_test_residuals.mean()
)


print("\nResidual standard deviation:")
print(
    linear_test_residuals.std()
)


print("\nResidual minimum:")
print(
    linear_test_residuals.min()
)


print("\nResidual maximum:")
print(
    linear_test_residuals.max()
)


# Notebook cell 27
# ============================================================
# 02.2.12 -- RESIDUAL DISTRIBUTION
# ============================================================

plt.figure(
    figsize=(11, 6)
)


plt.hist(
    linear_test_residuals,
    bins=80,
    density=True,
    alpha=0.75
)


plt.axvline(
    linear_test_residuals.mean(),
    linestyle="--",
    linewidth=1.5,
    label=(
        f"Mean = "
        f"{linear_test_residuals.mean():.6f}"
    )
)


plt.title(
    "Linear Regression -- Test Residual Distribution"
)


plt.xlabel(
    "Residual"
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
    FIGURE_02_DIR /
    "02_2_linear_residual_distribution.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 28
# ============================================================
# 02.2.13 -- RESIDUAL Q-Q PLOT
# ============================================================

plt.figure(
    figsize=(7, 7)
)


stats.probplot(
    linear_test_residuals,
    dist="norm",
    plot=plt
)


plt.title(
    "Linear Regression -- Residual Normal Q-Q Plot"
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_2_linear_residual_QQ_plot.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 29
# ============================================================
# 02.2.14 -- RESIDUALS THROUGH TIME
# ============================================================

plt.figure(
    figsize=(14, 6)
)


plt.plot(
    y_test_regression.index,
    linear_test_residuals
)


plt.axhline(
    0,
    linestyle="--",
    linewidth=1.5
)


plt.title(
    "Linear Regression -- Test Residuals Through Time"
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "Residual"
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_2_linear_residuals_through_time.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 30
# ============================================================
# 02.2.15 -- RESIDUAL AUTOCORRELATION
# ============================================================

residual_acf = acf(
    linear_test_residuals,
    nlags=40,
    fft=True
)


residual_acf_table = pd.DataFrame({

    "Lag":
        range(len(residual_acf)),

    "Residual_ACF":
        residual_acf
})


residual_acf_table.to_csv(
    RESULTS_02_DIR /
    "02_2_linear_residual_autocorrelation.csv",
    index=False
)


plt.figure(
    figsize=(11, 6)
)


plt.stem(
    range(len(residual_acf)),
    residual_acf
)


plt.axhline(
    0,
    linewidth=1
)


plt.title(
    "Linear Regression -- Residual Autocorrelation"
)


plt.xlabel(
    "Lag"
)


plt.ylabel(
    "Autocorrelation"
)


plt.grid(
    axis="y",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_2_linear_residual_autocorrelation.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 31
# ============================================================
# 02.2.16 -- SQUARED RESIDUAL AUTOCORRELATION
# ============================================================

squared_residuals = (
    linear_test_residuals
    ** 2
)


squared_residual_acf = acf(
    squared_residuals,
    nlags=40,
    fft=True
)


squared_residual_acf_table = pd.DataFrame({

    "Lag":
        range(
            len(
                squared_residual_acf
            )
        ),

    "Squared_Residual_ACF":
        squared_residual_acf
})


squared_residual_acf_table.to_csv(
    RESULTS_02_DIR /
    "02_2_squared_residual_autocorrelation.csv",
    index=False
)


plt.figure(
    figsize=(11, 6)
)


plt.stem(
    range(
        len(
            squared_residual_acf
        )
    ),
    squared_residual_acf
)


plt.axhline(
    0,
    linewidth=1
)


plt.title(
    "Linear Regression -- Squared Residual Autocorrelation"
)


plt.xlabel(
    "Lag"
)


plt.ylabel(
    "Autocorrelation"
)


plt.grid(
    axis="y",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_2_squared_residual_autocorrelation.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 32
# ============================================================
# 02.2.17 -- MODEL COEFFICIENTS
# ============================================================

linear_coefficients = pd.DataFrame({

    "Feature":
        feature_columns,

    "Coefficient":
        linear_regression.coef_

})


linear_coefficients["Absolute_Coefficient"] = (
    linear_coefficients["Coefficient"]
    .abs()
)


linear_coefficients = (
    linear_coefficients
    .sort_values(
        "Absolute_Coefficient",
        ascending=False
    )
)


linear_coefficients.to_csv(
    RESULTS_02_DIR /
    "02_2_linear_regression_coefficients.csv",
    index=False
)


print("=" * 80)
print("TOP LINEAR REGRESSION COEFFICIENTS")
print("=" * 80)


print(
    linear_coefficients
    .head(20)
    .round(8)
    .to_string(index=False)
)


# Notebook cell 33
# ============================================================
# 02.2.18 -- TOP COEFFICIENTS
# ============================================================

top_coefficients = (
    linear_coefficients
    .head(20)
    .sort_values(
        "Coefficient"
    )
)


plt.figure(
    figsize=(11, 8)
)


plt.barh(
    range(
        len(top_coefficients)
    ),
    top_coefficients["Coefficient"]
)


plt.yticks(
    range(
        len(top_coefficients)
    ),
    top_coefficients["Feature"]
)


plt.axvline(
    0,
    linewidth=1
)


plt.title(
    "Top 20 Linear Regression Coefficients"
)


plt.xlabel(
    "Standardized Feature Coefficient"
)


plt.grid(
    axis="x",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_2_linear_regression_coefficients.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 34
# ============================================================
# 02.2.19 -- RESIDUAL DIAGNOSTICS
# ============================================================

residual_skewness = (
    linear_test_residuals
    .skew()
)


residual_kurtosis = (
    linear_test_residuals
    .kurtosis()
)


residual_jb = (
    stats.jarque_bera(
        linear_test_residuals
    )
)


residual_diagnostics = pd.DataFrame({

    "Metric": [

        "Mean",
        "Std Dev",
        "Skewness",
        "Excess Kurtosis",
        "Jarque-Bera",
        "JB p-value"
    ],

    "Value": [

        linear_test_residuals.mean(),

        linear_test_residuals.std(),

        residual_skewness,

        residual_kurtosis,

        residual_jb.statistic,

        residual_jb.pvalue
    ]
})


print(
    residual_diagnostics
    .round(8)
    .to_string(index=False)
)


residual_diagnostics.to_csv(
    RESULTS_02_DIR /
    "02_2_linear_residual_diagnostics.csv",
    index=False
)


# Notebook cell 35
# ============================================================
# 02.2.20 -- SAVE TEST PREDICTIONS
# ============================================================

linear_test_predictions = pd.DataFrame({

    "Actual_SPY_Next_Day_Return":
        y_test_regression.values,

    "Predicted_SPY_Next_Day_Return":
        linear_test_pred,

    "Residual":
        linear_test_residuals.values
}, index=y_test_regression.index)


linear_test_predictions.to_csv(
    RESULTS_02_DIR /
    "02_2_linear_test_predictions.csv"
)


print(
    " Linear regression test predictions saved."
)


# Notebook cell 36
# ============================================================
# 02.2.21 -- FINAL LINEAR REGRESSION SUMMARY
# ============================================================

linear_final_summary = pd.DataFrame({

    "Model": [
        "Linear Regression"
    ],

    "Test_MAE": [
        linear_test_metrics["MAE"]
    ],

    "Test_RMSE": [
        linear_test_metrics["RMSE"]
    ],

    "Test_R2": [
        linear_test_metrics["R2"]
    ],

    "Actual_Predicted_Correlation": [
        linear_test_metrics[
            "Actual_Predicted_Correlation"
        ]
    ],

    "Residual_Skewness": [
        residual_skewness
    ],

    "Residual_Excess_Kurtosis": [
        residual_kurtosis
    ],

    "Residual_JB_p_value": [
        residual_jb.pvalue
    ]
})


print("=" * 80)
print("02.2 -- FINAL LINEAR REGRESSION RESULTS")
print("=" * 80)


print(
    linear_final_summary
    .round(8)
    .to_string(index=False)
)


linear_final_summary.to_csv(
    RESULTS_02_DIR /
    "02_2_linear_regression_summary.csv",
    index=False
)


print("\n 02.2 COMPLETE")


# Notebook cell 37
# ============================================================
# FinSight -- 02.3
# LOGISTIC REGRESSION
# ============================================================

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    log_loss,
    brier_score_loss
)

from sklearn.calibration import calibration_curve


print("=" * 80)
print("02.3 -- LOGISTIC REGRESSION")
print("=" * 80)


# Notebook cell 38
# ============================================================
# 02.3.2 -- INPUT DATA CHECK
# ============================================================

print("X_train:")
print(X_train.shape)

print("\nX_validation:")
print(X_validation.shape)

print("\nX_test:")
print(X_test.shape)

print("\ny_train_classification:")
print(y_train_classification.shape)

print("\ny_validation_classification:")
print(y_validation_classification.shape)

print("\ny_test_classification:")
print(y_test_classification.shape)


print("\nClass distribution -- training:")

print(
    y_train_classification
    .value_counts()
    .sort_index()
)


print("\nClass distribution -- validation:")

print(
    y_validation_classification
    .value_counts()
    .sort_index()
)


print("\nClass distribution -- test:")

print(
    y_test_classification
    .value_counts()
    .sort_index()
)


# Notebook cell 39
# ============================================================
# 02.3.3 -- STANDARDIZE FEATURES
# ============================================================

scaler_logistic = StandardScaler()


X_train_logistic = (
    scaler_logistic
    .fit_transform(X_train)
)


X_validation_logistic = (
    scaler_logistic
    .transform(X_validation)
)


X_test_logistic = (
    scaler_logistic
    .transform(X_test)
)


print(" Logistic Regression feature scaling completed.")

print("\nTraining:")
print(X_train_logistic.shape)

print("\nValidation:")
print(X_validation_logistic.shape)

print("\nTest:")
print(X_test_logistic.shape)


# Notebook cell 40
# ============================================================
# 02.3.4 -- TRAIN LOGISTIC REGRESSION
# ============================================================

logistic_model = LogisticRegression(
    max_iter=2000,
    random_state=42
)


logistic_model.fit(
    X_train_logistic,
    y_train_classification
)


print(" Logistic Regression trained.")


print("\nIntercept:")
print(
    logistic_model.intercept_[0]
)


print("\nNumber of coefficients:")
print(
    len(logistic_model.coef_[0])
)


# Notebook cell 41
# ============================================================
# 02.3.5 -- PREDICT PROBABILITIES
# ============================================================

logistic_train_probability = (
    logistic_model
    .predict_proba(
        X_train_logistic
    )[:, 1]
)


logistic_validation_probability = (
    logistic_model
    .predict_proba(
        X_validation_logistic
    )[:, 1]
)


logistic_test_probability = (
    logistic_model
    .predict_proba(
        X_test_logistic
    )[:, 1]
)


print(" Probability predictions generated.")


print("\nFirst 10 test probabilities:")

print(
    logistic_test_probability[:10]
)


# Notebook cell 42
# ============================================================
# 02.3.6 -- CLASS PREDICTIONS
# ============================================================

logistic_train_prediction = (
    logistic_train_probability
    >= 0.50
).astype(int)


logistic_validation_prediction = (
    logistic_validation_probability
    >= 0.50
).astype(int)


logistic_test_prediction = (
    logistic_test_probability
    >= 0.50
).astype(int)


print(" Classification predictions generated.")


# Notebook cell 43
# ============================================================
# 02.3.7 -- CLASSIFICATION METRIC FUNCTION
# ============================================================

def calculate_classification_metrics(
    actual,
    predicted,
    probabilities
):

    accuracy = accuracy_score(
        actual,
        predicted
    )


    precision = precision_score(
        actual,
        predicted,
        zero_division=0
    )


    recall = recall_score(
        actual,
        predicted,
        zero_division=0
    )


    f1 = f1_score(
        actual,
        predicted,
        zero_division=0
    )


    roc_auc = roc_auc_score(
        actual,
        probabilities
    )


    average_precision = (
        average_precision_score(
            actual,
            probabilities
        )
    )


    logloss = log_loss(
        actual,
        probabilities
    )


    brier = brier_score_loss(
        actual,
        probabilities
    )


    return {

        "Accuracy":
            accuracy,

        "Precision":
            precision,

        "Recall":
            recall,

        "F1":
            f1,

        "ROC_AUC":
            roc_auc,

        "Average_Precision":
            average_precision,

        "Log_Loss":
            logloss,

        "Brier_Score":
            brier
    }


# Notebook cell 44
# ============================================================
# 02.3.8 -- MODEL EVALUATION
# ============================================================

logistic_train_metrics = (
    calculate_classification_metrics(
        y_train_classification,
        logistic_train_prediction,
        logistic_train_probability
    )
)


logistic_validation_metrics = (
    calculate_classification_metrics(
        y_validation_classification,
        logistic_validation_prediction,
        logistic_validation_probability
    )
)


logistic_test_metrics = (
    calculate_classification_metrics(
        y_test_classification,
        logistic_test_prediction,
        logistic_test_probability
    )
)


logistic_metrics_table = pd.DataFrame({

    "Dataset": [
        "Train",
        "Validation",
        "Test"
    ],

    "Accuracy": [
        logistic_train_metrics["Accuracy"],
        logistic_validation_metrics["Accuracy"],
        logistic_test_metrics["Accuracy"]
    ],

    "Precision": [
        logistic_train_metrics["Precision"],
        logistic_validation_metrics["Precision"],
        logistic_test_metrics["Precision"]
    ],

    "Recall": [
        logistic_train_metrics["Recall"],
        logistic_validation_metrics["Recall"],
        logistic_test_metrics["Recall"]
    ],

    "F1": [
        logistic_train_metrics["F1"],
        logistic_validation_metrics["F1"],
        logistic_test_metrics["F1"]
    ],

    "ROC_AUC": [
        logistic_train_metrics["ROC_AUC"],
        logistic_validation_metrics["ROC_AUC"],
        logistic_test_metrics["ROC_AUC"]
    ],

    "Average_Precision": [
        logistic_train_metrics["Average_Precision"],
        logistic_validation_metrics["Average_Precision"],
        logistic_test_metrics["Average_Precision"]
    ],

    "Log_Loss": [
        logistic_train_metrics["Log_Loss"],
        logistic_validation_metrics["Log_Loss"],
        logistic_test_metrics["Log_Loss"]
    ],

    "Brier_Score": [
        logistic_train_metrics["Brier_Score"],
        logistic_validation_metrics["Brier_Score"],
        logistic_test_metrics["Brier_Score"]
    ]
})


print(
    logistic_metrics_table
    .round(6)
    .to_string(index=False)
)


# Notebook cell 45
# ============================================================
# 02.3.9 -- BASELINE VS LOGISTIC REGRESSION
# ============================================================

logistic_vs_baseline = pd.DataFrame({

    "Model": [
        "Majority Class Baseline",
        "Logistic Regression"
    ],

    "Accuracy": [
        baseline_accuracy,
        logistic_test_metrics["Accuracy"]
    ],

    "Precision": [
        baseline_precision,
        logistic_test_metrics["Precision"]
    ],

    "Recall": [
        baseline_recall,
        logistic_test_metrics["Recall"]
    ],

    "F1": [
        baseline_f1,
        logistic_test_metrics["F1"]
    ],

    "ROC_AUC": [
        np.nan,
        logistic_test_metrics["ROC_AUC"]
    ],

    "Log_Loss": [
        np.nan,
        logistic_test_metrics["Log_Loss"]
    ],

    "Brier_Score": [
        np.nan,
        logistic_test_metrics["Brier_Score"]
    ]
})


print("=" * 80)
print("MAJORITY BASELINE VS LOGISTIC REGRESSION")
print("=" * 80)


print(
    logistic_vs_baseline
    .round(6)
    .to_string(index=False)
)


# Notebook cell 46
# ============================================================
# 02.3.10 -- CONFUSION MATRIX
# ============================================================

logistic_confusion_matrix = confusion_matrix(
    y_test_classification,
    logistic_test_prediction
)


print("=" * 80)
print("LOGISTIC REGRESSION -- CONFUSION MATRIX")
print("=" * 80)


print(
    logistic_confusion_matrix
)


tn, fp, fn, tp = (
    logistic_confusion_matrix
    .ravel()
)


print("\nTrue Negatives :", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives :", tp)


# Notebook cell 47
# ============================================================
# 02.3.11 -- CONFUSION MATRIX PLOT
# ============================================================

plt.figure(
    figsize=(7, 6)
)


plt.imshow(
    logistic_confusion_matrix,
    aspect="auto"
)


plt.colorbar()


plt.xticks(
    [0, 1],
    ["Predicted 0", "Predicted 1"]
)


plt.yticks(
    [0, 1],
    ["Actual 0", "Actual 1"]
)


for i in range(2):

    for j in range(2):

        plt.text(
            j,
            i,
            logistic_confusion_matrix[i, j],
            ha="center",
            va="center"
        )


plt.title(
    "Logistic Regression -- Test Confusion Matrix"
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_3_logistic_confusion_matrix.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 48
# ============================================================
# 02.3.12 -- ROC CURVE
# ============================================================

fpr, tpr, roc_thresholds = roc_curve(
    y_test_classification,
    logistic_test_probability
)


plt.figure(
    figsize=(8, 7)
)


plt.plot(
    fpr,
    tpr,
    linewidth=2,
    label=(
        f"Logistic Regression "
        f"(AUC = "
        f"{logistic_test_metrics['ROC_AUC']:.4f})"
    )
)


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1.5,
    label="Random Classifier"
)


plt.xlabel(
    "False Positive Rate"
)


plt.ylabel(
    "True Positive Rate"
)


plt.title(
    "Logistic Regression -- ROC Curve"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_3_logistic_ROC_curve.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 49
# ============================================================
# 02.3.13 -- PRECISION-RECALL CURVE
# ============================================================

precision_values, recall_values, pr_thresholds = (
    precision_recall_curve(
        y_test_classification,
        logistic_test_probability
    )
)


average_precision = (
    average_precision_score(
        y_test_classification,
        logistic_test_probability
    )
)


plt.figure(
    figsize=(8, 7)
)


plt.plot(
    recall_values,
    precision_values,
    linewidth=2,
    label=(
        f"Logistic Regression "
        f"(AP = "
        f"{average_precision:.4f})"
    )
)


plt.xlabel(
    "Recall"
)


plt.ylabel(
    "Precision"
)


plt.title(
    "Logistic Regression -- Precision-Recall Curve"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_3_logistic_precision_recall_curve.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 50
# ============================================================
# 02.3.14 -- PREDICTED PROBABILITY DISTRIBUTION
# ============================================================

plt.figure(
    figsize=(11, 6)
)


plt.hist(
    logistic_test_probability[
        y_test_classification.values == 0
    ],
    bins=30,
    alpha=0.65,
    label="Actual Direction = 0"
)


plt.hist(
    logistic_test_probability[
        y_test_classification.values == 1
    ],
    bins=30,
    alpha=0.65,
    label="Actual Direction = 1"
)


plt.axvline(
    0.50,
    linestyle="--",
    linewidth=1.5,
    label="Classification Threshold = 0.50"
)


plt.xlabel(
    "Predicted P(SPY Next-Day Return > 0)"
)


plt.ylabel(
    "Frequency"
)


plt.title(
    "Logistic Regression -- Predicted Probability Distribution"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_3_logistic_probability_distribution.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 51
# ============================================================
# 02.3.15 -- PREDICTED PROBABILITY THROUGH TIME
# ============================================================

plt.figure(
    figsize=(14, 7)
)


plt.plot(
    y_test_classification.index,
    logistic_test_probability,
    linewidth=1
)


plt.axhline(
    0.50,
    linestyle="--",
    linewidth=1.5,
    label="0.50 Threshold"
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "P(SPY Next-Day Return > 0)"
)


plt.title(
    "Logistic Regression -- Predicted Probability Through Time"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_3_logistic_probability_through_time.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 52
# ============================================================
# 02.3.16 -- LOGISTIC REGRESSION COEFFICIENTS
# ============================================================

logistic_coefficients = pd.DataFrame({

    "Feature":
        feature_columns,

    "Coefficient":
        logistic_model.coef_[0]
})


logistic_coefficients[
    "Absolute_Coefficient"
] = (
    logistic_coefficients[
        "Coefficient"
    ]
    .abs()
)


logistic_coefficients = (
    logistic_coefficients
    .sort_values(
        "Absolute_Coefficient",
        ascending=False
    )
)


logistic_coefficients.to_csv(
    RESULTS_02_DIR /
    "02_3_logistic_coefficients.csv",
    index=False
)


print("=" * 80)
print("TOP LOGISTIC REGRESSION COEFFICIENTS")
print("=" * 80)


print(
    logistic_coefficients
    .head(20)
    .round(8)
    .to_string(index=False)
)


# Notebook cell 53
# ============================================================
# 02.3.17 -- TOP LOGISTIC COEFFICIENTS
# ============================================================

top_logistic_coefficients = (
    logistic_coefficients
    .head(20)
    .sort_values(
        "Coefficient"
    )
)


plt.figure(
    figsize=(11, 8)
)


plt.barh(
    range(
        len(
            top_logistic_coefficients
        )
    ),
    top_logistic_coefficients[
        "Coefficient"
    ]
)


plt.yticks(
    range(
        len(
            top_logistic_coefficients
        )
    ),
    top_logistic_coefficients[
        "Feature"
    ]
)


plt.axvline(
    0,
    linewidth=1
)


plt.xlabel(
    "Standardized Logistic Regression Coefficient"
)


plt.title(
    "Top 20 Logistic Regression Coefficients"
)


plt.grid(
    axis="x",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_3_logistic_coefficients.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 54
# ============================================================
# 02.3.18 -- CALIBRATION CURVE
# ============================================================

prob_true, prob_pred = calibration_curve(
    y_test_classification,
    logistic_test_probability,
    n_bins=10,
    strategy="quantile"
)


plt.figure(
    figsize=(8, 7)
)


plt.plot(
    prob_pred,
    prob_true,
    marker="o",
    linewidth=2,
    label="Logistic Regression"
)


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1.5,
    label="Perfect Calibration"
)


plt.xlabel(
    "Mean Predicted Probability"
)


plt.ylabel(
    "Observed Positive Frequency"
)


plt.title(
    "Logistic Regression -- Calibration Curve"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_3_logistic_calibration_curve.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 55
# ============================================================
# 02.3.19 -- CLASSIFICATION REPORT
# ============================================================

print("=" * 80)
print("LOGISTIC REGRESSION -- TEST CLASSIFICATION REPORT")
print("=" * 80)


print(
    classification_report(
        y_test_classification,
        logistic_test_prediction,
        target_names=[
            "Non-Positive Return",
            "Positive Return"
        ],
        digits=4,
        zero_division=0
    )
)


# Notebook cell 56
# ============================================================
# 02.3.20 -- SAVE TEST PREDICTIONS
# ============================================================

logistic_test_predictions = pd.DataFrame({

    "Actual_Direction":
        y_test_classification.values,

    "Predicted_Probability":
        logistic_test_probability,

    "Predicted_Direction":
        logistic_test_prediction,

    "Actual_Return":
        y_test_regression.values

}, index=y_test_classification.index)


logistic_test_predictions.to_csv(
    RESULTS_02_DIR /
    "02_3_logistic_test_predictions.csv"
)


print(
    " Logistic Regression predictions saved."
)


# Notebook cell 57
# ============================================================
# 02.3.21 -- SAVE LOGISTIC REGRESSION METRICS
# ============================================================

logistic_final_summary = pd.DataFrame({

    "Model": [
        "Logistic Regression"
    ],

    "Test_Accuracy": [
        logistic_test_metrics[
            "Accuracy"
        ]
    ],

    "Test_Precision": [
        logistic_test_metrics[
            "Precision"
        ]
    ],

    "Test_Recall": [
        logistic_test_metrics[
            "Recall"
        ]
    ],

    "Test_F1": [
        logistic_test_metrics[
            "F1"
        ]
    ],

    "Test_ROC_AUC": [
        logistic_test_metrics[
            "ROC_AUC"
        ]
    ],

    "Test_Average_Precision": [
        logistic_test_metrics[
            "Average_Precision"
        ]
    ],

    "Test_Log_Loss": [
        logistic_test_metrics[
            "Log_Loss"
        ]
    ],

    "Test_Brier_Score": [
        logistic_test_metrics[
            "Brier_Score"
        ]
    ]
})


print("=" * 80)
print("02.3 -- FINAL LOGISTIC REGRESSION RESULTS")
print("=" * 80)


print(
    logistic_final_summary
    .round(6)
    .to_string(index=False)
)


logistic_final_summary.to_csv(
    RESULTS_02_DIR /
    "02_3_logistic_regression_summary.csv",
    index=False
)


# Notebook cell 58
# ============================================================
# 02.3.22 -- CURRENT MODEL SUMMARY
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- CLASSICAL ML PROGRESS")
print("=" * 80)


print("\nREGRESSION")

print(
    linear_vs_baseline
    .round(6)
    .to_string(index=False)
)


print("\nCLASSIFICATION")

print(
    logistic_vs_baseline
    .round(6)
    .to_string(index=False)
)


print("\n")
print("Regression target:")
print(
    "Next-day SPY log return"
)


print("\nClassification target:")
print(
    "Next-day SPY direction"
)


print("\n 02.3 COMPLETE")


# Notebook cell 59
# ============================================================
# FinSight -- 02.4
# RANDOM FOREST
# ============================================================

from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)


print("=" * 80)
print("02.4 — RANDOM FOREST")
print("=" * 80)


# Notebook cell 60
# ============================================================
# 02.4.2 -- INPUT DATA CHECK
# ============================================================

print("Training features:")
print(X_train.shape)

print("\nValidation features:")
print(X_validation.shape)

print("\nTest features:")
print(X_test.shape)


print("\nRegression targets:")
print(y_train_regression.shape)
print(y_validation_regression.shape)
print(y_test_regression.shape)


print("\nClassification targets:")
print(y_train_classification.shape)
print(y_validation_classification.shape)
print(y_test_classification.shape)


print("\nMissing values:")

print(
    "Train:",
    X_train.isna().sum().sum()
)

print(
    "Validation:",
    X_validation.isna().sum().sum()
)

print(
    "Test:",
    X_test.isna().sum().sum()
)


# Notebook cell 61
# ============================================================
# 02.4.3 -- RANDOM FOREST REGRESSOR
# ============================================================

rf_regressor = RandomForestRegressor(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=10,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)


rf_regressor.fit(
    X_train,
    y_train_regression
)


print(" Random Forest Regressor trained.")


# Notebook cell 62
# ============================================================
# 02.4.4 -- RANDOM FOREST REGRESSION PREDICTIONS
# ============================================================

rf_train_pred = (
    rf_regressor
    .predict(X_train)
)


rf_validation_pred = (
    rf_regressor
    .predict(X_validation)
)


rf_test_pred = (
    rf_regressor
    .predict(X_test)
)


print(" Regression predictions generated.")


# Notebook cell 63
# ============================================================
# 02.4.5 -- REGRESSION METRICS
# ============================================================

rf_train_metrics = (
    calculate_regression_metrics(
        y_train_regression,
        rf_train_pred
    )
)


rf_validation_metrics = (
    calculate_regression_metrics(
        y_validation_regression,
        rf_validation_pred
    )
)


rf_test_metrics = (
    calculate_regression_metrics(
        y_test_regression,
        rf_test_pred
    )
)


rf_regression_metrics = pd.DataFrame({

    "Dataset": [
        "Train",
        "Validation",
        "Test"
    ],

    "MAE": [
        rf_train_metrics["MAE"],
        rf_validation_metrics["MAE"],
        rf_test_metrics["MAE"]
    ],

    "RMSE": [
        rf_train_metrics["RMSE"],
        rf_validation_metrics["RMSE"],
        rf_test_metrics["RMSE"]
    ],

    "R2": [
        rf_train_metrics["R2"],
        rf_validation_metrics["R2"],
        rf_test_metrics["R2"]
    ],

    "Actual_Predicted_Correlation": [
        rf_train_metrics[
            "Actual_Predicted_Correlation"
        ],

        rf_validation_metrics[
            "Actual_Predicted_Correlation"
        ],

        rf_test_metrics[
            "Actual_Predicted_Correlation"
        ]
    ]
})


print(
    rf_regression_metrics
    .round(8)
    .to_string(index=False)
)


# Notebook cell 64
# ============================================================
# 02.4.6 -- REGRESSION MODEL COMPARISON
# ============================================================

rf_regression_comparison = pd.DataFrame({

    "Model": [

        "Zero Return",
        "Training Mean",
        "Linear Regression",
        "Random Forest"
    ],

    "MAE": [

        baseline_zero_mae,
        baseline_mean_mae,
        linear_test_metrics["MAE"],
        rf_test_metrics["MAE"]
    ],

    "RMSE": [

        baseline_zero_rmse,
        baseline_mean_rmse,
        linear_test_metrics["RMSE"],
        rf_test_metrics["RMSE"]
    ],

    "R2": [

        baseline_zero_r2,
        baseline_mean_r2,
        linear_test_metrics["R2"],
        rf_test_metrics["R2"]
    ],

    "Actual_Predicted_Correlation": [

        np.nan,
        np.nan,

        linear_test_metrics[
            "Actual_Predicted_Correlation"
        ],

        rf_test_metrics[
            "Actual_Predicted_Correlation"
        ]
    ]
})


print("=" * 80)
print("REGRESSION MODEL COMPARISON")
print("=" * 80)


print(
    rf_regression_comparison
    .round(8)
    .to_string(index=False)
)


# Notebook cell 65
# ============================================================
# 02.4.7 -- ACTUAL VS PREDICTED
# ============================================================

plt.figure(
    figsize=(11, 7)
)


plt.scatter(
    y_test_regression,
    rf_test_pred,
    alpha=0.35
)


min_value = min(
    y_test_regression.min(),
    rf_test_pred.min()
)


max_value = max(
    y_test_regression.max(),
    rf_test_pred.max()
)


plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--",
    linewidth=1.5
)


plt.xlabel(
    "Actual Next-Day SPY Log Return"
)


plt.ylabel(
    "Predicted Next-Day SPY Log Return"
)


plt.title(
    "Random Forest -- Actual vs Predicted Next-Day SPY Returns"
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_4_random_forest_actual_vs_predicted.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 66
# ============================================================
# 02.4.8 -- PREDICTIONS THROUGH TIME
# ============================================================

plt.figure(
    figsize=(14, 7)
)


plt.plot(
    y_test_regression.index,
    y_test_regression.values,
    label="Actual",
    alpha=0.75
)


plt.plot(
    y_test_regression.index,
    rf_test_pred,
    label="Random Forest Prediction",
    alpha=0.75
)


plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)


plt.title(
    "Random Forest -- Actual vs Predicted SPY Returns"
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "Next-Day Log Return"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_4_random_forest_predictions_through_time.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 67
# ============================================================
# 02.4.9 -- RANDOM FOREST REGRESSION FEATURE IMPORTANCE
# ============================================================

rf_regression_importance = pd.DataFrame({

    "Feature":
        feature_columns,

    "Importance":
        rf_regressor.feature_importances_
})


rf_regression_importance = (
    rf_regression_importance
    .sort_values(
        "Importance",
        ascending=False
    )
)


print("=" * 80)
print("TOP RANDOM FOREST REGRESSION FEATURES")
print("=" * 80)


print(
    rf_regression_importance
    .head(25)
    .round(6)
    .to_string(index=False)
)


rf_regression_importance.to_csv(
    RESULTS_02_DIR /
    "02_4_random_forest_regression_feature_importance.csv",
    index=False
)


# Notebook cell 68
# ============================================================
# 02.4.10 -- FEATURE IMPORTANCE PLOT
# ============================================================

top_rf_features = (
    rf_regression_importance
    .head(20)
    .sort_values(
        "Importance"
    )
)


plt.figure(
    figsize=(11, 8)
)


plt.barh(
    range(
        len(top_rf_features)
    ),
    top_rf_features["Importance"]
)


plt.yticks(
    range(
        len(top_rf_features)
    ),
    top_rf_features["Feature"]
)


plt.xlabel(
    "Random Forest Importance"
)


plt.title(
    "Top 20 Random Forest Regression Features"
)


plt.grid(
    axis="x",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_4_random_forest_regression_feature_importance.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 69
# ============================================================
# 02.4.11 -- RANDOM FOREST CLASSIFIER
# ============================================================

rf_classifier = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=10,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)


rf_classifier.fit(
    X_train,
    y_train_classification
)


print(" Random Forest Classifier trained.")


# Notebook cell 70
# ============================================================
# 02.4.12 -- CLASSIFICATION PREDICTIONS
# ============================================================

rf_train_probability = (
    rf_classifier
    .predict_proba(
        X_train
    )[:, 1]
)


rf_validation_probability = (
    rf_classifier
    .predict_proba(
        X_validation
    )[:, 1]
)


rf_test_probability = (
    rf_classifier
    .predict_proba(
        X_test
    )[:, 1]
)


rf_train_prediction = (
    rf_train_probability >= 0.50
).astype(int)


rf_validation_prediction = (
    rf_validation_probability >= 0.50
).astype(int)


rf_test_prediction = (
    rf_test_probability >= 0.50
).astype(int)


print(" Classification predictions generated.")


# Notebook cell 71
# ============================================================
# 02.4.13 -- CLASSIFICATION METRICS
# ============================================================

rf_train_classification_metrics = (
    calculate_classification_metrics(
        y_train_classification,
        rf_train_prediction,
        rf_train_probability
    )
)


rf_validation_classification_metrics = (
    calculate_classification_metrics(
        y_validation_classification,
        rf_validation_prediction,
        rf_validation_probability
    )
)


rf_test_classification_metrics = (
    calculate_classification_metrics(
        y_test_classification,
        rf_test_prediction,
        rf_test_probability
    )
)


rf_classification_metrics = pd.DataFrame({

    "Dataset": [
        "Train",
        "Validation",
        "Test"
    ],

    "Accuracy": [
        rf_train_classification_metrics["Accuracy"],
        rf_validation_classification_metrics["Accuracy"],
        rf_test_classification_metrics["Accuracy"]
    ],

    "Precision": [
        rf_train_classification_metrics["Precision"],
        rf_validation_classification_metrics["Precision"],
        rf_test_classification_metrics["Precision"]
    ],

    "Recall": [
        rf_train_classification_metrics["Recall"],
        rf_validation_classification_metrics["Recall"],
        rf_test_classification_metrics["Recall"]
    ],

    "F1": [
        rf_train_classification_metrics["F1"],
        rf_validation_classification_metrics["F1"],
        rf_test_classification_metrics["F1"]
    ],

    "ROC_AUC": [
        rf_train_classification_metrics["ROC_AUC"],
        rf_validation_classification_metrics["ROC_AUC"],
        rf_test_classification_metrics["ROC_AUC"]
    ],

    "Average_Precision": [
        rf_train_classification_metrics["Average_Precision"],
        rf_validation_classification_metrics["Average_Precision"],
        rf_test_classification_metrics["Average_Precision"]
    ],

    "Log_Loss": [
        rf_train_classification_metrics["Log_Loss"],
        rf_validation_classification_metrics["Log_Loss"],
        rf_test_classification_metrics["Log_Loss"]
    ],

    "Brier_Score": [
        rf_train_classification_metrics["Brier_Score"],
        rf_validation_classification_metrics["Brier_Score"],
        rf_test_classification_metrics["Brier_Score"]
    ]
})


print(
    rf_classification_metrics
    .round(6)
    .to_string(index=False)
)


# Notebook cell 72
# ============================================================
# 02.4.14 -- CLASSIFICATION MODEL COMPARISON
# ============================================================

rf_classification_comparison = pd.DataFrame({

    "Model": [

        "Majority Class Baseline",
        "Logistic Regression",
        "Random Forest"
    ],

    "Accuracy": [

        baseline_accuracy,

        logistic_test_metrics[
            "Accuracy"
        ],

        rf_test_classification_metrics[
            "Accuracy"
        ]
    ],

    "Precision": [

        baseline_precision,

        logistic_test_metrics[
            "Precision"
        ],

        rf_test_classification_metrics[
            "Precision"
        ]
    ],

    "Recall": [

        baseline_recall,

        logistic_test_metrics[
            "Recall"
        ],

        rf_test_classification_metrics[
            "Recall"
        ]
    ],

    "F1": [

        baseline_f1,

        logistic_test_metrics[
            "F1"
        ],

        rf_test_classification_metrics[
            "F1"
        ]
    ],

    "ROC_AUC": [

        np.nan,

        logistic_test_metrics[
            "ROC_AUC"
        ],

        rf_test_classification_metrics[
            "ROC_AUC"
        ]
    ],

    "Average_Precision": [

        np.nan,

        logistic_test_metrics[
            "Average_Precision"
        ],

        rf_test_classification_metrics[
            "Average_Precision"
        ]
    ]
})


print("=" * 80)
print("CLASSIFICATION MODEL COMPARISON")
print("=" * 80)


print(
    rf_classification_comparison
    .round(6)
    .to_string(index=False)
)


# Notebook cell 73
# ============================================================
# 02.4.15 -- RANDOM FOREST CONFUSION MATRIX
# ============================================================

rf_confusion_matrix = confusion_matrix(
    y_test_classification,
    rf_test_prediction
)


print("=" * 80)
print("RANDOM FOREST -- CONFUSION MATRIX")
print("=" * 80)


print(
    rf_confusion_matrix
)


tn_rf, fp_rf, fn_rf, tp_rf = (
    rf_confusion_matrix.ravel()
)


print("\nTrue Negatives :", tn_rf)
print("False Positives:", fp_rf)
print("False Negatives:", fn_rf)
print("True Positives :", tp_rf)


# Notebook cell 74
# ============================================================
# 02.4.16 -- CONFUSION MATRIX PLOT
# ============================================================

plt.figure(
    figsize=(7, 6)
)


plt.imshow(
    rf_confusion_matrix,
    aspect="auto"
)


plt.colorbar()


plt.xticks(
    [0, 1],
    ["Predicted 0", "Predicted 1"]
)


plt.yticks(
    [0, 1],
    ["Actual 0", "Actual 1"]
)


for i in range(2):

    for j in range(2):

        plt.text(
            j,
            i,
            rf_confusion_matrix[i, j],
            ha="center",
            va="center"
        )


plt.title(
    "Random Forest -- Test Confusion Matrix"
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_4_random_forest_confusion_matrix.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 75
# ============================================================
# 02.4.17 -- RANDOM FOREST ROC CURVE
# ============================================================

rf_fpr, rf_tpr, rf_roc_thresholds = roc_curve(
    y_test_classification,
    rf_test_probability
)


plt.figure(
    figsize=(8, 7)
)


plt.plot(
    rf_fpr,
    rf_tpr,
    linewidth=2,
    label=(
        f"Random Forest "
        f"(AUC = "
        f"{rf_test_classification_metrics['ROC_AUC']:.4f})"
    )
)


plt.plot(
    fpr,
    tpr,
    linewidth=2,
    label=(
        f"Logistic Regression "
        f"(AUC = "
        f"{logistic_test_metrics['ROC_AUC']:.4f})"
    )
)


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1.5,
    label="Random Classifier"
)


plt.xlabel(
    "False Positive Rate"
)


plt.ylabel(
    "True Positive Rate"
)


plt.title(
    "ROC Curve -- Logistic Regression vs Random Forest"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_4_logistic_vs_random_forest_ROC.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 76
# ============================================================
# 02.4.18 -- PRECISION-RECALL COMPARISON
# ============================================================

rf_precision_values, rf_recall_values, _ = (
    precision_recall_curve(
        y_test_classification,
        rf_test_probability
    )
)


rf_average_precision = (
    average_precision_score(
        y_test_classification,
        rf_test_probability
    )
)


plt.figure(
    figsize=(8, 7)
)


plt.plot(
    recall_values,
    precision_values,
    linewidth=2,
    label=(
        f"Logistic Regression "
        f"(AP = "
        f"{average_precision:.4f})"
    )
)


plt.plot(
    rf_recall_values,
    rf_precision_values,
    linewidth=2,
    label=(
        f"Random Forest "
        f"(AP = "
        f"{rf_average_precision:.4f})"
    )
)


plt.xlabel(
    "Recall"
)


plt.ylabel(
    "Precision"
)


plt.title(
    "Precision-Recall -- Logistic Regression vs Random Forest"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_4_logistic_vs_random_forest_precision_recall.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 77
# ============================================================
# 02.4.19 -- CLASSIFICATION FEATURE IMPORTANCE
# ============================================================

rf_classification_importance = pd.DataFrame({

    "Feature":
        feature_columns,

    "Importance":
        rf_classifier.feature_importances_
})


rf_classification_importance = (
    rf_classification_importance
    .sort_values(
        "Importance",
        ascending=False
    )
)


print("=" * 80)
print("TOP RANDOM FOREST CLASSIFICATION FEATURES")
print("=" * 80)


print(
    rf_classification_importance
    .head(25)
    .round(6)
    .to_string(index=False)
)


rf_classification_importance.to_csv(
    RESULTS_02_DIR /
    "02_4_random_forest_classification_feature_importance.csv",
    index=False
)


# Notebook cell 78
# ============================================================
# 02.4.20 -- CLASSIFICATION FEATURE IMPORTANCE PLOT
# ============================================================

top_rf_classification_features = (
    rf_classification_importance
    .head(20)
    .sort_values(
        "Importance"
    )
)


plt.figure(
    figsize=(11, 8)
)


plt.barh(
    range(
        len(
            top_rf_classification_features
        )
    ),
    top_rf_classification_features[
        "Importance"
    ]
)


plt.yticks(
    range(
        len(
            top_rf_classification_features
        )
    ),
    top_rf_classification_features[
        "Feature"
    ]
)


plt.xlabel(
    "Random Forest Importance"
)


plt.title(
    "Top 20 Random Forest Classification Features"
)


plt.grid(
    axis="x",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_4_random_forest_classification_feature_importance.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 79
# ============================================================
# 02.4.21 -- RANDOM FOREST PROBABILITY THROUGH TIME
# ============================================================

plt.figure(
    figsize=(14, 7)
)


plt.plot(
    y_test_classification.index,
    rf_test_probability,
    linewidth=1,
    label="Random Forest"
)


plt.plot(
    y_test_classification.index,
    logistic_test_probability,
    linewidth=1,
    label="Logistic Regression"
)


plt.axhline(
    0.50,
    linestyle="--",
    linewidth=1.5,
    label="0.50 Threshold"
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "P(SPY Next-Day Return > 0)"
)


plt.title(
    "Predicted Probability Through Time"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_4_probability_comparison_through_time.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 80
# ============================================================
# 02.4.22 -- SAVE REGRESSION PREDICTIONS
# ============================================================

rf_regression_predictions = pd.DataFrame({

    "Actual_SPY_Next_Day_Return":
        y_test_regression.values,

    "Random_Forest_Prediction":
        rf_test_pred,

    "Residual":
        (
            y_test_regression.values
            -
            rf_test_pred
        )

}, index=y_test_regression.index)


rf_regression_predictions.to_csv(
    RESULTS_02_DIR /
    "02_4_random_forest_regression_predictions.csv"
)


print(
    " Random Forest regression predictions saved."
)


# Notebook cell 81
# ============================================================
# 02.4.23 -- SAVE CLASSIFICATION PREDICTIONS
# ============================================================

rf_classification_predictions = pd.DataFrame({

    "Actual_Direction":
        y_test_classification.values,

    "Random_Forest_Probability":
        rf_test_probability,

    "Random_Forest_Prediction":
        rf_test_prediction,

    "Actual_Return":
        y_test_regression.values

}, index=y_test_classification.index)


rf_classification_predictions.to_csv(
    RESULTS_02_DIR /
    "02_4_random_forest_classification_predictions.csv"
)


print(
    " Random Forest classification predictions saved."
)


# Notebook cell 82
# ============================================================
# 02.4.24 -- SAVE RANDOM FOREST RESULTS
# ============================================================

rf_final_summary = pd.DataFrame({

    "Model": [
        "Random Forest Regression",
        "Random Forest Classification"
    ],

    "Task": [
        "Regression",
        "Classification"
    ],

    "Test_MAE": [
        rf_test_metrics["MAE"],
        np.nan
    ],

    "Test_RMSE": [
        rf_test_metrics["RMSE"],
        np.nan
    ],

    "Test_R2": [
        rf_test_metrics["R2"],
        np.nan
    ],

    "Test_Accuracy": [
        np.nan,
        rf_test_classification_metrics[
            "Accuracy"
        ]
    ],

    "Test_Precision": [
        np.nan,
        rf_test_classification_metrics[
            "Precision"
        ]
    ],

    "Test_Recall": [
        np.nan,
        rf_test_classification_metrics[
            "Recall"
        ]
    ],

    "Test_F1": [
        np.nan,
        rf_test_classification_metrics[
            "F1"
        ]
    ],

    "Test_ROC_AUC": [
        np.nan,
        rf_test_classification_metrics[
            "ROC_AUC"
        ]
    ]
})


rf_final_summary.to_csv(
    RESULTS_02_DIR /
    "02_4_random_forest_summary.csv",
    index=False
)


rf_regression_metrics.to_csv(
    RESULTS_02_DIR /
    "02_4_random_forest_regression_metrics.csv",
    index=False
)


rf_classification_metrics.to_csv(
    RESULTS_02_DIR /
    "02_4_random_forest_classification_metrics.csv",
    index=False
)


# Notebook cell 83
# ============================================================
# 02.4.25 -- FINAL MODEL COMPARISON
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- CURRENT REGRESSION MODELS")
print("=" * 80)


print(
    rf_regression_comparison
    .round(6)
    .to_string(index=False)
)


print("\n")
print("=" * 80)
print("FINSIGHT -- CURRENT CLASSIFICATION MODELS")
print("=" * 80)


print(
    rf_classification_comparison
    .round(6)
    .to_string(index=False)
)


print("\n")
print("=" * 80)
print("02.4 COMPLETE")
print("=" * 80)


print(
    """
Regression progression:

Zero Return
    |
Training Mean
    |
Linear Regression
    |
Random Forest


Classification progression:

Majority Class
    |
Logistic Regression
    |
Random Forest


Next:
02.5 -- XGBoost Regression
"""
)


# Notebook cell 84
# ============================================================
# FinSight -- 02.5
# XGBOOST REGRESSION
# ============================================================

from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


print("=" * 80)
print("02.5 -- XGBOOST REGRESSION")
print("=" * 80)


# Notebook cell 85
# ============================================================
# 02.5.2 -- INPUT DATA CHECK
# ============================================================

print("Training features:")
print(X_train.shape)

print("\nValidation features:")
print(X_validation.shape)

print("\nTest features:")
print(X_test.shape)


print("\nTraining target:")
print(y_train_regression.shape)

print("\nValidation target:")
print(y_validation_regression.shape)

print("\nTest target:")
print(y_test_regression.shape)


print("\nMissing values:")

print(
    "X_train:",
    X_train.isna().sum().sum()
)

print(
    "X_validation:",
    X_validation.isna().sum().sum()
)

print(
    "X_test:",
    X_test.isna().sum().sum()
)


print("\nTarget missing values:")

print(
    "y_train:",
    y_train_regression.isna().sum()
)

print(
    "y_validation:",
    y_validation_regression.isna().sum()
)

print(
    "y_test:",
    y_test_regression.isna().sum()
)


# Notebook cell 86
# ============================================================
# 02.5.3 -- INITIAL XGBOOST REGRESSOR
# ============================================================

xgb_regressor = XGBRegressor(

    n_estimators=500,

    learning_rate=0.03,

    max_depth=4,

    min_child_weight=5,

    subsample=0.80,

    colsample_bytree=0.80,

    reg_alpha=0.0,

    reg_lambda=1.0,

    objective="reg:squarederror",

    eval_metric="rmse",

    random_state=42,

    n_jobs=-1
)


print("XGBoost configuration:")
print(
    xgb_regressor.get_params()
)


# Notebook cell 87
# ============================================================
# 02.5.4 -- TRAIN XGBOOST
# ============================================================

xgb_regressor.fit(
    X_train,
    y_train_regression
)


print(" XGBoost Regressor trained.")


# Notebook cell 88
# ============================================================
# 02.5.5 -- GENERATE XGBOOST PREDICTIONS
# ============================================================

xgb_train_pred = (
    xgb_regressor
    .predict(
        X_train
    )
)


xgb_validation_pred = (
    xgb_regressor
    .predict(
        X_validation
    )
)


xgb_test_pred = (
    xgb_regressor
    .predict(
        X_test
    )
)


print(" XGBoost predictions generated.")


# Notebook cell 89
# ============================================================
# 02.5.6 -- XGBOOST REGRESSION METRICS
# ============================================================

xgb_train_metrics = (
    calculate_regression_metrics(
        y_train_regression,
        xgb_train_pred
    )
)


xgb_validation_metrics = (
    calculate_regression_metrics(
        y_validation_regression,
        xgb_validation_pred
    )
)


xgb_test_metrics = (
    calculate_regression_metrics(
        y_test_regression,
        xgb_test_pred
    )
)


xgb_regression_metrics = pd.DataFrame({

    "Dataset": [
        "Train",
        "Validation",
        "Test"
    ],

    "MAE": [
        xgb_train_metrics["MAE"],
        xgb_validation_metrics["MAE"],
        xgb_test_metrics["MAE"]
    ],

    "RMSE": [
        xgb_train_metrics["RMSE"],
        xgb_validation_metrics["RMSE"],
        xgb_test_metrics["RMSE"]
    ],

    "R2": [
        xgb_train_metrics["R2"],
        xgb_validation_metrics["R2"],
        xgb_test_metrics["R2"]
    ],

    "Actual_Predicted_Correlation": [
        xgb_train_metrics[
            "Actual_Predicted_Correlation"
        ],

        xgb_validation_metrics[
            "Actual_Predicted_Correlation"
        ],

        xgb_test_metrics[
            "Actual_Predicted_Correlation"
        ]
    ]
})


print(
    xgb_regression_metrics
    .round(8)
    .to_string(index=False)
)


# Notebook cell 90
# ============================================================
# 02.5.7 -- REGRESSION MODEL COMPARISON
# ============================================================

xgb_regression_comparison = pd.DataFrame({

    "Model": [

        "Zero Return",
        "Training Mean",
        "Linear Regression",
        "Random Forest",
        "XGBoost"
    ],

    "MAE": [

        baseline_zero_mae,

        baseline_mean_mae,

        linear_test_metrics["MAE"],

        rf_test_metrics["MAE"],

        xgb_test_metrics["MAE"]
    ],

    "RMSE": [

        baseline_zero_rmse,

        baseline_mean_rmse,

        linear_test_metrics["RMSE"],

        rf_test_metrics["RMSE"],

        xgb_test_metrics["RMSE"]
    ],

    "R2": [

        baseline_zero_r2,

        baseline_mean_r2,

        linear_test_metrics["R2"],

        rf_test_metrics["R2"],

        xgb_test_metrics["R2"]
    ],

    "Actual_Predicted_Correlation": [

        np.nan,

        np.nan,

        linear_test_metrics[
            "Actual_Predicted_Correlation"
        ],

        rf_test_metrics[
            "Actual_Predicted_Correlation"
        ],

        xgb_test_metrics[
            "Actual_Predicted_Correlation"
        ]
    ]
})


print("=" * 80)
print("REGRESSION MODEL COMPARISON")
print("=" * 80)


print(
    xgb_regression_comparison
    .round(8)
    .to_string(index=False)
)


# Notebook cell 91
# ============================================================
# 02.5.8 -- TRAIN / VALIDATION / TEST PERFORMANCE
# ============================================================

plt.figure(
    figsize=(10, 6)
)


datasets = [
    "Train",
    "Validation",
    "Test"
]


r2_values = [
    xgb_train_metrics["R2"],
    xgb_validation_metrics["R2"],
    xgb_test_metrics["R2"]
]


plt.bar(
    datasets,
    r2_values
)


plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)


plt.title(
    "XGBoost Regression -- R² Across Time Splits"
)


plt.xlabel(
    "Dataset"
)


plt.ylabel(
    "R²"
)


plt.grid(
    axis="y",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_5_xgboost_R2_train_validation_test.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 92
# ============================================================
# 02.5.9 -- ACTUAL VS PREDICTED
# ============================================================

plt.figure(
    figsize=(11, 7)
)


plt.scatter(
    y_test_regression,
    xgb_test_pred,
    alpha=0.35
)


min_value = min(
    y_test_regression.min(),
    xgb_test_pred.min()
)


max_value = max(
    y_test_regression.max(),
    xgb_test_pred.max()
)


plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--",
    linewidth=1.5
)


plt.xlabel(
    "Actual Next-Day SPY Log Return"
)


plt.ylabel(
    "Predicted Next-Day SPY Log Return"
)


plt.title(
    "XGBoost Regression -- Actual vs Predicted"
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_5_xgboost_actual_vs_predicted.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 93
# ============================================================
# 02.5.10 -- PREDICTIONS THROUGH TIME
# ============================================================

plt.figure(
    figsize=(14, 7)
)


plt.plot(
    y_test_regression.index,
    y_test_regression.values,
    label="Actual",
    alpha=0.75
)


plt.plot(
    y_test_regression.index,
    xgb_test_pred,
    label="XGBoost Prediction",
    alpha=0.75
)


plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)


plt.title(
    "XGBoost -- Actual vs Predicted Next-Day SPY Returns"
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "Log Return"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_5_xgboost_predictions_through_time.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 94
# ============================================================
# 02.5.11 -- XGBOOST RESIDUALS
# ============================================================

xgb_test_residuals = (
    y_test_regression
    -
    xgb_test_pred
)


print("=" * 80)
print("XGBOOST TEST RESIDUALS")
print("=" * 80)


print("\nMean:")
print(
    xgb_test_residuals.mean()
)


print("\nStandard deviation:")
print(
    xgb_test_residuals.std()
)


print("\nMinimum:")
print(
    xgb_test_residuals.min()
)


print("\nMaximum:")
print(
    xgb_test_residuals.max()
)


# Notebook cell 95
# ============================================================
# 02.5.12 -- XGBOOST RESIDUAL DISTRIBUTION
# ============================================================

plt.figure(
    figsize=(11, 6)
)


plt.hist(
    xgb_test_residuals,
    bins=80,
    density=True,
    alpha=0.75
)


plt.axvline(
    xgb_test_residuals.mean(),
    linestyle="--",
    linewidth=1.5,
    label=(
        f"Mean = "
        f"{xgb_test_residuals.mean():.6f}"
    )
)


plt.title(
    "XGBoost Regression -- Test Residual Distribution"
)


plt.xlabel(
    "Residual"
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
    FIGURE_02_DIR /
    "02_5_xgboost_residual_distribution.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 96
# ============================================================
# 02.5.13 -- XGBOOST RESIDUAL Q-Q PLOT
# ============================================================

plt.figure(
    figsize=(7, 7)
)


stats.probplot(
    xgb_test_residuals,
    dist="norm",
    plot=plt
)


plt.title(
    "XGBoost Regression -- Residual Normal Q-Q Plot"
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_5_xgboost_residual_QQ_plot.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 97
# ============================================================
# 02.5.14 -- XGBOOST RESIDUAL AUTOCORRELATION
# ============================================================

xgb_residual_acf = acf(
    xgb_test_residuals,
    nlags=40,
    fft=True
)


xgb_residual_acf_table = pd.DataFrame({

    "Lag":
        range(
            len(xgb_residual_acf)
        ),

    "Residual_ACF":
        xgb_residual_acf
})


xgb_residual_acf_table.to_csv(
    RESULTS_02_DIR /
    "02_5_xgboost_residual_autocorrelation.csv",
    index=False
)


plt.figure(
    figsize=(11, 6)
)


plt.stem(
    range(
        len(xgb_residual_acf)
    ),
    xgb_residual_acf
)


plt.axhline(
    0,
    linewidth=1
)


plt.title(
    "XGBoost Regression -- Residual Autocorrelation"
)


plt.xlabel(
    "Lag"
)


plt.ylabel(
    "Autocorrelation"
)


plt.grid(
    axis="y",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_5_xgboost_residual_autocorrelation.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 98
# ============================================================
# 02.5.15 -- SQUARED RESIDUAL AUTOCORRELATION
# ============================================================

xgb_squared_residuals = (
    xgb_test_residuals
    ** 2
)


xgb_squared_residual_acf = acf(
    xgb_squared_residuals,
    nlags=40,
    fft=True
)


xgb_squared_residual_acf_table = pd.DataFrame({

    "Lag":
        range(
            len(
                xgb_squared_residual_acf
            )
        ),

    "Squared_Residual_ACF":
        xgb_squared_residual_acf
})


xgb_squared_residual_acf_table.to_csv(
    RESULTS_02_DIR /
    "02_5_xgboost_squared_residual_autocorrelation.csv",
    index=False
)


plt.figure(
    figsize=(11, 6)
)


plt.stem(
    range(
        len(
            xgb_squared_residual_acf
        )
    ),
    xgb_squared_residual_acf
)


plt.axhline(
    0,
    linewidth=1
)


plt.title(
    "XGBoost Regression -- Squared Residual Autocorrelation"
)


plt.xlabel(
    "Lag"
)


plt.ylabel(
    "Autocorrelation"
)


plt.grid(
    axis="y",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_5_xgboost_squared_residual_autocorrelation.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 99
# ============================================================
# 02.5.16 -- XGBOOST FEATURE IMPORTANCE
# ============================================================

xgb_gain_importance = pd.DataFrame({

    "Feature":
        feature_columns,

    "Importance":
        xgb_regressor
        .feature_importances_
})


xgb_gain_importance = (
    xgb_gain_importance
    .sort_values(
        "Importance",
        ascending=False
    )
)


print("=" * 80)
print("TOP XGBOOST REGRESSION FEATURES")
print("=" * 80)


print(
    xgb_gain_importance
    .head(25)
    .round(6)
    .to_string(index=False)
)


xgb_gain_importance.to_csv(
    RESULTS_02_DIR /
    "02_5_xgboost_feature_importance.csv",
    index=False
)


# Notebook cell 100
# ============================================================
# 02.5.17 -- XGBOOST FEATURE IMPORTANCE PLOT
# ============================================================

top_xgb_features = (
    xgb_gain_importance
    .head(20)
    .sort_values(
        "Importance"
    )
)


plt.figure(
    figsize=(11, 8)
)


plt.barh(
    range(
        len(top_xgb_features)
    ),
    top_xgb_features[
        "Importance"
    ]
)


plt.yticks(
    range(
        len(top_xgb_features)
    ),
    top_xgb_features[
        "Feature"
    ]
)


plt.xlabel(
    "XGBoost Feature Importance"
)


plt.title(
    "Top 20 XGBoost Regression Features"
)


plt.grid(
    axis="x",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_5_xgboost_feature_importance.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 101
# ============================================================
# 02.5.18 -- XGBOOST LEARNING CURVE
#
# This is a diagnostic model.
# The main benchmark model remains unchanged.
# ============================================================

xgb_learning_curve_model = XGBRegressor(

    n_estimators=500,

    learning_rate=0.03,

    max_depth=4,

    min_child_weight=5,

    subsample=0.80,

    colsample_bytree=0.80,

    reg_alpha=0.0,

    reg_lambda=1.0,

    objective="reg:squarederror",

    eval_metric="rmse",

    random_state=42,

    n_jobs=-1
)


xgb_learning_curve_model.fit(

    X_train,

    y_train_regression,

    eval_set=[
        (
            X_train,
            y_train_regression
        ),
        (
            X_validation,
            y_validation_regression
        )
    ],

    verbose=False
)


xgb_evaluation_results = (
    xgb_learning_curve_model
    .evals_result()
)


print(" XGBoost evaluation history generated.")


# Notebook cell 102
# ============================================================
# 02.5.19 -- LEARNING CURVE
# ============================================================

train_rmse_history = (
    xgb_evaluation_results[
        "validation_0"
    ]["rmse"]
)


validation_rmse_history = (
    xgb_evaluation_results[
        "validation_1"
    ]["rmse"]
)


plt.figure(
    figsize=(12, 6)
)


plt.plot(
    range(
        1,
        len(
            train_rmse_history
        ) + 1
    ),
    train_rmse_history,
    label="Training RMSE"
)


plt.plot(
    range(
        1,
        len(
            validation_rmse_history
        ) + 1
    ),
    validation_rmse_history,
    label="Validation RMSE"
)


plt.xlabel(
    "Boosting Round"
)


plt.ylabel(
    "RMSE"
)


plt.title(
    "XGBoost Regression -- Learning Curve"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_5_xgboost_learning_curve.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 103
# ============================================================
# 02.5.20 -- BEST VALIDATION ITERATION
# ============================================================

best_iteration = (
    np.argmin(
        validation_rmse_history
    )
)


best_validation_rmse = (
    validation_rmse_history[
        best_iteration
    ]
)


print("=" * 80)
print("XGBOOST LEARNING CURVE DIAGNOSTIC")
print("=" * 80)


print(
    f"\nBest boosting round: "
    f"{best_iteration + 1}"
)


print(
    f"Best validation RMSE: "
    f"{best_validation_rmse:.8f}"
)


# Notebook cell 104
# ============================================================
# 02.5.21 -- SAVE XGBOOST TEST PREDICTIONS
# ============================================================

xgb_test_predictions = pd.DataFrame({

    "Actual_SPY_Next_Day_Return":
        y_test_regression.values,

    "XGBoost_Prediction":
        xgb_test_pred,

    "Residual":
        xgb_test_residuals.values

}, index=y_test_regression.index)


xgb_test_predictions.to_csv(
    RESULTS_02_DIR /
    "02_5_xgboost_test_predictions.csv"
)


print(
    " XGBoost test predictions saved."
)


# Notebook cell 105
# ============================================================
# 02.5.22 -- SAVE XGBOOST METRICS
# ============================================================

xgb_regression_metrics.to_csv(
    RESULTS_02_DIR /
    "02_5_xgboost_regression_metrics.csv",
    index=False
)


xgb_regression_comparison.to_csv(
    RESULTS_02_DIR /
    "02_5_regression_model_comparison.csv",
    index=False
)


print(
    " XGBoost metrics saved."
)


# Notebook cell 106
# ============================================================
# 02.5.23 -- FINAL XGBOOST SUMMARY
# ============================================================

xgb_final_summary = pd.DataFrame({

    "Model": [
        "XGBoost Regression"
    ],

    "Test_MAE": [
        xgb_test_metrics["MAE"]
    ],

    "Test_RMSE": [
        xgb_test_metrics["RMSE"]
    ],

    "Test_R2": [
        xgb_test_metrics["R2"]
    ],

    "Test_Actual_Predicted_Correlation": [
        xgb_test_metrics[
            "Actual_Predicted_Correlation"
        ]
    ],

    "Validation_MAE": [
        xgb_validation_metrics["MAE"]
    ],

    "Validation_RMSE": [
        xgb_validation_metrics["RMSE"]
    ],

    "Validation_R2": [
        xgb_validation_metrics["R2"]
    ]
})


print("=" * 80)
print("02.5 -- XGBOOST REGRESSION RESULTS")
print("=" * 80)


print(
    xgb_final_summary
    .round(8)
    .to_string(index=False)
)


xgb_final_summary.to_csv(
    RESULTS_02_DIR /
    "02_5_xgboost_regression_summary.csv",
    index=False
)


# Notebook cell 107
# ============================================================
# 02.5.24 -- CURRENT REGRESSION LEADERBOARD
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- CURRENT REGRESSION LEADERBOARD")
print("=" * 80)


print(
    xgb_regression_comparison
    .round(8)
    .to_string(index=False)
)


print("\n")
print(" 02.5 COMPLETE")


# Notebook cell 108
# ============================================================
# FinSight -- 02.6
# XGBOOST CLASSIFICATION
# ============================================================


from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    log_loss,
    brier_score_loss,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)

print("=" * 80)
print("02.6 -- XGBOOST CLASSIFICATION")
print("=" * 80)


# Notebook cell 109
# ============================================================
# 02.6.2 -- INPUT DATA CHECK
# ============================================================

print("Training features:")
print(X_train.shape)

print("\nValidation features:")
print(X_validation.shape)

print("\nTest features:")
print(X_test.shape)

print("\nTraining target:")
print(y_train_classification.shape)

print("\nValidation target:")
print(y_validation_classification.shape)

print("\nTest target:")
print(y_test_classification.shape)


print("\nClass distribution -- TRAIN:")

print(
    y_train_classification
    .value_counts()
    .sort_index()
)


print("\nClass distribution -- VALIDATION:")

print(
    y_validation_classification
    .value_counts()
    .sort_index()
)


print("\nClass distribution -- TEST:")

print(
    y_test_classification
    .value_counts()
    .sort_index()
)


# Notebook cell 110
# ============================================================
# 02.6.3 -- CLASS BALANCE
# ============================================================

class_counts = (
    y_train_classification
    .value_counts()
    .sort_index()
)


negative_count = class_counts.get(0, 0)
positive_count = class_counts.get(1, 0)


if positive_count > 0:

    scale_pos_weight = (
        negative_count /
        positive_count
    )

else:

    scale_pos_weight = 1.0


print("=" * 80)
print("CLASS BALANCE")
print("=" * 80)

print(
    "\nNegative class (0):",
    negative_count
)

print(
    "Positive class (1):",
    positive_count
)

print(
    "\nCalculated scale_pos_weight:",
    round(scale_pos_weight, 6)
)


# Notebook cell 111
# ============================================================
# 02.6.4 -- INITIAL XGBOOST CLASSIFIER
# ============================================================

xgb_classifier = XGBClassifier(

    n_estimators=500,

    learning_rate=0.03,

    max_depth=4,

    min_child_weight=5,

    subsample=0.80,

    colsample_bytree=0.80,

    reg_alpha=0.0,

    reg_lambda=1.0,

    objective="binary:logistic",

    eval_metric="logloss",

    scale_pos_weight=1.0,

    random_state=42,

    n_jobs=-1
)


print("XGBoost Classifier configuration:")
print(
    xgb_classifier.get_params()
)


# Notebook cell 112
# ============================================================
# 02.6.5 -- TRAIN XGBOOST CLASSIFIER
# ============================================================

xgb_classifier.fit(
    X_train,
    y_train_classification
)


print(" XGBoost Classifier trained.")


# Notebook cell 113
# ============================================================
# 02.6.6 -- PREDICT PROBABILITIES
# ============================================================

xgb_train_probability = (
    xgb_classifier
    .predict_proba(
        X_train
    )[:, 1]
)


xgb_validation_probability = (
    xgb_classifier
    .predict_proba(
        X_validation
    )[:, 1]
)


xgb_test_probability = (
    xgb_classifier
    .predict_proba(
        X_test
    )[:, 1]
)


print(" XGBoost probability predictions generated.")

print("\nFirst 10 test probabilities:")

print(
    xgb_test_probability[:10]
)


# Notebook cell 114
# ============================================================
# 02.6.7 -- CLASS PREDICTIONS
# ============================================================

xgb_train_prediction = (
    xgb_train_probability >= 0.50
).astype(int)


xgb_validation_prediction = (
    xgb_validation_probability >= 0.50
).astype(int)


xgb_test_prediction = (
    xgb_test_probability >= 0.50
).astype(int)


print(" XGBoost class predictions generated.")


# Notebook cell 115
# ============================================================
# 02.6.8 -- XGBOOST CLASSIFICATION METRICS
# ============================================================

xgb_train_classification_metrics = (
    calculate_classification_metrics(
        y_train_classification,
        xgb_train_prediction,
        xgb_train_probability
    )
)


xgb_validation_classification_metrics = (
    calculate_classification_metrics(
        y_validation_classification,
        xgb_validation_prediction,
        xgb_validation_probability
    )
)


xgb_test_classification_metrics = (
    calculate_classification_metrics(
        y_test_classification,
        xgb_test_prediction,
        xgb_test_probability
    )
)


xgb_classification_metrics = pd.DataFrame({

    "Dataset": [
        "Train",
        "Validation",
        "Test"
    ],

    "Accuracy": [
        xgb_train_classification_metrics["Accuracy"],
        xgb_validation_classification_metrics["Accuracy"],
        xgb_test_classification_metrics["Accuracy"]
    ],

    "Precision": [
        xgb_train_classification_metrics["Precision"],
        xgb_validation_classification_metrics["Precision"],
        xgb_test_classification_metrics["Precision"]
    ],

    "Recall": [
        xgb_train_classification_metrics["Recall"],
        xgb_validation_classification_metrics["Recall"],
        xgb_test_classification_metrics["Recall"]
    ],

    "F1": [
        xgb_train_classification_metrics["F1"],
        xgb_validation_classification_metrics["F1"],
        xgb_test_classification_metrics["F1"]
    ],

    "ROC_AUC": [
        xgb_train_classification_metrics["ROC_AUC"],
        xgb_validation_classification_metrics["ROC_AUC"],
        xgb_test_classification_metrics["ROC_AUC"]
    ],

    "Average_Precision": [
        xgb_train_classification_metrics["Average_Precision"],
        xgb_validation_classification_metrics["Average_Precision"],
        xgb_test_classification_metrics["Average_Precision"]
    ],

    "Log_Loss": [
        xgb_train_classification_metrics["Log_Loss"],
        xgb_validation_classification_metrics["Log_Loss"],
        xgb_test_classification_metrics["Log_Loss"]
    ],

    "Brier_Score": [
        xgb_train_classification_metrics["Brier_Score"],
        xgb_validation_classification_metrics["Brier_Score"],
        xgb_test_classification_metrics["Brier_Score"]
    ]
})


print(
    xgb_classification_metrics
    .round(6)
    .to_string(index=False)
)


# Notebook cell 116
# ============================================================
# 02.6.9 -- CLASSIFICATION MODEL COMPARISON
# ============================================================

xgb_classification_comparison = pd.DataFrame({

    "Model": [

        "Majority Class Baseline",
        "Logistic Regression",
        "Random Forest",
        "XGBoost"
    ],

    "Accuracy": [

        baseline_accuracy,

        logistic_test_metrics[
            "Accuracy"
        ],

        rf_test_classification_metrics[
            "Accuracy"
        ],

        xgb_test_classification_metrics[
            "Accuracy"
        ]
    ],

    "Precision": [

        baseline_precision,

        logistic_test_metrics[
            "Precision"
        ],

        rf_test_classification_metrics[
            "Precision"
        ],

        xgb_test_classification_metrics[
            "Precision"
        ]
    ],

    "Recall": [

        baseline_recall,

        logistic_test_metrics[
            "Recall"
        ],

        rf_test_classification_metrics[
            "Recall"
        ],

        xgb_test_classification_metrics[
            "Recall"
        ]
    ],

    "F1": [

        baseline_f1,

        logistic_test_metrics[
            "F1"
        ],

        rf_test_classification_metrics[
            "F1"
        ],

        xgb_test_classification_metrics[
            "F1"
        ]
    ],

    "ROC_AUC": [

        np.nan,

        logistic_test_metrics[
            "ROC_AUC"
        ],

        rf_test_classification_metrics[
            "ROC_AUC"
        ],

        xgb_test_classification_metrics[
            "ROC_AUC"
        ]
    ],

    "Average_Precision": [

        np.nan,

        logistic_test_metrics[
            "Average_Precision"
        ],

        rf_test_classification_metrics[
            "Average_Precision"
        ],

        xgb_test_classification_metrics[
            "Average_Precision"
        ]
    ],

    "Log_Loss": [

        np.nan,

        logistic_test_metrics[
            "Log_Loss"
        ],

        rf_test_classification_metrics[
            "Log_Loss"
        ],

        xgb_test_classification_metrics[
            "Log_Loss"
        ]
    ],

    "Brier_Score": [

        np.nan,

        logistic_test_metrics[
            "Brier_Score"
        ],

        rf_test_classification_metrics[
            "Brier_Score"
        ],

        xgb_test_classification_metrics[
            "Brier_Score"
        ]
    ]
})


print("=" * 80)
print("CLASSIFICATION MODEL COMPARISON")
print("=" * 80)


print(
    xgb_classification_comparison
    .round(6)
    .to_string(index=False)
)


# Notebook cell 117
# ============================================================
# 02.6.10 -- XGBOOST CONFUSION MATRIX
# ============================================================

xgb_confusion_matrix = confusion_matrix(
    y_test_classification,
    xgb_test_prediction
)


print("=" * 80)
print("XGBOOST -- TEST CONFUSION MATRIX")
print("=" * 80)


print(
    xgb_confusion_matrix
)


tn_xgb, fp_xgb, fn_xgb, tp_xgb = (
    xgb_confusion_matrix.ravel()
)


print("\nTrue Negatives :", tn_xgb)
print("False Positives:", fp_xgb)
print("False Negatives:", fn_xgb)
print("True Positives :", tp_xgb)


# Notebook cell 118
# ============================================================
# 02.6.11 -- CONFUSION MATRIX PLOT
# ============================================================

plt.figure(
    figsize=(7, 6)
)


plt.imshow(
    xgb_confusion_matrix,
    aspect="auto"
)


plt.colorbar()


plt.xticks(
    [0, 1],
    ["Predicted 0", "Predicted 1"]
)


plt.yticks(
    [0, 1],
    ["Actual 0", "Actual 1"]
)


for i in range(2):

    for j in range(2):

        plt.text(
            j,
            i,
            xgb_confusion_matrix[i, j],
            ha="center",
            va="center"
        )


plt.title(
    "XGBoost Classification -- Test Confusion Matrix"
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_6_xgboost_confusion_matrix.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 119
# ============================================================
# 02.6.12 -- ROC CURVE COMPARISON
# ============================================================

xgb_fpr, xgb_tpr, xgb_roc_thresholds = roc_curve(
    y_test_classification,
    xgb_test_probability
)


rf_fpr, rf_tpr, rf_roc_thresholds = roc_curve(
    y_test_classification,
    rf_test_probability
)


logistic_fpr, logistic_tpr, logistic_roc_thresholds = roc_curve(
    y_test_classification,
    logistic_test_probability
)


plt.figure(
    figsize=(9, 8)
)


plt.plot(
    logistic_fpr,
    logistic_tpr,
    linewidth=2,
    label=(
        f"Logistic Regression "
        f"(AUC = "
        f"{logistic_test_metrics['ROC_AUC']:.4f})"
    )
)


plt.plot(
    rf_fpr,
    rf_tpr,
    linewidth=2,
    label=(
        f"Random Forest "
        f"(AUC = "
        f"{rf_test_classification_metrics['ROC_AUC']:.4f})"
    )
)


plt.plot(
    xgb_fpr,
    xgb_tpr,
    linewidth=2,
    label=(
        f"XGBoost "
        f"(AUC = "
        f"{xgb_test_classification_metrics['ROC_AUC']:.4f})"
    )
)


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1.5,
    label="Random Classifier"
)


plt.xlabel(
    "False Positive Rate"
)


plt.ylabel(
    "True Positive Rate"
)


plt.title(
    "ROC Curve -- Classification Models"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_6_classification_ROC_comparison.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 120
# ============================================================
# 02.6.13 -- PRECISION-RECALL COMPARISON
# ============================================================

xgb_precision_values, xgb_recall_values, _ = (
    precision_recall_curve(
        y_test_classification,
        xgb_test_probability
    )
)


rf_precision_values, rf_recall_values, _ = (
    precision_recall_curve(
        y_test_classification,
        rf_test_probability
    )
)


logistic_precision_values, logistic_recall_values, _ = (
    precision_recall_curve(
        y_test_classification,
        logistic_test_probability
    )
)


xgb_average_precision = (
    average_precision_score(
        y_test_classification,
        xgb_test_probability
    )
)


plt.figure(
    figsize=(9, 8)
)


plt.plot(
    logistic_recall_values,
    logistic_precision_values,
    linewidth=2,
    label=(
        f"Logistic Regression "
        f"(AP = "
        f"{average_precision:.4f})"
    )
)


plt.plot(
    rf_recall_values,
    rf_precision_values,
    linewidth=2,
    label=(
        f"Random Forest "
        f"(AP = "
        f"{rf_average_precision:.4f})"
    )
)


plt.plot(
    xgb_recall_values,
    xgb_precision_values,
    linewidth=2,
    label=(
        f"XGBoost "
        f"(AP = "
        f"{xgb_average_precision:.4f})"
    )
)


plt.xlabel(
    "Recall"
)


plt.ylabel(
    "Precision"
)


plt.title(
    "Precision-Recall Curve -- Classification Models"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_6_classification_precision_recall_comparison.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 121
# ============================================================
# 02.6.14 -- XGBOOST PROBABILITY DISTRIBUTION
# ============================================================

plt.figure(
    figsize=(11, 6)
)


plt.hist(
    xgb_test_probability[
        y_test_classification.values == 0
    ],
    bins=30,
    alpha=0.65,
    label="Actual Direction = 0"
)


plt.hist(
    xgb_test_probability[
        y_test_classification.values == 1
    ],
    bins=30,
    alpha=0.65,
    label="Actual Direction = 1"
)


plt.axvline(
    0.50,
    linestyle="--",
    linewidth=1.5,
    label="Threshold = 0.50"
)


plt.xlabel(
    "Predicted P(SPY Next-Day Return > 0)"
)


plt.ylabel(
    "Frequency"
)


plt.title(
    "XGBoost -- Predicted Probability Distribution"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_6_xgboost_probability_distribution.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 122
# ============================================================
# 02.6.15 -- PROBABILITY THROUGH TIME
# ============================================================

plt.figure(
    figsize=(14, 7)
)


plt.plot(
    y_test_classification.index,
    xgb_test_probability,
    linewidth=1
)


plt.axhline(
    0.50,
    linestyle="--",
    linewidth=1.5,
    label="0.50 Threshold"
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "P(SPY Next-Day Return > 0)"
)


plt.title(
    "XGBoost -- Predicted Probability Through Time"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_6_xgboost_probability_through_time.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 123
# ============================================================
# 02.6.16 -- FEATURE IMPORTANCE
# ============================================================

xgb_classification_importance = pd.DataFrame({

    "Feature":
        feature_columns,

    "Importance":
        xgb_classifier.feature_importances_
})


xgb_classification_importance = (
    xgb_classification_importance
    .sort_values(
        "Importance",
        ascending=False
    )
)


print("=" * 80)
print("TOP XGBOOST CLASSIFICATION FEATURES")
print("=" * 80)


print(
    xgb_classification_importance
    .head(25)
    .round(6)
    .to_string(index=False)
)


xgb_classification_importance.to_csv(
    RESULTS_02_DIR /
    "02_6_xgboost_classification_feature_importance.csv",
    index=False
)


# Notebook cell 124
# ============================================================
# 02.6.17 -- FEATURE IMPORTANCE PLOT
# ============================================================

top_xgb_classification_features = (
    xgb_classification_importance
    .head(20)
    .sort_values(
        "Importance"
    )
)


plt.figure(
    figsize=(11, 8)
)


plt.barh(
    range(
        len(
            top_xgb_classification_features
        )
    ),
    top_xgb_classification_features[
        "Importance"
    ]
)


plt.yticks(
    range(
        len(
            top_xgb_classification_features
        )
    ),
    top_xgb_classification_features[
        "Feature"
    ]
)


plt.xlabel(
    "XGBoost Feature Importance"
)


plt.title(
    "Top 20 XGBoost Classification Features"
)


plt.grid(
    axis="x",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_6_xgboost_classification_feature_importance.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 125
# ============================================================
# 02.6.18 -- TRAIN / VALIDATION / TEST COMPARISON
# ============================================================

xgb_accuracy_by_split = pd.DataFrame({

    "Dataset": [
        "Train",
        "Validation",
        "Test"
    ],

    "Accuracy": [

        xgb_train_classification_metrics[
            "Accuracy"
        ],

        xgb_validation_classification_metrics[
            "Accuracy"
        ],

        xgb_test_classification_metrics[
            "Accuracy"
        ]
    ],

    "ROC_AUC": [

        xgb_train_classification_metrics[
            "ROC_AUC"
        ],

        xgb_validation_classification_metrics[
            "ROC_AUC"
        ],

        xgb_test_classification_metrics[
            "ROC_AUC"
        ]
    ]
})


print(
    xgb_accuracy_by_split
    .round(6)
    .to_string(index=False)
)


# Notebook cell 126
# ============================================================
# 02.6.19 -- PERFORMANCE BY DATA SPLIT
# ============================================================

plt.figure(
    figsize=(10, 6)
)


x = np.arange(3)


accuracy_values = (
    xgb_accuracy_by_split[
        "Accuracy"
    ].values
)


roc_auc_values = (
    xgb_accuracy_by_split[
        "ROC_AUC"
    ].values
)


width = 0.35


plt.bar(
    x - width / 2,
    accuracy_values,
    width,
    label="Accuracy"
)


plt.bar(
    x + width / 2,
    roc_auc_values,
    width,
    label="ROC-AUC"
)


plt.xticks(
    x,
    ["Train", "Validation", "Test"]
)


plt.ylabel(
    "Score"
)


plt.title(
    "XGBoost Classification -- Performance Across Data Splits"
)


plt.legend()


plt.grid(
    axis="y",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_6_xgboost_train_validation_test.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 127
# ============================================================
# 02.6.20 -- CLASSIFICATION REPORT
# ============================================================

print("=" * 80)
print("XGBOOST -- TEST CLASSIFICATION REPORT")
print("=" * 80)


print(
    classification_report(
        y_test_classification,
        xgb_test_prediction,
        target_names=[
            "Non-Positive Return",
            "Positive Return"
        ],
        digits=4,
        zero_division=0
    )
)


# Notebook cell 128
# ============================================================
# 02.6.21 -- SAVE XGBOOST CLASSIFICATION PREDICTIONS
# ============================================================

xgb_classification_predictions = pd.DataFrame({

    "Actual_Direction":
        y_test_classification.values,

    "XGBoost_Probability":
        xgb_test_probability,

    "XGBoost_Prediction":
        xgb_test_prediction,

    "Actual_Return":
        y_test_regression.values

}, index=y_test_classification.index)


xgb_classification_predictions.to_csv(
    RESULTS_02_DIR /
    "02_6_xgboost_classification_predictions.csv"
)


print(
    " XGBoost classification predictions saved."
)


# Notebook cell 129
# ============================================================
# 02.6.22 -- SAVE RESULTS
# ============================================================

xgb_classification_metrics.to_csv(
    RESULTS_02_DIR /
    "02_6_xgboost_classification_metrics.csv",
    index=False
)


xgb_classification_comparison.to_csv(
    RESULTS_02_DIR /
    "02_6_classification_model_comparison.csv",
    index=False
)


print(
    " XGBoost classification metrics saved."
)


# Notebook cell 130
# ============================================================
# 02.6.23 -- FINAL SUMMARY
# ============================================================

xgb_classification_summary = pd.DataFrame({

    "Model": [
        "XGBoost Classification"
    ],

    "Test_Accuracy": [
        xgb_test_classification_metrics[
            "Accuracy"
        ]
    ],

    "Test_Precision": [
        xgb_test_classification_metrics[
            "Precision"
        ]
    ],

    "Test_Recall": [
        xgb_test_classification_metrics[
            "Recall"
        ]
    ],

    "Test_F1": [
        xgb_test_classification_metrics[
            "F1"
        ]
    ],

    "Test_ROC_AUC": [
        xgb_test_classification_metrics[
            "ROC_AUC"
        ]
    ],

    "Test_Average_Precision": [
        xgb_test_classification_metrics[
            "Average_Precision"
        ]
    ],

    "Test_Log_Loss": [
        xgb_test_classification_metrics[
            "Log_Loss"
        ]
    ],

    "Test_Brier_Score": [
        xgb_test_classification_metrics[
            "Brier_Score"
        ]
    ]
})


print("=" * 80)
print("02.6 -- XGBOOST CLASSIFICATION RESULTS")
print("=" * 80)


print(
    xgb_classification_summary
    .round(6)
    .to_string(index=False)
)


xgb_classification_summary.to_csv(
    RESULTS_02_DIR /
    "02_6_xgboost_classification_summary.csv",
    index=False
)


# Notebook cell 131
# ============================================================
# 02.6.24 -- CLASSIFICATION LEADERBOARD
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- CURRENT CLASSIFICATION LEADERBOARD")
print("=" * 80)


print(
    xgb_classification_comparison
    .round(6)
    .to_string(index=False)
)


print("\n")
print("=" * 80)
print("02.6 COMPLETE")
print("=" * 80)


# Notebook cell 132
# ============================================================
# FinSight -- 02.7
# HYPERPARAMETER TUNING
#
# IMPORTANT:
# Test set is NOT used for hyperparameter selection.
#
# Training set:
#     fit candidate models
#
# Validation set:
#     select best hyperparameters
#
# Test set:
#     final out-of-sample evaluation
# ============================================================

from sklearn.model_selection import ParameterGrid

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBRegressor
from xgboost import XGBClassifier


print("=" * 80)
print("02.7 -- HYPERPARAMETER TUNING")
print("=" * 80)


# Notebook cell 133
# ============================================================
# 02.7.2 -- RESULT CONTAINERS
# ============================================================

tuning_results = {}

print(" Tuning result containers created.")


# Notebook cell 134
# ============================================================
# 02.7.3 -- LOGISTIC REGRESSION TUNING
# ============================================================

logistic_parameter_grid = {

    "C": [
        0.001,
        0.01,
        0.1,
        1.0,
        10.0,
        100.0
    ],

    "solver": [
        "lbfgs"
    ],

    "max_iter": [
        2000
    ]
}


logistic_tuning_results = []


for params in ParameterGrid(
    logistic_parameter_grid
):

    model = LogisticRegression(
        **params,
        random_state=42
    )


    model.fit(
        X_train_logistic,
        y_train_classification
    )


    validation_probability = (
        model.predict_proba(
            X_validation_logistic
        )[:, 1]
    )


    validation_prediction = (
        validation_probability >= 0.50
    ).astype(int)


    metrics = (
        calculate_classification_metrics(
            y_validation_classification,
            validation_prediction,
            validation_probability
        )
    )


    logistic_tuning_results.append({

        "C": params["C"],

        "Accuracy":
            metrics["Accuracy"],

        "Precision":
            metrics["Precision"],

        "Recall":
            metrics["Recall"],

        "F1":
            metrics["F1"],

        "ROC_AUC":
            metrics["ROC_AUC"],

        "Average_Precision":
            metrics["Average_Precision"],

        "Log_Loss":
            metrics["Log_Loss"],

        "Brier_Score":
            metrics["Brier_Score"]
    })


logistic_tuning_table = pd.DataFrame(
    logistic_tuning_results
)


print("=" * 80)
print("LOGISTIC REGRESSION -- VALIDATION TUNING")
print("=" * 80)


print(
    logistic_tuning_table
    .sort_values(
        "ROC_AUC",
        ascending=False
    )
    .round(6)
    .to_string(index=False)
)


# Notebook cell 135
# ============================================================
# 02.7.4 -- BEST LOGISTIC REGRESSION
# ============================================================

best_logistic_row = (
    logistic_tuning_table
    .sort_values(
        "ROC_AUC",
        ascending=False
    )
    .iloc[0]
)


best_logistic_C = (
    best_logistic_row["C"]
)


print("=" * 80)
print("BEST LOGISTIC REGRESSION CONFIGURATION")
print("=" * 80)


print(
    "Best C:",
    best_logistic_C
)


print(
    "Validation ROC-AUC:",
    round(
        best_logistic_row["ROC_AUC"],
        6
    )
)


# Notebook cell 136
# ============================================================
# 02.7.5-- TUNED LOGISTIC REGRESSION
# ============================================================

tuned_logistic_model = LogisticRegression(

    C=best_logistic_C,

    solver="lbfgs",

    max_iter=2000,

    random_state=42
)


tuned_logistic_model.fit(
    X_train_logistic,
    y_train_classification
)


tuned_logistic_test_probability = (
    tuned_logistic_model
    .predict_proba(
        X_test_logistic
    )[:, 1]
)


tuned_logistic_test_prediction = (
    tuned_logistic_test_probability >= 0.50
).astype(int)


tuned_logistic_test_metrics = (
    calculate_classification_metrics(
        y_test_classification,
        tuned_logistic_test_prediction,
        tuned_logistic_test_probability
    )
)


print(" Tuned Logistic Regression evaluated on test.")


# Notebook cell 137
# ============================================================
# 02.7.6 -- RANDOM FOREST REGRESSION TUNING
# ============================================================

rf_regression_parameter_grid = {

    "n_estimators": [
        200,
        400
    ],

    "max_depth": [
        5,
        10,
        None
    ],

    "min_samples_leaf": [
        5,
        10,
        20
    ],

    "max_features": [
        "sqrt",
        1.0
    ]
}


rf_regression_tuning_results = []


for params in ParameterGrid(
    rf_regression_parameter_grid
):

    model = RandomForestRegressor(

        **params,

        random_state=42,

        n_jobs=-1
    )


    model.fit(
        X_train,
        y_train_regression
    )


    validation_prediction = (
        model.predict(
            X_validation
        )
    )


    metrics = (
        calculate_regression_metrics(
            y_validation_regression,
            validation_prediction
        )
    )


    rf_regression_tuning_results.append({

        "n_estimators":
            params["n_estimators"],

        "max_depth":
            params["max_depth"],

        "min_samples_leaf":
            params["min_samples_leaf"],

        "max_features":
            params["max_features"],

        "MAE":
            metrics["MAE"],

        "RMSE":
            metrics["RMSE"],

        "R2":
            metrics["R2"],

        "Actual_Predicted_Correlation":
            metrics[
                "Actual_Predicted_Correlation"
            ]
    })


rf_regression_tuning_table = pd.DataFrame(
    rf_regression_tuning_results
)


print("=" * 80)
print("RANDOM FOREST REGRESSION -- VALIDATION TUNING")
print("=" * 80)


print(
    rf_regression_tuning_table
    .sort_values(
        "RMSE"
    )
    .head(15)
    .round(8)
    .to_string(index=False)
)


# Notebook cell 138
# ============================================================
# 02.7.7 -- BEST RANDOM FOREST REGRESSION
# ============================================================

best_rf_regression_row = (
    rf_regression_tuning_table
    .sort_values(
        "RMSE"
    )
    .iloc[0]
)


best_rf_regression_params = {

    "n_estimators":
        int(
            best_rf_regression_row[
                "n_estimators"
            ]
        ),

    "max_depth":
        (
            None
            if pd.isna(
                best_rf_regression_row[
                    "max_depth"
                ]
            )
            else int(
                best_rf_regression_row[
                    "max_depth"
                ]
            )
        ),

    "min_samples_leaf":
        int(
            best_rf_regression_row[
                "min_samples_leaf"
            ]
        ),

    "max_features":
        best_rf_regression_row[
            "max_features"
        ]
}


print("=" * 80)
print("BEST RANDOM FOREST REGRESSION")
print("=" * 80)


print(
    best_rf_regression_params
)


print(
    "\nValidation RMSE:",
    round(
        best_rf_regression_row["RMSE"],
        8
    )
)


# Notebook cell 139
# ============================================================
# 02.7.8 -- TUNED RANDOM FOREST REGRESSION
# ============================================================

tuned_rf_regressor = RandomForestRegressor(

    **best_rf_regression_params,

    random_state=42,

    n_jobs=-1
)


tuned_rf_regressor.fit(
    X_train,
    y_train_regression
)


tuned_rf_test_pred = (
    tuned_rf_regressor
    .predict(
        X_test
    )
)


tuned_rf_test_metrics = (
    calculate_regression_metrics(
        y_test_regression,
        tuned_rf_test_pred
    )
)


print("=" * 80)
print("TUNED RANDOM FOREST REGRESSION -- TEST")
print("=" * 80)


print(
    pd.DataFrame([
        tuned_rf_test_metrics
    ])
    .round(8)
    .to_string(index=False)
)


# Notebook cell 140
# ============================================================
# 02.7.9 -- RANDOM FOREST CLASSIFICATION TUNING
# ============================================================

rf_classification_parameter_grid = {

    "n_estimators": [
        200,
        400
    ],

    "max_depth": [
        5,
        10,
        None
    ],

    "min_samples_leaf": [
        5,
        10,
        20
    ],

    "max_features": [
        "sqrt",
        1.0
    ]
}


rf_classification_tuning_results = []


for params in ParameterGrid(
    rf_classification_parameter_grid
):

    model = RandomForestClassifier(

        **params,

        class_weight="balanced",

        random_state=42,

        n_jobs=-1
    )


    model.fit(
        X_train,
        y_train_classification
    )


    validation_probability = (
        model.predict_proba(
            X_validation
        )[:, 1]
    )


    validation_prediction = (
        validation_probability >= 0.50
    ).astype(int)


    metrics = (
        calculate_classification_metrics(
            y_validation_classification,
            validation_prediction,
            validation_probability
        )
    )


    rf_classification_tuning_results.append({

        "n_estimators":
            params["n_estimators"],

        "max_depth":
            params["max_depth"],

        "min_samples_leaf":
            params["min_samples_leaf"],

        "max_features":
            params["max_features"],

        "Accuracy":
            metrics["Accuracy"],

        "Precision":
            metrics["Precision"],

        "Recall":
            metrics["Recall"],

        "F1":
            metrics["F1"],

        "ROC_AUC":
            metrics["ROC_AUC"],

        "Average_Precision":
            metrics["Average_Precision"],

        "Log_Loss":
            metrics["Log_Loss"],

        "Brier_Score":
            metrics["Brier_Score"]
    })


rf_classification_tuning_table = pd.DataFrame(
    rf_classification_tuning_results
)


print("=" * 80)
print("RANDOM FOREST CLASSIFICATION -- VALIDATION TUNING")
print("=" * 80)


print(
    rf_classification_tuning_table
    .sort_values(
        "ROC_AUC",
        ascending=False
    )
    .head(15)
    .round(6)
    .to_string(index=False)
)


# Notebook cell 141
# ============================================================
# 02.7.10 -- BEST RANDOM FOREST CLASSIFICATION
# ============================================================

best_rf_classification_row = (
    rf_classification_tuning_table
    .sort_values(
        "ROC_AUC",
        ascending=False
    )
    .iloc[0]
)


best_rf_classification_params = {

    "n_estimators":
        int(
            best_rf_classification_row[
                "n_estimators"
            ]
        ),

    "max_depth":
        (
            None
            if pd.isna(
                best_rf_classification_row[
                    "max_depth"
                ]
            )
            else int(
                best_rf_classification_row[
                    "max_depth"
                ]
            )
        ),

    "min_samples_leaf":
        int(
            best_rf_classification_row[
                "min_samples_leaf"
            ]
        ),

    "max_features":
        best_rf_classification_row[
            "max_features"
        ]
}


print("=" * 80)
print("BEST RANDOM FOREST CLASSIFICATION")
print("=" * 80)


print(
    best_rf_classification_params
)


print(
    "\nValidation ROC-AUC:",
    round(
        best_rf_classification_row[
            "ROC_AUC"
        ],
        6
    )
)


# Notebook cell 142
# ============================================================
# 02.7.11 -- TUNED RANDOM FOREST CLASSIFICATION
# ============================================================

tuned_rf_classifier = RandomForestClassifier(

    **best_rf_classification_params,

    class_weight="balanced",

    random_state=42,

    n_jobs=-1
)


tuned_rf_classifier.fit(
    X_train,
    y_train_classification
)


tuned_rf_test_probability = (
    tuned_rf_classifier
    .predict_proba(
        X_test
    )[:, 1]
)


tuned_rf_test_prediction = (
    tuned_rf_test_probability >= 0.50
).astype(int)


tuned_rf_classification_test_metrics = (
    calculate_classification_metrics(
        y_test_classification,
        tuned_rf_test_prediction,
        tuned_rf_test_probability
    )
)


print("=" * 80)
print("TUNED RANDOM FOREST CLASSIFICATION -- TEST")
print("=" * 80)


print(
    pd.DataFrame([
        tuned_rf_classification_test_metrics
    ])
    .round(6)
    .to_string(index=False)
)


# Notebook cell 143
# ============================================================
# 02.7.12 -- XGBOOST REGRESSION TUNING
# ============================================================

xgb_regression_parameter_grid = {

    "n_estimators": [
        300,
        500,
        800
    ],

    "learning_rate": [
        0.01,
        0.03,
        0.05
    ],

    "max_depth": [
        2,
        3,
        4
    ],

    "min_child_weight": [
        5,
        10
    ],

    "subsample": [
        0.8,
        1.0
    ],

    "colsample_bytree": [
        0.8,
        1.0
    ]
}


# Notebook cell 144
# ============================================================
# 02.7.13 -- RANDOMIZED XGBOOST REGRESSION SEARCH
# ============================================================

all_xgb_regression_params = list(
    ParameterGrid(
        xgb_regression_parameter_grid
    )
)


rng = np.random.default_rng(42)


number_of_xgb_regression_trials = min(
    30,
    len(
        all_xgb_regression_params
    )
)


selected_xgb_regression_params = (
    rng.choice(
        len(
            all_xgb_regression_params
        ),
        size=number_of_xgb_regression_trials,
        replace=False
    )
)


xgb_regression_tuning_results = []


for trial_number, index in enumerate(
    selected_xgb_regression_params,
    start=1
):

    params = (
        all_xgb_regression_params[
            index
        ]
    )


    model = XGBRegressor(

        **params,

        reg_alpha=0.0,

        reg_lambda=1.0,

        objective="reg:squarederror",

        eval_metric="rmse",

        random_state=42,

        n_jobs=-1
    )


    model.fit(
        X_train,
        y_train_regression
    )


    validation_prediction = (
        model.predict(
            X_validation
        )
    )


    metrics = (
        calculate_regression_metrics(
            y_validation_regression,
            validation_prediction
        )
    )


    xgb_regression_tuning_results.append({

        "Trial":
            trial_number,

        **params,

        "MAE":
            metrics["MAE"],

        "RMSE":
            metrics["RMSE"],

        "R2":
            metrics["R2"],

        "Actual_Predicted_Correlation":
            metrics[
                "Actual_Predicted_Correlation"
            ]
    })


    print(
        f"Completed trial "
        f"{trial_number}/"
        f"{number_of_xgb_regression_trials}"
    )


xgb_regression_tuning_table = pd.DataFrame(
    xgb_regression_tuning_results
)


print("\n")
print("=" * 80)
print("XGBOOST REGRESSION -- BEST VALIDATION RESULTS")
print("=" * 80)


print(
    xgb_regression_tuning_table
    .sort_values(
        "RMSE"
    )
    .head(10)
    .round(8)
    .to_string(index=False)
)


# Notebook cell 145
# ============================================================
# 02.7.14 -- BEST XGBOOST REGRESSION
# ============================================================

best_xgb_regression_row = (
    xgb_regression_tuning_table
    .sort_values(
        "RMSE"
    )
    .iloc[0]
)


xgb_regression_tuned_params = {

    "n_estimators":
        int(
            best_xgb_regression_row[
                "n_estimators"
            ]
        ),

    "learning_rate":
        float(
            best_xgb_regression_row[
                "learning_rate"
            ]
        ),

    "max_depth":
        int(
            best_xgb_regression_row[
                "max_depth"
            ]
        ),

    "min_child_weight":
        int(
            best_xgb_regression_row[
                "min_child_weight"
            ]
        ),

    "subsample":
        float(
            best_xgb_regression_row[
                "subsample"
            ]
        ),

    "colsample_bytree":
        float(
            best_xgb_regression_row[
                "colsample_bytree"
            ]
        )
}


print("=" * 80)
print("BEST XGBOOST REGRESSION CONFIGURATION")
print("=" * 80)


print(
    xgb_regression_tuned_params
)


print(
    "\nValidation RMSE:",
    round(
        best_xgb_regression_row[
            "RMSE"
        ],
        8
    )
)


# Notebook cell 146
# ============================================================
# 02.7.15 -- TUNED XGBOOST REGRESSION
# ============================================================

tuned_xgb_regressor = XGBRegressor(

    **xgb_regression_tuned_params,

    reg_alpha=0.0,

    reg_lambda=1.0,

    objective="reg:squarederror",

    eval_metric="rmse",

    random_state=42,

    n_jobs=-1
)


tuned_xgb_regressor.fit(
    X_train,
    y_train_regression
)


tuned_xgb_test_pred = (
    tuned_xgb_regressor
    .predict(
        X_test
    )
)


tuned_xgb_test_metrics = (
    calculate_regression_metrics(
        y_test_regression,
        tuned_xgb_test_pred
    )
)


print("=" * 80)
print("TUNED XGBOOST REGRESSION -- TEST")
print("=" * 80)


print(
    pd.DataFrame([
        tuned_xgb_test_metrics
    ])
    .round(8)
    .to_string(index=False)
)


# Notebook cell 147
# ============================================================
# 02.7.16 -- XGBOOST CLASSIFICATION TUNING
# ============================================================

xgb_classification_parameter_grid = {

    "n_estimators": [
        300,
        500,
        800
    ],

    "learning_rate": [
        0.01,
        0.03,
        0.05
    ],

    "max_depth": [
        2,
        3,
        4
    ],

    "min_child_weight": [
        5,
        10
    ],

    "subsample": [
        0.8,
        1.0
    ],

    "colsample_bytree": [
        0.8,
        1.0
    ]
}


all_xgb_classification_params = list(
    ParameterGrid(
        xgb_classification_parameter_grid
    )
)


rng = np.random.default_rng(42)


number_of_xgb_classification_trials = min(
    30,
    len(
        all_xgb_classification_params
    )
)


selected_xgb_classification_params = (
    rng.choice(
        len(
            all_xgb_classification_params
        ),
        size=number_of_xgb_classification_trials,
        replace=False
    )
)


xgb_classification_tuning_results = []


for trial_number, index in enumerate(
    selected_xgb_classification_params,
    start=1
):

    params = (
        all_xgb_classification_params[
            index
        ]
    )


    model = XGBClassifier(

        **params,

        reg_alpha=0.0,

        reg_lambda=1.0,

        objective="binary:logistic",

        eval_metric="logloss",

        random_state=42,

        n_jobs=-1
    )


    model.fit(
        X_train,
        y_train_classification
    )


    validation_probability = (
        model.predict_proba(
            X_validation
        )[:, 1]
    )


    validation_prediction = (
        validation_probability >= 0.50
    ).astype(int)


    metrics = (
        calculate_classification_metrics(
            y_validation_classification,
            validation_prediction,
            validation_probability
        )
    )


    xgb_classification_tuning_results.append({

        "Trial":
            trial_number,

        **params,

        "Accuracy":
            metrics["Accuracy"],

        "Precision":
            metrics["Precision"],

        "Recall":
            metrics["Recall"],

        "F1":
            metrics["F1"],

        "ROC_AUC":
            metrics["ROC_AUC"],

        "Average_Precision":
            metrics["Average_Precision"],

        "Log_Loss":
            metrics["Log_Loss"],

        "Brier_Score":
            metrics["Brier_Score"]
    })


    print(
        f"Completed trial "
        f"{trial_number}/"
        f"{number_of_xgb_classification_trials}"
    )


xgb_classification_tuning_table = pd.DataFrame(
    xgb_classification_tuning_results
)


print("\n")
print("=" * 80)
print("XGBOOST CLASSIFICATION -- BEST VALIDATION RESULTS")
print("=" * 80)


print(
    xgb_classification_tuning_table
    .sort_values(
        "ROC_AUC",
        ascending=False
    )
    .head(10)
    .round(6)
    .to_string(index=False)
)


# Notebook cell 148
# ============================================================
# 02.7.17 -- BEST XGBOOST CLASSIFICATION
# ============================================================

best_xgb_classification_row = (
    xgb_classification_tuning_table
    .sort_values(
        "ROC_AUC",
        ascending=False
    )
    .iloc[0]
)


xgb_classification_tuned_params = {

    "n_estimators":
        int(
            best_xgb_classification_row[
                "n_estimators"
            ]
        ),

    "learning_rate":
        float(
            best_xgb_classification_row[
                "learning_rate"
            ]
        ),

    "max_depth":
        int(
            best_xgb_classification_row[
                "max_depth"
            ]
        ),

    "min_child_weight":
        int(
            best_xgb_classification_row[
                "min_child_weight"
            ]
        ),

    "subsample":
        float(
            best_xgb_classification_row[
                "subsample"
            ]
        ),

    "colsample_bytree":
        float(
            best_xgb_classification_row[
                "colsample_bytree"
            ]
        )
}


print("=" * 80)
print("BEST XGBOOST CLASSIFICATION CONFIGURATION")
print("=" * 80)


print(
    xgb_classification_tuned_params
)


print(
    "\nValidation ROC-AUC:",
    round(
        best_xgb_classification_row[
            "ROC_AUC"
        ],
        6
    )
)


# Notebook cell 149
# ============================================================
# 02.7.18 -- TUNED XGBOOST CLASSIFICATION
# ============================================================

tuned_xgb_classifier = XGBClassifier(

    **xgb_classification_tuned_params,

    reg_alpha=0.0,

    reg_lambda=1.0,

    objective="binary:logistic",

    eval_metric="logloss",

    random_state=42,

    n_jobs=-1
)


tuned_xgb_classifier.fit(
    X_train,
    y_train_classification
)


tuned_xgb_test_probability = (
    tuned_xgb_classifier
    .predict_proba(
        X_test
    )[:, 1]
)


tuned_xgb_test_prediction = (
    tuned_xgb_test_probability >= 0.50
).astype(int)


tuned_xgb_classification_test_metrics = (
    calculate_classification_metrics(
        y_test_classification,
        tuned_xgb_test_prediction,
        tuned_xgb_test_probability
    )
)


print("=" * 80)
print("TUNED XGBOOST CLASSIFICATION -- TEST")
print("=" * 80)


print(
    pd.DataFrame([
        tuned_xgb_classification_test_metrics
    ])
    .round(6)
    .to_string(index=False)
)


# Notebook cell 150
# ============================================================
# 02.7.19 -- SAVE TUNING RESULTS
# ============================================================

logistic_tuning_table.to_csv(
    RESULTS_02_DIR /
    "02_7_logistic_tuning_results.csv",
    index=False
)


rf_regression_tuning_table.to_csv(
    RESULTS_02_DIR /
    "02_7_random_forest_regression_tuning_results.csv",
    index=False
)


rf_classification_tuning_table.to_csv(
    RESULTS_02_DIR /
    "02_7_random_forest_classification_tuning_results.csv",
    index=False
)


xgb_regression_tuning_table.to_csv(
    RESULTS_02_DIR /
    "02_7_xgboost_regression_tuning_results.csv",
    index=False
)


xgb_classification_tuning_table.to_csv(
    RESULTS_02_DIR /
    "02_7_xgboost_classification_tuning_results.csv",
    index=False
)


print(
    " All hyperparameter tuning results saved."
)


# Notebook cell 151
# ============================================================
# 02.7.20 -- TUNED REGRESSION LEADERBOARD
# ============================================================


tuned_rf_test_metrics = (
    calculate_regression_metrics(
        y_test_regression,
        tuned_rf_test_pred
    )
)


tuned_xgb_test_metrics = (
    calculate_regression_metrics(
        y_test_regression,
        tuned_xgb_test_pred
    )
)

tuned_regression_leaderboard = pd.DataFrame({

    "Model": [

        "Original Random Forest",

        "Tuned Random Forest",

        "Original XGBoost",

        "Tuned XGBoost"
    ],

    "MAE": [

        rf_test_metrics["MAE"],

        tuned_rf_test_metrics["MAE"],

        xgb_test_metrics["MAE"],

        tuned_xgb_test_metrics["MAE"]
    ],

    "RMSE": [

        rf_test_metrics["RMSE"],

        tuned_rf_test_metrics["RMSE"],

        xgb_test_metrics["RMSE"],

        tuned_xgb_test_metrics["RMSE"]
    ],

    "R2": [

        rf_test_metrics["R2"],

        tuned_rf_test_metrics["R2"],

        xgb_test_metrics["R2"],

        tuned_xgb_test_metrics["R2"]
    ],

    "Correlation": [

        rf_test_metrics[
            "Actual_Predicted_Correlation"
        ],

        tuned_rf_test_metrics[
            "Actual_Predicted_Correlation"
        ],

        xgb_test_metrics[
            "Actual_Predicted_Correlation"
        ],

        tuned_xgb_test_metrics[
            "Actual_Predicted_Correlation"
        ]
    ]
})
print("=" * 80)
print("TUNED REGRESSION LEADERBOARD")
print("=" * 80)


print(
    tuned_regression_leaderboard
    .round(8)
    .to_string(index=False)
)


tuned_regression_leaderboard.to_csv(
    RESULTS_02_DIR /
    "02_7_tuned_regression_leaderboard.csv",
    index=False
)


# Notebook cell 152
# ============================================================
# 02.7.21 -- TUNED CLASSIFICATION LEADERBOARD
# ============================================================


tuned_classification_leaderboard = pd.DataFrame({

    "Model": [

        "Original Logistic Regression",

        "Tuned Logistic Regression",

        "Original Random Forest",

        "Tuned Random Forest",

        "Original XGBoost",

        "Tuned XGBoost"
    ],

    "Accuracy": [

        logistic_test_metrics[
            "Accuracy"
        ],

        tuned_logistic_test_metrics[
            "Accuracy"
        ],

        rf_test_classification_metrics[
            "Accuracy"
        ],

        tuned_rf_classification_test_metrics[
            "Accuracy"
        ],

        xgb_test_classification_metrics[
            "Accuracy"
        ],

        tuned_xgb_classification_test_metrics[
            "Accuracy"
        ]
    ],

    "F1": [

        logistic_test_metrics[
            "F1"
        ],

        tuned_logistic_test_metrics[
            "F1"
        ],

        rf_test_classification_metrics[
            "F1"
        ],

        tuned_rf_classification_test_metrics[
            "F1"
        ],

        xgb_test_classification_metrics[
            "F1"
        ],

        tuned_xgb_classification_test_metrics[
            "F1"
        ]
    ],

    "ROC_AUC": [

        logistic_test_metrics[
            "ROC_AUC"
        ],

        tuned_logistic_test_metrics[
            "ROC_AUC"
        ],

        rf_test_classification_metrics[
            "ROC_AUC"
        ],

        tuned_rf_classification_test_metrics[
            "ROC_AUC"
        ],

        xgb_test_classification_metrics[
            "ROC_AUC"
        ],

        tuned_xgb_classification_test_metrics[
            "ROC_AUC"
        ]
    ],

    "Average_Precision": [

        logistic_test_metrics[
            "Average_Precision"
        ],

        tuned_logistic_test_metrics[
            "Average_Precision"
        ],

        rf_test_classification_metrics[
            "Average_Precision"
        ],

        tuned_rf_classification_test_metrics[
            "Average_Precision"
        ],

        xgb_test_classification_metrics[
            "Average_Precision"
        ],

        tuned_xgb_classification_test_metrics[
            "Average_Precision"
        ]
    ],

    "Log_Loss": [

        logistic_test_metrics[
            "Log_Loss"
        ],

        tuned_logistic_test_metrics[
            "Log_Loss"
        ],

        rf_test_classification_metrics[
            "Log_Loss"
        ],

        tuned_rf_classification_test_metrics[
            "Log_Loss"
        ],

        xgb_test_classification_metrics[
            "Log_Loss"
        ],

        tuned_xgb_classification_test_metrics[
            "Log_Loss"
        ]
    ]
})


print("=" * 80)
print("TUNED CLASSIFICATION LEADERBOARD")
print("=" * 80)


print(
    tuned_classification_leaderboard
    .round(6)
    .to_string(index=False)
)


tuned_classification_leaderboard.to_csv(
    RESULTS_02_DIR /
    "02_7_tuned_classification_leaderboard.csv",
    index=False
)


# Notebook cell 153
# ============================================================
# 02.7.22 -- SELECTED HYPERPARAMETERS
# ============================================================

selected_hyperparameters = {

    "Logistic_Regression": {
        "C": best_logistic_C
    },

    "Random_Forest_Regression":
        best_rf_regression_params,

    "Random_Forest_Classification":
        best_rf_classification_params,

    "XGBoost_Regression":
        xgb_regression_tuned_params,

    "XGBoost_Classification":
        xgb_classification_tuned_params
}


selected_hyperparameters_table = pd.DataFrame({

    "Model": [
        "Logistic Regression",
        "Random Forest Regression",
        "Random Forest Classification",
        "XGBoost Regression",
        "XGBoost Classification"
    ],

    "Selected_Parameters": [

        str(
            selected_hyperparameters[
                "Logistic_Regression"
            ]
        ),

        str(
            selected_hyperparameters[
                "Random_Forest_Regression"
            ]
        ),

        str(
            selected_hyperparameters[
                "Random_Forest_Classification"
            ]
        ),

        str(
            selected_hyperparameters[
                "XGBoost_Regression"
            ]
        ),

        str(
            selected_hyperparameters[
                "XGBoost_Classification"
            ]
        )
    ]
})


selected_hyperparameters_table.to_csv(
    RESULTS_02_DIR /
    "02_7_selected_hyperparameters.csv",
    index=False
)


print(
    selected_hyperparameters_table
    .to_string(index=False)
)


# Notebook cell 154
# ============================================================
# 02.7.23 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("02.7 -- HYPERPARAMETER TUNING COMPLETE")
print("=" * 80)


print("\nRegression:")

print(
    tuned_regression_leaderboard
    .round(8)
    .to_string(index=False)
)


print("\nClassification:")

print(
    tuned_classification_leaderboard
    .round(6)
    .to_string(index=False)
)


print("\n")
print("IMPORTANT:")
print(
    "Hyperparameters were selected using the validation set."
)


print(
    "The test set was used only after model selection."
)


print("\nNext:")
print(
    "02.8 -- Time-Series Cross-Validation"
)


# Notebook cell 155
# ============================================================
# FinSight -- 02.8
# TIME-SERIES CROSS-VALIDATION
#
#
#
# The TEST set remains untouched.
#
# Cross-validation is performed ONLY on the training data.
#
# This preserves:
#
#        PAST ---------------> FUTURE
#
# ============================================================

from sklearn.model_selection import TimeSeriesSplit

from sklearn.base import clone

from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBRegressor
from xgboost import XGBClassifier


print("=" * 80)
print("02.8 -- TIME-SERIES CROSS-VALIDATION")
print("=" * 80)


# Notebook cell 156
# ============================================================
# 02.8.2-- TIME-SERIES CV CONFIGURATION
# ============================================================

N_SPLITS = 5


tscv = TimeSeriesSplit(
    n_splits=N_SPLITS
)


print(
    "Number of CV folds:",
    N_SPLITS
)


print(
    "\nTraining observations:",
    len(X_train)
)


# Notebook cell 157
# ============================================================
# 02.8.3 -- INSPECT TIME-SERIES CV FOLDS
# ============================================================

print("=" * 80)
print("TIME-SERIES CROSS-VALIDATION FOLDS")
print("=" * 80)


for fold, (train_indices, validation_indices) in enumerate(
    tscv.split(X_train),
    start=1
):

    print(f"\nFold {fold}")

    print(
        "Training observations:",
        len(train_indices)
    )

    print(
        "Validation observations:",
        len(validation_indices)
    )

    print(
        "Training range:",
        train_indices[0],
        "to",
        train_indices[-1]
    )

    print(
        "Validation range:",
        validation_indices[0],
        "to",
        validation_indices[-1]
    )


# Notebook cell 158
# ============================================================
# 02.8.4 -- VISUALIZE TIME-SERIES CV
# ============================================================

plt.figure(
    figsize=(12, 7)
)


for fold, (train_indices, validation_indices) in enumerate(
    tscv.split(X_train),
    start=1
):

    plt.scatter(
        train_indices,
        np.full(
            len(train_indices),
            fold
        ),
        s=8,
        label=(
            "Training"
            if fold == 1
            else None
        )
    )


    plt.scatter(
        validation_indices,
        np.full(
            len(validation_indices),
            fold
        ),
        s=8,
        label=(
            "Validation"
            if fold == 1
            else None
        )
    )


plt.xlabel(
    "Observation Index"
)


plt.ylabel(
    "CV Fold"
)


plt.title(
    "Time-Series Cross-Validation Structure"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_8_time_series_cv_structure.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 159
# ============================================================
# 02.8.5 -- REGRESSION MODELS FOR CV
# ============================================================

cv_regression_models = {

    "Linear Regression":
        LinearRegression(),

    "Random Forest":
        RandomForestRegressor(

            **best_rf_regression_params,

            random_state=42,

            n_jobs=-1
        ),

    "XGBoost":
        XGBRegressor(

            **xgb_regression_tuned_params,

            reg_alpha=0.0,

            reg_lambda=1.0,

            objective="reg:squarederror",

            eval_metric="rmse",

            random_state=42,

            n_jobs=-1
        )
}


print(
    "Regression models prepared:"
)


for model_name in cv_regression_models:

    print(
        " -",
        model_name
    )


# Notebook cell 160
# ============================================================
# 02.8.6 -- REGRESSION TIME-SERIES CV
# ============================================================

regression_cv_results = []


for model_name, model in cv_regression_models.items():

    print("\n")
    print(
        "=" * 60
    )

    print(
        f"Running: {model_name}"
    )

    print(
        "=" * 60
    )


    for fold, (
        train_indices,
        validation_indices
    ) in enumerate(
        tscv.split(X_train),
        start=1
    ):

        # ----------------------------------------------------
        # Split current fold
        # ----------------------------------------------------

        X_fold_train = (
            X_train
            .iloc[train_indices]
        )

        X_fold_validation = (
            X_train
            .iloc[validation_indices]
        )


        y_fold_train = (
            y_train_regression
            .iloc[train_indices]
        )

        y_fold_validation = (
            y_train_regression
            .iloc[validation_indices]
        )


        # ----------------------------------------------------
        # Scale ONLY for Linear Regression
        # ----------------------------------------------------

        if model_name == "Linear Regression":

            fold_scaler = StandardScaler()


            X_fold_train_model = (
                fold_scaler
                .fit_transform(
                    X_fold_train
                )
            )


            X_fold_validation_model = (
                fold_scaler
                .transform(
                    X_fold_validation
                )
            )

        else:

            X_fold_train_model = (
                X_fold_train
            )

            X_fold_validation_model = (
                X_fold_validation
            )


        # ----------------------------------------------------
        # Fit model
        # ----------------------------------------------------

        fold_model = clone(model)


        fold_model.fit(
            X_fold_train_model,
            y_fold_train
        )


        # ----------------------------------------------------
        # Predict
        # ----------------------------------------------------

        fold_prediction = (
            fold_model
            .predict(
                X_fold_validation_model
            )
        )


        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        fold_metrics = (
            calculate_regression_metrics(
                y_fold_validation,
                fold_prediction
            )
        )


        regression_cv_results.append({

            "Model":
                model_name,

            "Fold":
                fold,

            "MAE":
                fold_metrics["MAE"],

            "RMSE":
                fold_metrics["RMSE"],

            "R2":
                fold_metrics["R2"],

            "Correlation":
                fold_metrics[
                    "Actual_Predicted_Correlation"
                ]
        })


        print(
            f"Fold {fold}: "
            f"RMSE = "
            f"{fold_metrics['RMSE']:.8f}"
        )


regression_cv_table = pd.DataFrame(
    regression_cv_results
)


print("\n")
print("=" * 80)
print("REGRESSION TIME-SERIES CV RESULTS")
print("=" * 80)


print(
    regression_cv_table
    .round(8)
    .to_string(index=False)
)


# Notebook cell 161
# ============================================================
# 02.8.7 -- REGRESSION CV SUMMARY
# ============================================================

regression_cv_summary = (
    regression_cv_table
    .groupby("Model")
    .agg({

        "MAE": [
            "mean",
            "std"
        ],

        "RMSE": [
            "mean",
            "std"
        ],

        "R2": [
            "mean",
            "std"
        ],

        "Correlation": [
            "mean",
            "std"
        ]
    })
)


regression_cv_summary.columns = [

    "MAE_Mean",
    "MAE_Std",

    "RMSE_Mean",
    "RMSE_Std",

    "R2_Mean",
    "R2_Std",

    "Correlation_Mean",
    "Correlation_Std"
]


regression_cv_summary = (
    regression_cv_summary
    .reset_index()
)


print("=" * 80)
print("REGRESSION CV SUMMARY")
print("=" * 80)


print(
    regression_cv_summary
    .round(8)
    .to_string(index=False)
)


# Notebook cell 162
# ============================================================
# 02.8.8 -- REGRESSION CV RMSE BY FOLD
# ============================================================

plt.figure(
    figsize=(11, 7)
)


for model_name in (
    regression_cv_table["Model"]
    .unique()
):

    model_data = (
        regression_cv_table[
            regression_cv_table["Model"]
            == model_name
        ]
    )


    plt.plot(
        model_data["Fold"],
        model_data["RMSE"],
        marker="o",
        linewidth=2,
        label=model_name
    )


plt.xlabel(
    "CV Fold"
)


plt.ylabel(
    "RMSE"
)


plt.title(
    "Regression -- Time-Series CV RMSE by Fold"
)


plt.xticks(
    range(1, N_SPLITS + 1)
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_8_regression_cv_RMSE_by_fold.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 163
# ============================================================
# 02.8.9 -- CLASSIFICATION MODELS FOR CV
# ============================================================

cv_classification_models = {

    "Logistic Regression":
        LogisticRegression(

            C=best_logistic_C,

            solver="lbfgs",

            max_iter=2000,

            random_state=42
        ),

    "Random Forest":
        RandomForestClassifier(

            **best_rf_classification_params,

            class_weight="balanced",

            random_state=42,

            n_jobs=-1
        ),

    "XGBoost":
        XGBClassifier(

            **xgb_classification_tuned_params,

            reg_alpha=0.0,

            reg_lambda=1.0,

            objective="binary:logistic",

            eval_metric="logloss",

            random_state=42,

            n_jobs=-1
        )
}


print(
    "Classification models prepared:"
)


for model_name in cv_classification_models:

    print(
        " -",
        model_name
    )


# Notebook cell 164
# ============================================================
# 02.8.10 -- CLASSIFICATION TIME-SERIES CV
# ============================================================

classification_cv_results = []


for model_name, model in cv_classification_models.items():

    print("\n")
    print(
        "=" * 60
    )

    print(
        f"Running: {model_name}"
    )

    print(
        "=" * 60
    )


    for fold, (
        train_indices,
        validation_indices
    ) in enumerate(
        tscv.split(X_train),
        start=1
    ):

        # ----------------------------------------------------
        # Split current fold
        # ----------------------------------------------------

        X_fold_train = (
            X_train
            .iloc[train_indices]
        )

        X_fold_validation = (
            X_train
            .iloc[validation_indices]
        )


        y_fold_train = (
            y_train_classification
            .iloc[train_indices]
        )

        y_fold_validation = (
            y_train_classification
            .iloc[validation_indices]
        )


        # ----------------------------------------------------
        # Scale ONLY Logistic Regression
        # ----------------------------------------------------

        if model_name == "Logistic Regression":

            fold_scaler = StandardScaler()


            X_fold_train_model = (
                fold_scaler
                .fit_transform(
                    X_fold_train
                )
            )


            X_fold_validation_model = (
                fold_scaler
                .transform(
                    X_fold_validation
                )
            )

        else:

            X_fold_train_model = (
                X_fold_train
            )

            X_fold_validation_model = (
                X_fold_validation
            )


        # ----------------------------------------------------
        # Fit model
        # ----------------------------------------------------

        fold_model = clone(model)


        fold_model.fit(
            X_fold_train_model,
            y_fold_train
        )


        # ----------------------------------------------------
        # Probability prediction
        # ----------------------------------------------------

        fold_probability = (
            fold_model
            .predict_proba(
                X_fold_validation_model
            )[:, 1]
        )


        fold_prediction = (
            fold_probability >= 0.50
        ).astype(int)


        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        fold_metrics = (
            calculate_classification_metrics(
                y_fold_validation,
                fold_prediction,
                fold_probability
            )
        )


        classification_cv_results.append({

            "Model":
                model_name,

            "Fold":
                fold,

            "Accuracy":
                fold_metrics["Accuracy"],

            "Precision":
                fold_metrics["Precision"],

            "Recall":
                fold_metrics["Recall"],

            "F1":
                fold_metrics["F1"],

            "ROC_AUC":
                fold_metrics["ROC_AUC"],

            "Average_Precision":
                fold_metrics[
                    "Average_Precision"
                ],

            "Log_Loss":
                fold_metrics["Log_Loss"],

            "Brier_Score":
                fold_metrics["Brier_Score"]
        })


        print(
            f"Fold {fold}: "
            f"ROC-AUC = "
            f"{fold_metrics['ROC_AUC']:.6f}"
        )


classification_cv_table = pd.DataFrame(
    classification_cv_results
)


print("\n")
print("=" * 80)
print("CLASSIFICATION TIME-SERIES CV RESULTS")
print("=" * 80)


print(
    classification_cv_table
    .round(6)
    .to_string(index=False)
)


# Notebook cell 165
# ============================================================
# 02.8.11 -- CLASSIFICATION CV SUMMARY
# ============================================================

classification_cv_summary = (
    classification_cv_table
    .groupby("Model")
    .agg({

        "Accuracy": [
            "mean",
            "std"
        ],

        "Precision": [
            "mean",
            "std"
        ],

        "Recall": [
            "mean",
            "std"
        ],

        "F1": [
            "mean",
            "std"
        ],

        "ROC_AUC": [
            "mean",
            "std"
        ],

        "Average_Precision": [
            "mean",
            "std"
        ],

        "Log_Loss": [
            "mean",
            "std"
        ],

        "Brier_Score": [
            "mean",
            "std"
        ]
    })
)


classification_cv_summary.columns = [

    "Accuracy_Mean",
    "Accuracy_Std",

    "Precision_Mean",
    "Precision_Std",

    "Recall_Mean",
    "Recall_Std",

    "F1_Mean",
    "F1_Std",

    "ROC_AUC_Mean",
    "ROC_AUC_Std",

    "Average_Precision_Mean",
    "Average_Precision_Std",

    "Log_Loss_Mean",
    "Log_Loss_Std",

    "Brier_Score_Mean",
    "Brier_Score_Std"
]


classification_cv_summary = (
    classification_cv_summary
    .reset_index()
)


print("=" * 80)
print("CLASSIFICATION CV SUMMARY")
print("=" * 80)


print(
    classification_cv_summary
    .round(6)
    .to_string(index=False)
)


# Notebook cell 166
# ============================================================
# 02.8.12 -- CLASSIFICATION CV ROC-AUC BY FOLD
# ============================================================

plt.figure(
    figsize=(11, 7)
)


for model_name in (
    classification_cv_table["Model"]
    .unique()
):

    model_data = (
        classification_cv_table[
            classification_cv_table["Model"]
            == model_name
        ]
    )


    plt.plot(
        model_data["Fold"],
        model_data["ROC_AUC"],
        marker="o",
        linewidth=2,
        label=model_name
    )


plt.axhline(
    0.50,
    linestyle="--",
    linewidth=1.5,
    label="Random Classifier"
)


plt.xlabel(
    "CV Fold"
)


plt.ylabel(
    "ROC-AUC"
)


plt.title(
    "Classification -- Time-Series CV ROC-AUC by Fold"
)


plt.xticks(
    range(1, N_SPLITS + 1)
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_8_classification_cv_ROC_AUC_by_fold.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 167
# ============================================================
# 02.8.13 -- REGRESSION STABILITY RANKING
# ============================================================

regression_cv_ranking = (
    regression_cv_summary
    .sort_values(
        "RMSE_Mean",
        ascending=True
    )
)


print("=" * 80)
print("REGRESSION -- CV STABILITY RANKING")
print("=" * 80)


print(
    regression_cv_ranking
    .round(8)
    .to_string(index=False)
)


# Notebook cell 168
# ============================================================
# 02.8.14 -- CLASSIFICATION STABILITY RANKING
# ============================================================

classification_cv_ranking = (
    classification_cv_summary
    .sort_values(
        "ROC_AUC_Mean",
        ascending=False
    )
)


print("=" * 80)
print("CLASSIFICATION -- CV STABILITY RANKING")
print("=" * 80)


print(
    classification_cv_ranking
    .round(6)
    .to_string(index=False)
)


# Notebook cell 169
# ============================================================
# 02.8.15 -- SAVE CV RESULTS
# ============================================================

regression_cv_table.to_csv(
    RESULTS_02_DIR /
    "02_8_regression_time_series_cv_results.csv",
    index=False
)


regression_cv_summary.to_csv(
    RESULTS_02_DIR /
    "02_8_regression_time_series_cv_summary.csv",
    index=False
)


classification_cv_table.to_csv(
    RESULTS_02_DIR /
    "02_8_classification_time_series_cv_results.csv",
    index=False
)


classification_cv_summary.to_csv(
    RESULTS_02_DIR /
    "02_8_classification_time_series_cv_summary.csv",
    index=False
)


print(
    " Time-series CV results saved."
)


# Notebook cell 170
# ============================================================
# 02.8.16 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 02.8 TIME-SERIES CV COMPLETE")
print("=" * 80)


print("\nREGRESSION CV SUMMARY")

print(
    regression_cv_summary
    .round(8)
    .to_string(index=False)
)


print("\n")
print("CLASSIFICATION CV SUMMARY")

print(
    classification_cv_summary
    .round(6)
    .to_string(index=False)
)


print("\n")
print("=" * 80)
print("IMPORTANT")
print("=" * 80)


print(
    """
The test set was NOT used during cross-validation.

Each fold uses:

    Past observations --> Training
    Future observations --> Validation

The scaler for Logistic/Linear Regression
was fitted separately inside every fold.

Next:
02.9 -- Final Model Comparison
"""
)


# Notebook cell 171
# ============================================================
# FinSight -- 02.9
# FINAL MODEL COMPARISON
#
# SAME NOTEBOOK
#
# ============================================================

print("=" * 80)
print("02.9 -- FINAL MODEL COMPARISON")
print("=" * 80)


# ------------------------------------------------------------
# Regression test performance
# ------------------------------------------------------------

regression_test_comparison = pd.DataFrame({

    "Model": [
        "Training Mean",
        "Zero Return",
        "Linear Regression",
        "Random Forest",
        "Tuned Random Forest",
        "XGBoost",
        "Tuned XGBoost"
    ],

    "MAE": [

        baseline_mean_mae,
        baseline_zero_mae,

        linear_test_metrics["MAE"],

        rf_test_metrics["MAE"],

        tuned_rf_test_metrics["MAE"],

        xgb_test_metrics["MAE"],

        tuned_xgb_test_metrics["MAE"]
    ],

    "RMSE": [

        baseline_mean_rmse,
        baseline_zero_rmse,

        linear_test_metrics["RMSE"],

        rf_test_metrics["RMSE"],

        tuned_rf_test_metrics["RMSE"],

        xgb_test_metrics["RMSE"],

        tuned_xgb_test_metrics["RMSE"]
    ],

    "R2": [

        baseline_mean_r2,
        baseline_zero_r2,

        linear_test_metrics["R2"],

        rf_test_metrics["R2"],

        tuned_rf_test_metrics["R2"],

        xgb_test_metrics["R2"],

        tuned_xgb_test_metrics["R2"]
    ],

    "Correlation": [

        np.nan,
        np.nan,

        linear_test_metrics[
            "Actual_Predicted_Correlation"
        ],

        rf_test_metrics[
            "Actual_Predicted_Correlation"
        ],

        tuned_rf_test_metrics[
            "Actual_Predicted_Correlation"
        ],

        xgb_test_metrics[
            "Actual_Predicted_Correlation"
        ],

        tuned_xgb_test_metrics[
            "Actual_Predicted_Correlation"
        ]
    ]
})


print("\n")
print("=" * 80)
print("REGRESSION -- TEST SET COMPARISON")
print("=" * 80)


print(
    regression_test_comparison
    .round(8)
    .to_string(index=False)
)


# Notebook cell 172
# ============================================================
# 02.9.2 -- CLASSIFICATION MASTER COMPARISON
# ============================================================

classification_test_comparison = pd.DataFrame({

    "Model": [

        "Majority Class Baseline",

        "Logistic Regression",

        "Tuned Logistic Regression",

        "Random Forest",

        "Tuned Random Forest",

        "XGBoost",

        "Tuned XGBoost"
    ],

    "Accuracy": [

        baseline_accuracy,

        logistic_test_metrics["Accuracy"],

        tuned_logistic_test_metrics["Accuracy"],

        rf_test_classification_metrics[
            "Accuracy"
        ],

        tuned_rf_classification_test_metrics[
            "Accuracy"
        ],

        xgb_test_classification_metrics[
            "Accuracy"
        ],

        tuned_xgb_classification_test_metrics[
            "Accuracy"
        ]
    ],

    "Precision": [

        baseline_precision,

        logistic_test_metrics["Precision"],

        tuned_logistic_test_metrics["Precision"],

        rf_test_classification_metrics[
            "Precision"
        ],

        tuned_rf_classification_test_metrics[
            "Precision"
        ],

        xgb_test_classification_metrics[
            "Precision"
        ],

        tuned_xgb_classification_test_metrics[
            "Precision"
        ]
    ],

    "Recall": [

        baseline_recall,

        logistic_test_metrics["Recall"],

        tuned_logistic_test_metrics["Recall"],

        rf_test_classification_metrics[
            "Recall"
        ],

        tuned_rf_classification_test_metrics[
            "Recall"
        ],

        xgb_test_classification_metrics[
            "Recall"
        ],

        tuned_xgb_classification_test_metrics[
            "Recall"
        ]
    ],

    "F1": [

        baseline_f1,

        logistic_test_metrics["F1"],

        tuned_logistic_test_metrics["F1"],

        rf_test_classification_metrics[
            "F1"
        ],

        tuned_rf_classification_test_metrics[
            "F1"
        ],

        xgb_test_classification_metrics[
            "F1"
        ],

        tuned_xgb_classification_test_metrics[
            "F1"
        ]
    ],

    "ROC_AUC": [

        np.nan,

        logistic_test_metrics["ROC_AUC"],

        tuned_logistic_test_metrics["ROC_AUC"],

        rf_test_classification_metrics[
            "ROC_AUC"
        ],

        tuned_rf_classification_test_metrics[
            "ROC_AUC"
        ],

        xgb_test_classification_metrics[
            "ROC_AUC"
        ],

        tuned_xgb_classification_test_metrics[
            "ROC_AUC"
        ]
    ],

    "Average_Precision": [

        np.nan,

        logistic_test_metrics[
            "Average_Precision"
        ],

        tuned_logistic_test_metrics[
            "Average_Precision"
        ],

        rf_test_classification_metrics[
            "Average_Precision"
        ],

        tuned_rf_classification_test_metrics[
            "Average_Precision"
        ],

        xgb_test_classification_metrics[
            "Average_Precision"
        ],

        tuned_xgb_classification_test_metrics[
            "Average_Precision"
        ]
    ],

    "Log_Loss": [

        np.nan,

        logistic_test_metrics["Log_Loss"],

        tuned_logistic_test_metrics["Log_Loss"],

        rf_test_classification_metrics[
            "Log_Loss"
        ],

        tuned_rf_classification_test_metrics[
            "Log_Loss"
        ],

        xgb_test_classification_metrics[
            "Log_Loss"
        ],

        tuned_xgb_classification_test_metrics[
            "Log_Loss"
        ]
    ],

    "Brier_Score": [

        np.nan,

        logistic_test_metrics["Brier_Score"],

        tuned_logistic_test_metrics["Brier_Score"],

        rf_test_classification_metrics[
            "Brier_Score"
        ],

        tuned_rf_classification_test_metrics[
            "Brier_Score"
        ],

        xgb_test_classification_metrics[
            "Brier_Score"
        ],

        tuned_xgb_classification_test_metrics[
            "Brier_Score"
        ]
    ]
})


print("\n")
print("=" * 80)
print("CLASSIFICATION -- TEST SET COMPARISON")
print("=" * 80)


print(
    classification_test_comparison
    .round(6)
    .to_string(index=False)
)


# Notebook cell 173
# ============================================================
# 02.9.3 -- TUNED VS UNTUNED REGRESSION
# ============================================================

regression_tuning_effect = pd.DataFrame({

    "Model": [
        "Random Forest",
        "XGBoost"
    ],

    "Original_RMSE": [

        rf_test_metrics["RMSE"],

        xgb_test_metrics["RMSE"]
    ],

    "Tuned_RMSE": [

        tuned_rf_test_metrics["RMSE"],

        tuned_xgb_test_metrics["RMSE"]
    ],

    "Original_R2": [

        rf_test_metrics["R2"],

        xgb_test_metrics["R2"]
    ],

    "Tuned_R2": [

        tuned_rf_test_metrics["R2"],

        tuned_xgb_test_metrics["R2"]
    ]
})


regression_tuning_effect[
    "RMSE_Improvement_Percent"
] = (

    (
        regression_tuning_effect[
            "Original_RMSE"
        ]
        -
        regression_tuning_effect[
            "Tuned_RMSE"
        ]
    )
    /
    regression_tuning_effect[
        "Original_RMSE"
    ]
    *
    100
)


print("=" * 80)
print("TUNING EFFECT -- REGRESSION")
print("=" * 80)


print(
    regression_tuning_effect
    .round(8)
    .to_string(index=False)
)


# Notebook cell 174
# ============================================================
# 02.9.4 -- TUNED VS UNTUNED CLASSIFICATION
# ============================================================

classification_tuning_effect = pd.DataFrame({

    "Model": [
        "Logistic Regression",
        "Random Forest",
        "XGBoost"
    ],

    "Original_ROC_AUC": [

        logistic_test_metrics["ROC_AUC"],

        rf_test_classification_metrics[
            "ROC_AUC"
        ],

        xgb_test_classification_metrics[
            "ROC_AUC"
        ]
    ],

    "Tuned_ROC_AUC": [

        tuned_logistic_test_metrics[
            "ROC_AUC"
        ],

        tuned_rf_classification_test_metrics[
            "ROC_AUC"
        ],

        tuned_xgb_classification_test_metrics[
            "ROC_AUC"
        ]
    ],

    "Original_Log_Loss": [

        logistic_test_metrics["Log_Loss"],

        rf_test_classification_metrics[
            "Log_Loss"
        ],

        xgb_test_classification_metrics[
            "Log_Loss"
        ]
    ],

    "Tuned_Log_Loss": [

        tuned_logistic_test_metrics[
            "Log_Loss"
        ],

        tuned_rf_classification_test_metrics[
            "Log_Loss"
        ],

        tuned_xgb_classification_test_metrics[
            "Log_Loss"
        ]
    ]
})


print("=" * 80)
print("TUNING EFFECT -- CLASSIFICATION")
print("=" * 80)


print(
    classification_tuning_effect
    .round(6)
    .to_string(index=False)
)


# Notebook cell 175
# ============================================================
# 02.9.5 -- REGRESSION CV VS TEST
# ============================================================

regression_cv_vs_test = pd.DataFrame({

    "Model": [
        "Random Forest",
        "XGBoost",
        "Linear Regression"
    ],

    "CV_RMSE_Mean": [

        regression_cv_summary
        .loc[
            regression_cv_summary["Model"]
            == "Random Forest",
            "RMSE_Mean"
        ].iloc[0],

        regression_cv_summary
        .loc[
            regression_cv_summary["Model"]
            == "XGBoost",
            "RMSE_Mean"
        ].iloc[0],

        regression_cv_summary
        .loc[
            regression_cv_summary["Model"]
            == "Linear Regression",
            "RMSE_Mean"
        ].iloc[0]
    ],

    "Test_RMSE": [

        rf_test_metrics["RMSE"],

        tuned_xgb_test_metrics["RMSE"],

        linear_test_metrics["RMSE"]
    ],

    "CV_R2_Mean": [

        regression_cv_summary
        .loc[
            regression_cv_summary["Model"]
            == "Random Forest",
            "R2_Mean"
        ].iloc[0],

        regression_cv_summary
        .loc[
            regression_cv_summary["Model"]
            == "XGBoost",
            "R2_Mean"
        ].iloc[0],

        regression_cv_summary
        .loc[
            regression_cv_summary["Model"]
            == "Linear Regression",
            "R2_Mean"
        ].iloc[0]
    ],

    "Test_R2": [

        rf_test_metrics["R2"],

        tuned_xgb_test_metrics["R2"],

        linear_test_metrics["R2"]
    ]
})


print("=" * 80)
print("REGRESSION -- CV VS TEST")
print("=" * 80)


print(
    regression_cv_vs_test
    .round(8)
    .to_string(index=False)
)


# Notebook cell 176
# ============================================================
# 02.9.6 -- CLASSIFICATION CV VS TEST
# ============================================================

classification_cv_vs_test = pd.DataFrame({

    "Model": [
        "Logistic Regression",
        "Random Forest",
        "XGBoost"
    ],

    "CV_ROC_AUC_Mean": [

        classification_cv_summary
        .loc[
            classification_cv_summary["Model"]
            == "Logistic Regression",
            "ROC_AUC_Mean"
        ].iloc[0],

        classification_cv_summary
        .loc[
            classification_cv_summary["Model"]
            == "Random Forest",
            "ROC_AUC_Mean"
        ].iloc[0],

        classification_cv_summary
        .loc[
            classification_cv_summary["Model"]
            == "XGBoost",
            "ROC_AUC_Mean"
        ].iloc[0]
    ],

    "Test_ROC_AUC": [

        logistic_test_metrics["ROC_AUC"],

        rf_test_classification_metrics[
            "ROC_AUC"
        ],

        xgb_test_classification_metrics[
            "ROC_AUC"
        ]
    ],

    "CV_Log_Loss_Mean": [

        classification_cv_summary
        .loc[
            classification_cv_summary["Model"]
            == "Logistic Regression",
            "Log_Loss_Mean"
        ].iloc[0],

        classification_cv_summary
        .loc[
            classification_cv_summary["Model"]
            == "Random Forest",
            "Log_Loss_Mean"
        ].iloc[0],

        classification_cv_summary
        .loc[
            classification_cv_summary["Model"]
            == "XGBoost",
            "Log_Loss_Mean"
        ].iloc[0]
    ],

    "Test_Log_Loss": [

        logistic_test_metrics["Log_Loss"],

        rf_test_classification_metrics[
            "Log_Loss"
        ],

        xgb_test_classification_metrics[
            "Log_Loss"
        ]
    ]
})


print("=" * 80)
print("CLASSIFICATION -- CV VS TEST")
print("=" * 80)


print(
    classification_cv_vs_test
    .round(6)
    .to_string(index=False)
)


# Notebook cell 177
# ============================================================
# 02.9.7 -- REGRESSION RMSE MEAN ± STD
# ============================================================

plt.figure(
    figsize=(10, 6)
)


models = (
    regression_cv_summary["Model"]
    .values
)


means = (
    regression_cv_summary["RMSE_Mean"]
    .values
)


stds = (
    regression_cv_summary["RMSE_Std"]
    .values
)


x = np.arange(
    len(models)
)


plt.bar(
    x,
    means,
    yerr=stds,
    capsize=5
)


plt.xticks(
    x,
    models
)


plt.ylabel(
    "RMSE"
)


plt.title(
    "Regression -- Time-Series CV RMSE Mean ± Standard Deviation"
)


plt.grid(
    axis="y",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_9_regression_CV_RMSE_mean_std.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 178
# ============================================================
# 02.9.8 -- CLASSIFICATION ROC-AUC MEAN ± STD
# ============================================================

plt.figure(
    figsize=(10, 6)
)


models = (
    classification_cv_summary["Model"]
    .values
)


means = (
    classification_cv_summary["ROC_AUC_Mean"]
    .values
)


stds = (
    classification_cv_summary["ROC_AUC_Std"]
    .values
)


x = np.arange(
    len(models)
)


plt.bar(
    x,
    means,
    yerr=stds,
    capsize=5
)


plt.axhline(
    0.50,
    linestyle="--",
    linewidth=1.5,
    label="Random Classifier"
)


plt.xticks(
    x,
    models
)


plt.ylabel(
    "ROC-AUC"
)


plt.title(
    "Classification -- Time-Series CV ROC-AUC Mean ± Standard Deviation"
)


plt.legend()


plt.grid(
    axis="y",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_9_classification_CV_ROC_AUC_mean_std.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 179
# ============================================================
# 02.9.9 -- CURRENT REGRESSION CANDIDATE
# ============================================================

best_regression_cv_row = (
    regression_cv_summary
    .sort_values(
        "RMSE_Mean",
        ascending=True
    )
    .iloc[0]
)


best_regression_model = (
    best_regression_cv_row["Model"]
)


print("=" * 80)
print("CURRENT REGRESSION CANDIDATE")
print("=" * 80)


print(
    "Model:",
    best_regression_model
)


print(
    "CV Mean RMSE:",
    round(
        best_regression_cv_row[
            "RMSE_Mean"
        ],
        8
    )
)


print(
    "CV Mean MAE:",
    round(
        best_regression_cv_row[
            "MAE_Mean"
        ],
        8
    )
)


print(
    "CV Mean R²:",
    round(
        best_regression_cv_row[
            "R2_Mean"
        ],
        8
    )
)


# Notebook cell 180
# ============================================================
# 02.9.10 -- CURRENT CLASSIFICATION CANDIDATE
# ============================================================

best_classification_cv_row = (
    classification_cv_summary
    .sort_values(
        "ROC_AUC_Mean",
        ascending=False
    )
    .iloc[0]
)


best_classification_model = (
    best_classification_cv_row["Model"]
)


print("=" * 80)
print("CURRENT CLASSIFICATION CANDIDATE")
print("=" * 80)


print(
    "Model:",
    best_classification_model
)


print(
    "CV Mean ROC-AUC:",
    round(
        best_classification_cv_row[
            "ROC_AUC_Mean"
        ],
        6
    )
)


print(
    "CV Mean Average Precision:",
    round(
        best_classification_cv_row[
            "Average_Precision_Mean"
        ],
        6
    )
)


print(
    "CV Mean Log Loss:",
    round(
        best_classification_cv_row[
            "Log_Loss_Mean"
        ],
        6
    )
)


# Notebook cell 181
# ============================================================
# 02.9.11 -- FINAL CANDIDATE SUMMARY
# ============================================================

final_model_candidates = pd.DataFrame({

    "Task": [
        "Regression",
        "Classification"
    ],

    "Selected_Model": [
        best_regression_model,
        best_classification_model
    ],

    "Primary_CV_Metric": [
        "RMSE",
        "ROC-AUC"
    ],

    "CV_Mean": [
        best_regression_cv_row[
            "RMSE_Mean"
        ],

        best_classification_cv_row[
            "ROC_AUC_Mean"
        ]
    ],

    "CV_Std": [
        best_regression_cv_row[
            "RMSE_Std"
        ],

        best_classification_cv_row[
            "ROC_AUC_Std"
        ]
    ]
})


print("=" * 80)
print("FINSIGHT -- CURRENT FINAL MODEL CANDIDATES")
print("=" * 80)


print(
    final_model_candidates
    .round(8)
    .to_string(index=False)
)


# Notebook cell 182
# ============================================================
# 02.9.12 -- SAVE FINAL COMPARISON RESULTS
# ============================================================

regression_test_comparison.to_csv(
    RESULTS_02_DIR /
    "02_9_final_regression_test_comparison.csv",
    index=False
)


classification_test_comparison.to_csv(
    RESULTS_02_DIR /
    "02_9_final_classification_test_comparison.csv",
    index=False
)


regression_tuning_effect.to_csv(
    RESULTS_02_DIR /
    "02_9_regression_tuning_effect.csv",
    index=False
)


classification_tuning_effect.to_csv(
    RESULTS_02_DIR /
    "02_9_classification_tuning_effect.csv",
    index=False
)


regression_cv_vs_test.to_csv(
    RESULTS_02_DIR /
    "02_9_regression_cv_vs_test.csv",
    index=False
)


classification_cv_vs_test.to_csv(
    RESULTS_02_DIR /
    "02_9_classification_cv_vs_test.csv",
    index=False
)


final_model_candidates.to_csv(
    RESULTS_02_DIR /
    "02_9_final_model_candidates.csv",
    index=False
)


print(
    " All 02.9 comparison files saved."
)


# Notebook cell 183
# ============================================================
# 02.9.13 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 02.9 FINAL MODEL COMPARISON")
print("=" * 80)


print("\n")
print("REGRESSION CV RANKING")

print(
    regression_cv_summary
    .sort_values("RMSE_Mean")
    .round(8)
    .to_string(index=False)
)


print("\n")
print("CLASSIFICATION CV RANKING")

print(
    classification_cv_summary
    .sort_values(
        "ROC_AUC_Mean",
        ascending=False
    )
    .round(6)
    .to_string(index=False)
)


print("\n")
print("=" * 80)
print("CURRENT MODEL CANDIDATES")
print("=" * 80)


print(
    final_model_candidates
    .round(8)
    .to_string(index=False)
)


print("\n")
print("=" * 80)
print("02.9 COMPLETE")
print("=" * 80)


# Notebook cell 184
# ============================================================
# FinSight -- 02.10
# FEATURE IMPORTANCE

#
# Selected models:
#
# Regression:
#     Tuned Random Forest
#
# Classification:
#     Tuned Logistic Regression
#
# Supplementary:
#     Tuned XGBoost
# ============================================================

from sklearn.inspection import permutation_importance

print("=" * 80)
print("02.10 -- FEATURE IMPORTANCE")
print("=" * 80)


# Notebook cell 185
# ============================================================
# 02.10.2 -- FEATURE CHECK
# ============================================================

print("=" * 80)
print("FEATURES USED BY THE MODELS")
print("=" * 80)

print(
    f"\nNumber of features: {len(feature_columns)}"
)

print("\nFeature names:")

for i, feature in enumerate(
    feature_columns,
    start=1
):

    print(
        f"{i:3d}. {feature}"
    )


# Notebook cell 186
# ============================================================
# 02.10.3 -- RANDOM FOREST REGRESSION
# IMPURITY-BASED FEATURE IMPORTANCE
# ============================================================

rf_regression_importance = pd.DataFrame({

    "Feature":
        feature_columns,

    "Importance":
        tuned_rf_regressor.feature_importances_
})


rf_regression_importance = (
    rf_regression_importance
    .sort_values(
        "Importance",
        ascending=False
    )
    .reset_index(drop=True)
)


rf_regression_importance[
    "Rank"
] = np.arange(
    1,
    len(
        rf_regression_importance
    ) + 1
)


print("=" * 80)
print("RANDOM FOREST REGRESSION -- FEATURE IMPORTANCE")
print("=" * 80)


print(
    rf_regression_importance[
        [
            "Rank",
            "Feature",
            "Importance"
        ]
    ]
    .round(8)
    .to_string(index=False)
)


# Notebook cell 187
# ============================================================
# 02.10.4 -- RANDOM FOREST REGRESSION IMPORTANCE PLOT
# ============================================================

top_n = min(
    20,
    len(
        rf_regression_importance
    )
)


top_rf_regression = (
    rf_regression_importance
    .head(top_n)
    .sort_values(
        "Importance"
    )
)


plt.figure(
    figsize=(11, 8)
)


plt.barh(
    range(
        len(
            top_rf_regression
        )
    ),
    top_rf_regression[
        "Importance"
    ]
)


plt.yticks(
    range(
        len(
            top_rf_regression
        )
    ),
    top_rf_regression[
        "Feature"
    ]
)


plt.xlabel(
    "Feature Importance"
)


plt.ylabel(
    "Feature"
)


plt.title(
    "Random Forest Regression -- Top Feature Importance"
)


plt.grid(
    axis="x",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_10_random_forest_regression_feature_importance.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 188
# ============================================================
# 02.10.5 -- LOGISTIC REGRESSION COEFFICIENTS
# ============================================================

logistic_coefficients = pd.DataFrame({

    "Feature":
        feature_columns,

    "Coefficient":
        tuned_logistic_model.coef_[0]
})


logistic_coefficients[
    "Absolute_Coefficient"
] = (
    logistic_coefficients[
        "Coefficient"
    ].abs()
)


logistic_coefficients = (
    logistic_coefficients
    .sort_values(
        "Absolute_Coefficient",
        ascending=False
    )
    .reset_index(drop=True)
)


logistic_coefficients[
    "Rank"
] = np.arange(
    1,
    len(
        logistic_coefficients
    ) + 1
)


print("=" * 80)
print("LOGISTIC REGRESSION -- FEATURE COEFFICIENTS")
print("=" * 80)


print(
    logistic_coefficients[
        [
            "Rank",
            "Feature",
            "Coefficient",
            "Absolute_Coefficient"
        ]
    ]
    .round(8)
    .to_string(index=False)
)


# Notebook cell 189
# ============================================================
# 02.10.6 -- LOGISTIC REGRESSION DIRECTION
# ============================================================

positive_logistic_features = (
    logistic_coefficients[
        logistic_coefficients[
            "Coefficient"
        ] > 0
    ]
    .sort_values(
        "Coefficient",
        ascending=False
    )
)


negative_logistic_features = (
    logistic_coefficients[
        logistic_coefficients[
            "Coefficient"
        ] < 0
    ]
    .sort_values(
        "Coefficient",
        ascending=True
    )
)


print("=" * 80)
print("POSITIVE LOGISTIC COEFFICIENTS")
print("=" * 80)


print(
    positive_logistic_features[
        [
            "Feature",
            "Coefficient"
        ]
    ]
    .round(8)
    .to_string(index=False)
)


print("\n")
print("=" * 80)
print("NEGATIVE LOGISTIC COEFFICIENTS")
print("=" * 80)


print(
    negative_logistic_features[
        [
            "Feature",
            "Coefficient"
        ]
    ]
    .round(8)
    .to_string(index=False)
)


# Notebook cell 190
# ============================================================
# 02.10.7 -- LOGISTIC COEFFICIENT PLOT
# ============================================================

top_n = min(
    20,
    len(
        logistic_coefficients
    )
)


top_logistic_features = (
    logistic_coefficients
    .head(top_n)
    .sort_values(
        "Coefficient"
    )
)


plt.figure(
    figsize=(11, 8)
)


plt.barh(
    range(
        len(
            top_logistic_features
        )
    ),
    top_logistic_features[
        "Coefficient"
    ]
)


plt.axvline(
    0,
    linewidth=1
)


plt.yticks(
    range(
        len(
            top_logistic_features
        )
    ),
    top_logistic_features[
        "Feature"
    ]
)


plt.xlabel(
    "Logistic Regression Coefficient"
)


plt.ylabel(
    "Feature"
)


plt.title(
    "Logistic Regression -- Top Feature Coefficients"
)


plt.grid(
    axis="x",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_10_logistic_regression_coefficients.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 191
# ============================================================
# 02.10.8 -- XGBOOST REGRESSION IMPORTANCE
# ============================================================

xgb_regression_importance = pd.DataFrame({

    "Feature":
        feature_columns,

    "Importance":
        tuned_xgb_regressor.feature_importances_
})


xgb_regression_importance = (
    xgb_regression_importance
    .sort_values(
        "Importance",
        ascending=False
    )
    .reset_index(drop=True)
)


xgb_regression_importance[
    "Rank"
] = np.arange(
    1,
    len(
        xgb_regression_importance
    ) + 1
)


print("=" * 80)
print("TUNED XGBOOST REGRESSION-- FEATURE IMPORTANCE")
print("=" * 80)


print(
    xgb_regression_importance[
        [
            "Rank",
            "Feature",
            "Importance"
        ]
    ]
    .round(8)
    .to_string(index=False)
)


# Notebook cell 192
# ============================================================
# 02.10.9 -- XGBOOST CLASSIFICATION IMPORTANCE
# ============================================================

xgb_classification_importance = pd.DataFrame({

    "Feature":
        feature_columns,

    "Importance":
        tuned_xgb_classifier.feature_importances_
})


xgb_classification_importance = (
    xgb_classification_importance
    .sort_values(
        "Importance",
        ascending=False
    )
    .reset_index(drop=True)
)


xgb_classification_importance[
    "Rank"
] = np.arange(
    1,
    len(
        xgb_classification_importance
    ) + 1
)


print("=" * 80)
print("TUNED XGBOOST CLASSIFICATION -- FEATURE IMPORTANCE")
print("=" * 80)


print(
    xgb_classification_importance[
        [
            "Rank",
            "Feature",
            "Importance"
        ]
    ]
    .round(8)
    .to_string(index=False)
)


# Notebook cell 193
# ============================================================
# 02.10.10 -- XGBOOST REGRESSION IMPORTANCE PLOT
# ============================================================

top_n = min(
    20,
    len(
        xgb_regression_importance
    )
)


top_xgb_regression = (
    xgb_regression_importance
    .head(top_n)
    .sort_values(
        "Importance"
    )
)


plt.figure(
    figsize=(11, 8)
)


plt.barh(
    range(
        len(
            top_xgb_regression
        )
    ),
    top_xgb_regression[
        "Importance"
    ]
)


plt.yticks(
    range(
        len(
            top_xgb_regression
        )
    ),
    top_xgb_regression[
        "Feature"
    ]
)


plt.xlabel(
    "XGBoost Feature Importance"
)


plt.ylabel(
    "Feature"
)


plt.title(
    "XGBoost Regression -- Top Feature Importance"
)


plt.grid(
    axis="x",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_10_xgboost_regression_feature_importance.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 194
# ============================================================
# 02.10.11 -- PERMUTATION IMPORTANCE
# RANDOM FOREST REGRESSION
#
# Validation set is used.
# Test set remains untouched.
# ============================================================

rf_regression_permutation = permutation_importance(

    tuned_rf_regressor,

    X_validation,

    y_validation_regression,

    scoring="neg_root_mean_squared_error",

    n_repeats=20,

    random_state=42,

    n_jobs=-1
)


rf_regression_permutation_importance = pd.DataFrame({

    "Feature":
        feature_columns,

    "Permutation_Importance_Mean":
        rf_regression_permutation.importances_mean,

    "Permutation_Importance_Std":
        rf_regression_permutation.importances_std
})


rf_regression_permutation_importance = (
    rf_regression_permutation_importance
    .sort_values(
        "Permutation_Importance_Mean",
        ascending=False
    )
    .reset_index(drop=True)
)


rf_regression_permutation_importance[
    "Rank"
] = np.arange(
    1,
    len(
        rf_regression_permutation_importance
    ) + 1
)


print("=" * 80)
print("RANDOM FOREST REGRESSION -- PERMUTATION IMPORTANCE")
print("=" * 80)


print(
    rf_regression_permutation_importance[
        [
            "Rank",
            "Feature",
            "Permutation_Importance_Mean",
            "Permutation_Importance_Std"
        ]
    ]
    .round(8)
    .to_string(index=False)
)


# Notebook cell 195
# ============================================================
# 02.10.12 -- RANDOM FOREST PERMUTATION IMPORTANCE PLOT
# ============================================================

top_n = min(
    20,
    len(
        rf_regression_permutation_importance
    )
)


top_rf_permutation = (
    rf_regression_permutation_importance
    .head(top_n)
    .sort_values(
        "Permutation_Importance_Mean"
    )
)


plt.figure(
    figsize=(11, 8)
)


plt.barh(
    range(
        len(
            top_rf_permutation
        )
    ),
    top_rf_permutation[
        "Permutation_Importance_Mean"
    ],
    xerr=top_rf_permutation[
        "Permutation_Importance_Std"
    ],
    capsize=3
)


plt.axvline(
    0,
    linewidth=1
)


plt.yticks(
    range(
        len(
            top_rf_permutation
        )
    ),
    top_rf_permutation[
        "Feature"
    ]
)


plt.xlabel(
    "Decrease in Validation Performance After Permutation"
)


plt.ylabel(
    "Feature"
)


plt.title(
    "Random Forest Regression -- Permutation Importance"
)


plt.grid(
    axis="x",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_10_random_forest_regression_permutation_importance.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 196
# ============================================================
# 02.10.13 -- LOGISTIC REGRESSION PERMUTATION IMPORTANCE
#
# The model was trained on standardized features.
# Therefore validation features must also be standardized.
# ============================================================

logistic_permutation = permutation_importance(

    tuned_logistic_model,

    X_validation_logistic,

    y_validation_classification,

    scoring="roc_auc",

    n_repeats=20,

    random_state=42,

    n_jobs=-1
)


logistic_permutation_importance = pd.DataFrame({

    "Feature":
        feature_columns,

    "Permutation_Importance_Mean":
        logistic_permutation.importances_mean,

    "Permutation_Importance_Std":
        logistic_permutation.importances_std
})


logistic_permutation_importance = (
    logistic_permutation_importance
    .sort_values(
        "Permutation_Importance_Mean",
        ascending=False
    )
    .reset_index(drop=True)
)


logistic_permutation_importance[
    "Rank"
] = np.arange(
    1,
    len(
        logistic_permutation_importance
    ) + 1
)


print("=" * 80)
print("LOGISTIC REGRESSION -- PERMUTATION IMPORTANCE")
print("=" * 80)


print(
    logistic_permutation_importance[
        [
            "Rank",
            "Feature",
            "Permutation_Importance_Mean",
            "Permutation_Importance_Std"
        ]
    ]
    .round(8)
    .to_string(index=False)
)


# Notebook cell 197
# ============================================================
# 02.10.14-- LOGISTIC PERMUTATION IMPORTANCE PLOT
# ============================================================

top_n = min(
    20,
    len(
        logistic_permutation_importance
    )
)


top_logistic_permutation = (
    logistic_permutation_importance
    .head(top_n)
    .sort_values(
        "Permutation_Importance_Mean"
    )
)


plt.figure(
    figsize=(11, 8)
)


plt.barh(
    range(
        len(
            top_logistic_permutation
        )
    ),
    top_logistic_permutation[
        "Permutation_Importance_Mean"
    ],
    xerr=top_logistic_permutation[
        "Permutation_Importance_Std"
    ],
    capsize=3
)


plt.axvline(
    0,
    linewidth=1
)


plt.yticks(
    range(
        len(
            top_logistic_permutation
        )
    ),
    top_logistic_permutation[
        "Feature"
    ]
)


plt.xlabel(
    "Decrease in Validation ROC-AUC After Permutation"
)


plt.ylabel(
    "Feature"
)


plt.title(
    "Logistic Regression -- Permutation Importance"
)


plt.grid(
    axis="x",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_10_logistic_permutation_importance.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 198
# ============================================================
# 02.10.15 -- TREE MODEL IMPORTANCE COMPARISON
# ============================================================

tree_importance_comparison = pd.DataFrame({

    "Feature":
        feature_columns
})


tree_importance_comparison = (
    tree_importance_comparison
    .merge(
        rf_regression_importance[
            [
                "Feature",
                "Importance"
            ]
        ].rename(
            columns={
                "Importance":
                    "Random_Forest_Importance"
            }
        ),
        on="Feature",
        how="left"
    )
    .merge(
        xgb_regression_importance[
            [
                "Feature",
                "Importance"
            ]
        ].rename(
            columns={
                "Importance":
                    "XGBoost_Importance"
            }
        ),
        on="Feature",
        how="left"
    )
)


tree_importance_comparison[
    "RF_Rank"
] = (
    tree_importance_comparison[
        "Random_Forest_Importance"
    ]
    .rank(
        ascending=False,
        method="min"
    )
)


tree_importance_comparison[
    "XGB_Rank"
] = (
    tree_importance_comparison[
        "XGBoost_Importance"
    ]
    .rank(
        ascending=False,
        method="min"
    )
)


tree_importance_comparison[
    "Mean_Rank"
] = (
    tree_importance_comparison[
        [
            "RF_Rank",
            "XGB_Rank"
        ]
    ]
    .mean(
        axis=1
    )
)


tree_importance_comparison = (
    tree_importance_comparison
    .sort_values(
        "Mean_Rank"
    )
    .reset_index(drop=True)
)


print("=" * 80)
print("TREE MODEL FEATURE IMPORTANCE COMPARISON")
print("=" * 80)


print(
    tree_importance_comparison
    .head(25)
    .round(6)
    .to_string(index=False)
)


# Notebook cell 199
# ============================================================
# 02.10.16 -- FEATURE IMPORTANCE CORRELATION
# ============================================================

rf_xgb_importance_correlation = (
    tree_importance_comparison[
        [
            "Random_Forest_Importance",
            "XGBoost_Importance"
        ]
    ]
    .corr()
    .iloc[0, 1]
)


print("=" * 80)
print("FEATURE IMPORTANCE CORRELATION")
print("=" * 80)


print(
    "Random Forest vs XGBoost:",
    round(
        rf_xgb_importance_correlation,
        6
    )
)


# Notebook cell 200
# ============================================================
# 02.10.17 -- MASTER FEATURE IMPORTANCE TABLE
# ============================================================

master_feature_importance = pd.DataFrame({

    "Feature":
        feature_columns
})


master_feature_importance = (
    master_feature_importance

    # Random Forest
    .merge(
        rf_regression_importance[
            [
                "Feature",
                "Rank",
                "Importance"
            ]
        ].rename(
            columns={
                "Rank":
                    "RF_Rank",

                "Importance":
                    "RF_Importance"
            }
        ),
        on="Feature",
        how="left"
    )

    # Logistic
    .merge(
        logistic_coefficients[
            [
                "Feature",
                "Rank",
                "Coefficient",
                "Absolute_Coefficient"
            ]
        ].rename(
            columns={
                "Rank":
                    "Logistic_Rank"
            }
        ),
        on="Feature",
        how="left"
    )

    # XGBoost
    .merge(
        xgb_regression_importance[
            [
                "Feature",
                "Rank",
                "Importance"
            ]
        ].rename(
            columns={
                "Rank":
                    "XGB_Rank",

                "Importance":
                    "XGB_Importance"
            }
        ),
        on="Feature",
        how="left"
    )

    # RF permutation
    .merge(
        rf_regression_permutation_importance[
            [
                "Feature",
                "Rank",
                "Permutation_Importance_Mean",
                "Permutation_Importance_Std"
            ]
        ].rename(
            columns={
                "Rank":
                    "RF_Permutation_Rank"
            }
        ),
        on="Feature",
        how="left"
    )

    # Logistic permutation
    .merge(
        logistic_permutation_importance[
            [
                "Feature",
                "Rank",
                "Permutation_Importance_Mean",
                "Permutation_Importance_Std"
            ]
        ].rename(
            columns={
                "Rank":
                    "Logistic_Permutation_Rank",

                "Permutation_Importance_Mean":
                    "Logistic_Permutation_Mean",

                "Permutation_Importance_Std":
                    "Logistic_Permutation_Std"
            }
        ),
        on="Feature",
        how="left"
    )
)


print("=" * 80)
print("MASTER FEATURE IMPORTANCE TABLE")
print("=" * 80)


print(
    master_feature_importance
    .head(30)
    .round(6)
    .to_string(index=False)
)


# Notebook cell 201
# ============================================================
# 02.10.18 -- CONSENSUS FEATURE RANKING
# ============================================================

rank_columns = [

    "RF_Rank",
    "Logistic_Rank",
    "XGB_Rank",
    "RF_Permutation_Rank",
    "Logistic_Permutation_Rank"
]


master_feature_importance[
    "Consensus_Rank"
] = (
    master_feature_importance[
        rank_columns
    ]
    .mean(
        axis=1
    )
)


master_feature_importance = (
    master_feature_importance
    .sort_values(
        "Consensus_Rank"
    )
    .reset_index(drop=True)
)


master_feature_importance[
    "Consensus_Position"
] = np.arange(
    1,
    len(
        master_feature_importance
    ) + 1
)


print("=" * 80)
print("CONSENSUS FEATURE RANKING")
print("=" * 80)


print(
    master_feature_importance[
        [
            "Consensus_Position",
            "Feature",
            "Consensus_Rank",
            "RF_Rank",
            "Logistic_Rank",
            "XGB_Rank",
            "RF_Permutation_Rank",
            "Logistic_Permutation_Rank"
        ]
    ]
    .round(4)
    .to_string(index=False)
)


# Notebook cell 202
# ============================================================
# 02.10.19 -- CONSENSUS FEATURE RANKING PLOT
# ============================================================

top_n = min(
    20,
    len(
        master_feature_importance
    )
)


top_consensus_features = (
    master_feature_importance
    .head(top_n)
    .sort_values(
        "Consensus_Rank",
        ascending=False
    )
)


plt.figure(
    figsize=(11, 8)
)


plt.barh(
    range(
        len(
            top_consensus_features
        )
    ),
    top_consensus_features[
        "Consensus_Rank"
    ]
)


plt.yticks(
    range(
        len(
            top_consensus_features
        )
    ),
    top_consensus_features[
        "Feature"
    ]
)


plt.xlabel(
    "Mean Rank Across Importance Methods"
)


plt.ylabel(
    "Feature"
)


plt.title(
    "FinSight -- Consensus Feature Ranking"
)


plt.grid(
    axis="x",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_10_consensus_feature_ranking.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 203
# ============================================================
# 02.10.20 -- TOP 10 FEATURE REPORT
# ============================================================

top_10_features = (
    master_feature_importance
    .head(10)
    .copy()
)


print("=" * 80)
print("FINSIGHT -- TOP 10 FEATURES")
print("=" * 80)


print(
    top_10_features[
        [
            "Consensus_Position",
            "Feature",
            "Consensus_Rank",
            "RF_Rank",
            "Logistic_Rank",
            "XGB_Rank",
            "RF_Permutation_Rank",
            "Logistic_Permutation_Rank"
        ]
    ]
    .round(4)
    .to_string(index=False)
)


# Notebook cell 204
# ============================================================
# 02.10.21 -- SAVE FEATURE IMPORTANCE RESULTS
# ============================================================

rf_regression_importance.to_csv(
    RESULTS_02_DIR /
    "02_10_random_forest_regression_feature_importance.csv",
    index=False
)


logistic_coefficients.to_csv(
    RESULTS_02_DIR /
    "02_10_logistic_regression_coefficients.csv",
    index=False
)


xgb_regression_importance.to_csv(
    RESULTS_02_DIR /
    "02_10_xgboost_regression_feature_importance.csv",
    index=False
)


xgb_classification_importance.to_csv(
    RESULTS_02_DIR /
    "02_10_xgboost_classification_feature_importance.csv",
    index=False
)


rf_regression_permutation_importance.to_csv(
    RESULTS_02_DIR /
    "02_10_random_forest_permutation_importance.csv",
    index=False
)


logistic_permutation_importance.to_csv(
    RESULTS_02_DIR /
    "02_10_logistic_permutation_importance.csv",
    index=False
)


tree_importance_comparison.to_csv(
    RESULTS_02_DIR /
    "02_10_tree_importance_comparison.csv",
    index=False
)


master_feature_importance.to_csv(
    RESULTS_02_DIR /
    "02_10_master_feature_importance.csv",
    index=False
)


top_10_features.to_csv(
    RESULTS_02_DIR /
    "02_10_top_10_features.csv",
    index=False
)


print(
    " All 02.10 feature-importance files saved."
)


# Notebook cell 205
# ============================================================
# 02.10.22 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 02.10 FEATURE IMPORTANCE COMPLETE")
print("=" * 80)


print("\nSelected regression model:")
print(
    best_regression_model
)


print("\nSelected classification model:")
print(
    best_classification_model
)


print("\n")
print("=" * 80)
print("TOP 10 CONSENSUS FEATURES")
print("=" * 80)


print(
    top_10_features[
        [
            "Consensus_Position",
            "Feature",
            "Consensus_Rank"
        ]
    ]
    .round(4)
    .to_string(index=False)
)


print("\n")
print(
    "Next: 02.11 -- SHAP Explainability"
)


print("=" * 80)


# Notebook cell 206
# ============================================================
# FinSight -- 02.11
# SHAP EXPLAINABILITY
#
# SAME NOTEBOOK
# ============================================================

import shap

print("=" * 80)
print("02.11 -- SHAP EXPLAINABILITY")
print("=" * 80)

print(
    "SHAP version:",
    shap.__version__
)


# Notebook cell 207
# ============================================================
# 02.11.2 -- SHAP: RANDOM FOREST REGRESSION
# ============================================================

print("=" * 80)
print("SHAP -- RANDOM FOREST REGRESSION")
print("=" * 80)


# ------------------------------------------------------------
# Create TreeExplainer
# ------------------------------------------------------------

rf_shap_explainer = shap.TreeExplainer(
    tuned_rf_regressor
)


# ------------------------------------------------------------
# Calculate SHAP values
# ------------------------------------------------------------

rf_shap_values = (
    rf_shap_explainer(
        X_validation
    )
)


print(
    " Random Forest SHAP values calculated."
)


print(
    "Number of observations:",
    X_validation.shape[0]
)


print(
    "Number of features:",
    X_validation.shape[1]
)


# Notebook cell 208
# ============================================================
# 02.11.3 -- RANDOM FOREST SHAP SUMMARY
# ============================================================

plt.figure(
    figsize=(11, 8)
)


shap.summary_plot(
    rf_shap_values,
    X_validation,
    show=False
)


plt.title(
    "Random Forest Regression -- SHAP Summary"
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_11_random_forest_SHAP_summary.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 209
# ============================================================
# 02.11.4 -- RANDOM FOREST SHAP BAR PLOT
# ============================================================

plt.figure(
    figsize=(11, 8)
)


shap.summary_plot(
    rf_shap_values,
    X_validation,
    plot_type="bar",
    show=False
)


plt.title(
    "Random Forest Regression -- Mean Absolute SHAP Importance"
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_11_random_forest_SHAP_bar.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 210
# ============================================================
# 02.11.5 -- NUMERICAL SHAP IMPORTANCE
# ============================================================

rf_shap_importance = pd.DataFrame({

    "Feature":
        X_validation.columns,

    "Mean_Absolute_SHAP":
        np.abs(
            rf_shap_values.values
        ).mean(
            axis=0
        )
})


rf_shap_importance = (
    rf_shap_importance
    .sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    )
    .reset_index(drop=True)
)


rf_shap_importance[
    "SHAP_Rank"
] = np.arange(
    1,
    len(
        rf_shap_importance
    ) + 1
)


print("=" * 80)
print("RANDOM FOREST -- SHAP IMPORTANCE")
print("=" * 80)


print(
    rf_shap_importance[
        [
            "SHAP_Rank",
            "Feature",
            "Mean_Absolute_SHAP"
        ]
    ]
    .round(8)
    .to_string(index=False)
)


# Notebook cell 211
# ============================================================
# 02.11.6 -- TOP SHAP DEPENDENCE PLOTS
# ============================================================

top_shap_features = (
    rf_shap_importance
    .head(6)
    ["Feature"]
    .tolist()
)


print("=" * 80)
print("TOP SHAP FEATURES")
print("=" * 80)


for rank, feature in enumerate(
    top_shap_features,
    start=1
):

    print(
        rank,
        feature
    )


# Notebook cell 212
# ============================================================
# 02.11.7 -- SHAP DEPENDENCE PLOTS
# ============================================================

for feature in top_shap_features:

    plt.figure(
        figsize=(9, 6)
    )


    shap.dependence_plot(
        feature,
        rf_shap_values.values,
        X_validation,
        show=False
    )


    plt.title(
        f"Random Forest SHAP Dependence -- {feature}"
    )


    plt.tight_layout()


    safe_feature_name = (
        feature
        .replace("/", "_")
        .replace(" ", "_")
    )


    plt.savefig(
        FIGURE_02_DIR /
        f"02_11_SHAP_dependence_{safe_feature_name}.png",
        dpi=200,
        bbox_inches="tight"
    )


    plt.show()

    plt.close()


# Notebook cell 213
# ============================================================
# 02.11.8-- SHAP: LOGISTIC REGRESSION
# ============================================================

print("=" * 80)
print("SHAP -- LOGISTIC REGRESSION")
print("=" * 80)


logistic_shap_explainer = shap.LinearExplainer(

    tuned_logistic_model,

    X_train_logistic
)


logistic_shap_values = (
    logistic_shap_explainer(
        X_validation_logistic
    )
)


print(
    " Logistic Regression SHAP values calculated."
)


# Notebook cell 214
# ============================================================
# 02.11.9 -- LOGISTIC SHAP SUMMARY
# ============================================================

plt.figure(
    figsize=(11, 8)
)


shap.summary_plot(
    logistic_shap_values,
    X_validation_logistic,
    show=False
)


plt.title(
    "Logistic Regression -- SHAP Summary"
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_11_logistic_SHAP_summary.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 215
# ============================================================
# 02.11.10 -- LOGISTIC SHAP IMPORTANCE
# ============================================================


logistic_shap_importance = pd.DataFrame({

    "Feature":
        feature_columns,

    "Mean_Absolute_SHAP":
        np.abs(
            logistic_shap_values.values
        ).mean(
            axis=0
        )
})


logistic_shap_importance = (
    logistic_shap_importance
    .sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    )
    .reset_index(drop=True)
)


logistic_shap_importance[
    "SHAP_Rank"
] = np.arange(
    1,
    len(
        logistic_shap_importance
    ) + 1
)


print("=" * 80)
print("LOGISTIC REGRESSION -- SHAP IMPORTANCE")
print("=" * 80)


print(
    logistic_shap_importance[
        [
            "SHAP_Rank",
            "Feature",
            "Mean_Absolute_SHAP"
        ]
    ]
    .round(8)
    .to_string(index=False)
)


# Notebook cell 216
# ============================================================
# 02.11.11 -- LOGISTIC SHAP BAR PLOT
# ============================================================

plt.figure(
    figsize=(11, 8)
)


shap.summary_plot(
    logistic_shap_values,
    X_validation_logistic,
    plot_type="bar",
    show=False
)


plt.title(
    "Logistic Regression -- Mean Absolute SHAP Importance"
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_11_logistic_SHAP_bar.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 217
# ============================================================
# 02.11.12 -- RANDOM FOREST IMPORTANCE VS SHAP
# ============================================================

rf_importance_vs_shap = (
    rf_regression_importance[
        [
            "Feature",
            "Importance",
            "Rank"
        ]
    ]
    .rename(
        columns={
            "Importance":
                "RF_Importance",

            "Rank":
                "RF_Importance_Rank"
        }
    )
    .merge(
        rf_shap_importance[
            [
                "Feature",
                "Mean_Absolute_SHAP",
                "SHAP_Rank"
            ]
        ],
        on="Feature",
        how="left"
    )
)


print("=" * 80)
print("RANDOM FOREST -- IMPORTANCE VS SHAP")
print("=" * 80)


print(
    rf_importance_vs_shap
    .sort_values(
        "SHAP_Rank"
    )
    .round(8)
    .to_string(index=False)
)


# Notebook cell 218
# ============================================================
# 02.11.13 -- RANK CORRELATION
# ============================================================

rf_importance_shap_rank_correlation = (
    rf_importance_vs_shap[
        [
            "RF_Importance_Rank",
            "SHAP_Rank"
        ]
    ]
    .corr(
        method="spearman"
    )
    .iloc[0, 1]
)


print("=" * 80)
print("RANDOM FOREST -- IMPORTANCE VS SHAP RANK CORRELATION")
print("=" * 80)


print(
    "Spearman rank correlation:",
    round(
        rf_importance_shap_rank_correlation,
        6
    )
)


# Notebook cell 219
# ============================================================
# 02.11.14 -- INDIVIDUAL RANDOM FOREST PREDICTION
# ============================================================

observation_number = 0


print("=" * 80)
print("INDIVIDUAL RANDOM FOREST PREDICTION")
print("=" * 80)


print(
    "Observation:",
    observation_number
)


print(
    "Actual return:",
    y_validation_regression.iloc[
        observation_number
    ]
)


print(
    "Predicted return:",
    tuned_rf_regressor.predict(
        X_validation.iloc[
            [observation_number]
        ]
    )[0]
)


# Notebook cell 220
# ============================================================
# 02.11.15 -- INDIVIDUAL SHAP WATERFALL
# ============================================================

observation_shap = (
    rf_shap_values[
        observation_number
    ]
)


shap.plots.waterfall(
    observation_shap,
    max_display=15,
    show=False
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_11_random_forest_individual_waterfall.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 221
# ============================================================
# 02.11.16 -- SAVE SHAP RESULTS
# ============================================================

rf_shap_importance.to_csv(
    RESULTS_02_DIR /
    "02_11_random_forest_SHAP_importance.csv",
    index=False
)


logistic_shap_importance.to_csv(
    RESULTS_02_DIR /
    "02_11_logistic_SHAP_importance.csv",
    index=False
)


rf_importance_vs_shap.to_csv(
    RESULTS_02_DIR /
    "02_11_random_forest_importance_vs_SHAP.csv",
    index=False
)


print(
    " SHAP result tables saved."
)


# Notebook cell 222
# ============================================================
# 02.11.17 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 02.11 SHAP COMPLETE")
print("=" * 80)


print("\nTop Random Forest SHAP features:")


print(
    rf_shap_importance
    .head(10)
    .round(8)
    .to_string(index=False)
)


print("\n")
print("Top Logistic Regression SHAP features:")


print(
    logistic_shap_importance
    .head(10)
    .round(8)
    .to_string(index=False)
)


print("\n")
print(
    "Random Forest importance vs SHAP "
    "Spearman correlation:",
    round(
        rf_importance_shap_rank_correlation,
        6
    )
)


print("\n")
print("=" * 80)
print("02.11 COMPLETE")
print("=" * 80)


print(
    "\nNext: 02.12 -- Model Diagnostics & Error Analysis"
)


# Notebook cell 223
# ============================================================
# FinSight -- 02.12
# MODEL DIAGNOSTICS & ERROR ANALYSIS
#
# ============================================================

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

from sklearn.calibration import calibration_curve

print("=" * 80)
print("02.12 -- MODEL DIAGNOSTICS & ERROR ANALYSIS")
print("=" * 80)


# Notebook cell 224
# ============================================================
# 02.12.2 -- VALIDATION PREDICTIONS
# ============================================================

# ------------------------------------------------------------
# Random Forest Regression
# ------------------------------------------------------------

rf_validation_prediction = (
    tuned_rf_regressor
    .predict(
        X_validation
    )
)


# ------------------------------------------------------------
# Logistic Regression Classification
# ------------------------------------------------------------

logistic_validation_probability = (
    tuned_logistic_model
    .predict_proba(
        X_validation_logistic
    )[:, 1]
)


logistic_validation_prediction = (
    logistic_validation_probability >= 0.50
).astype(int)


print(" Validation predictions generated.")


# Notebook cell 225
# ============================================================
# 02.12.3 -- RANDOM FOREST REGRESSION RESIDUALS
# ============================================================

regression_diagnostics = pd.DataFrame({

    "Actual_Return":
        y_validation_regression
        .reset_index(drop=True),

    "Predicted_Return":
        pd.Series(
            rf_validation_prediction
        ),

})


regression_diagnostics[
    "Residual"
] = (
    regression_diagnostics[
        "Actual_Return"
    ]
    -
    regression_diagnostics[
        "Predicted_Return"
    ]
)


regression_diagnostics[
    "Absolute_Error"
] = (
    regression_diagnostics[
        "Residual"
    ].abs()
)


regression_diagnostics[
    "Squared_Error"
] = (
    regression_diagnostics[
        "Residual"
    ] ** 2
)


print("=" * 80)
print("REGRESSION RESIDUAL SUMMARY")
print("=" * 80)


print(
    regression_diagnostics[
        [
            "Actual_Return",
            "Predicted_Return",
            "Residual",
            "Absolute_Error"
        ]
    ]
    .describe()
    .round(8)
)


# Notebook cell 226
# ============================================================
# 02.12.4 -- ACTUAL VS PREDICTED
# ============================================================

plt.figure(
    figsize=(11, 7)
)


plt.scatter(
    regression_diagnostics[
        "Actual_Return"
    ],
    regression_diagnostics[
        "Predicted_Return"
    ],
    alpha=0.45
)


min_value = min(
    regression_diagnostics[
        "Actual_Return"
    ].min(),

    regression_diagnostics[
        "Predicted_Return"
    ].min()
)


max_value = max(
    regression_diagnostics[
        "Actual_Return"
    ].max(),

    regression_diagnostics[
        "Predicted_Return"
    ].max()
)


plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--",
    linewidth=1.5
)


plt.xlabel(
    "Actual SPY Return"
)


plt.ylabel(
    "Predicted SPY Return"
)


plt.title(
    "Random Forest Regression -- Actual vs Predicted Returns"
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_12_actual_vs_predicted_returns.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 227
# ============================================================
# 02.12.5 -- RESIDUAL DISTRIBUTION
# ============================================================

plt.figure(
    figsize=(11, 6)
)


plt.hist(
    regression_diagnostics[
        "Residual"
    ],
    bins=60,
    density=True,
    alpha=0.75
)


plt.axvline(
    0,
    linestyle="--",
    linewidth=1.5
)


plt.xlabel(
    "Residual"
)


plt.ylabel(
    "Density"
)


plt.title(
    "Random Forest Regression -- Residual Distribution"
)


plt.grid(
    axis="y",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_12_residual_distribution.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 228
# ============================================================
# 02.12.6 -- RESIDUALS VS PREDICTED
# ============================================================

plt.figure(
    figsize=(11, 7)
)


plt.scatter(
    regression_diagnostics[
        "Predicted_Return"
    ],
    regression_diagnostics[
        "Residual"
    ],
    alpha=0.45
)


plt.axhline(
    0,
    linestyle="--",
    linewidth=1.5
)


plt.xlabel(
    "Predicted Return"
)


plt.ylabel(
    "Residual"
)


plt.title(
    "Random Forest Regression -- Residuals vs Predicted"
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_12_residuals_vs_predicted.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 229
# ============================================================
# 02.12.7 -- RESIDUAL AUTOCORRELATION
# ============================================================

from statsmodels.graphics.tsaplots import plot_acf


plt.figure(
    figsize=(11, 6)
)


plot_acf(
    regression_diagnostics[
        "Residual"
    ],
    lags=30,
    alpha=0.05
)


plt.title(
    "Random Forest Regression -- Residual Autocorrelation"
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_12_residual_autocorrelation.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 230
# ============================================================
# 02.12.8 -- ERROR BY RETURN MAGNITUDE
# ============================================================

regression_diagnostics[
    "Absolute_Actual_Return"
] = (
    regression_diagnostics[
        "Actual_Return"
    ].abs()
)


regression_diagnostics[
    "Return_Magnitude_Group"
] = pd.qcut(
    regression_diagnostics[
        "Absolute_Actual_Return"
    ],
    q=4,
    duplicates="drop"
)


error_by_magnitude = (
    regression_diagnostics
    .groupby(
        "Return_Magnitude_Group",
        observed=True
    )
    .agg({

        "Absolute_Error":
            ["mean", "median"],

        "Squared_Error":
            "mean",

        "Actual_Return":
            "mean"
    })
)


error_by_magnitude.columns = [

    "MAE_Mean",
    "MAE_Median",
    "MSE_Mean",
    "Actual_Return_Mean"
]


error_by_magnitude = (
    error_by_magnitude
    .reset_index()
)


print("=" * 80)
print("REGRESSION ERROR BY RETURN MAGNITUDE")
print("=" * 80)


print(
    error_by_magnitude
    .round(8)
    .to_string(index=False)
)


# Notebook cell 231
# ============================================================
# 02.12.9 -- CONFUSION MATRIX
# ============================================================

classification_cm = confusion_matrix(

    y_validation_classification,

    logistic_validation_prediction
)


print("=" * 80)
print("LOGISTIC REGRESSION -- CONFUSION MATRIX")
print("=" * 80)


print(
    classification_cm
)


# Notebook cell 232
# ============================================================
# 02.12.10 -- CONFUSION MATRIX PLOT
# ============================================================

plt.figure(
    figsize=(7, 6)
)


ConfusionMatrixDisplay(
    confusion_matrix=classification_cm,
    display_labels=[
        "Negative Return",
        "Positive Return"
    ]
).plot(
    ax=plt.gca()
)


plt.title(
    "Logistic Regression -- Validation Confusion Matrix"
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_12_logistic_confusion_matrix.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 233
# ============================================================
# 02.12.11 -- ROC CURVE
# ============================================================

fpr, tpr, thresholds = roc_curve(

    y_validation_classification,

    logistic_validation_probability
)


roc_auc_value = auc(
    fpr,
    tpr
)


plt.figure(
    figsize=(8, 7)
)


plt.plot(
    fpr,
    tpr,
    linewidth=2,
    label=f"Logistic Regression AUC = {roc_auc_value:.4f}"
)


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1.5,
    label="Random Classifier"
)


plt.xlabel(
    "False Positive Rate"
)


plt.ylabel(
    "True Positive Rate"
)


plt.title(
    "Logistic Regression -- ROC Curve"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_12_logistic_ROC_curve.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


print(
    "Validation ROC-AUC:",
    round(
        roc_auc_value,
        6
    )
)


# Notebook cell 234
# ============================================================
# 02.12.12 -- PREDICTED PROBABILITY DISTRIBUTION
# ============================================================

plt.figure(
    figsize=(11, 6)
)


plt.hist(
    logistic_validation_probability[
        y_validation_classification.reset_index(drop=True) == 0
    ],
    bins=30,
    alpha=0.60,
    density=True,
    label="Actual Negative Return"
)


plt.hist(
    logistic_validation_probability[
        y_validation_classification.reset_index(drop=True) == 1
    ],
    bins=30,
    alpha=0.60,
    density=True,
    label="Actual Positive Return"
)


plt.axvline(
    0.50,
    linestyle="--",
    linewidth=1.5
)


plt.xlabel(
    "Predicted Probability of Positive Return"
)


plt.ylabel(
    "Density"
)


plt.title(
    "Logistic Regression -- Predicted Probability Distribution"
)


plt.legend()


plt.grid(
    axis="y",
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_02_DIR /
    "02_12_logistic_probability_distribution.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 235
# ============================================================
# 02.12.13 -- PERFORMANCE BY MODEL CONFIDENCE
# ============================================================

classification_diagnostics = pd.DataFrame({

    "Actual":
        y_validation_classification
        .reset_index(drop=True),

    "Probability":
        logistic_validation_probability
})


classification_diagnostics[
    "Prediction"
] = (
    classification_diagnostics[
        "Probability"
    ] >= 0.50
).astype(int)


classification_diagnostics[
    "Confidence"
] = (
    classification_diagnostics[
        "Probability"
    ] - 0.50
).abs()


classification_diagnostics[
    "Confidence_Bin"
] = pd.cut(

    classification_diagnostics[
        "Confidence"
    ],

    bins=[
        0.00,
        0.05,
        0.10,
        0.15,
        0.20,
        0.25,
        0.50
    ],

    include_lowest=True
)


confidence_results = (
    classification_diagnostics
    .groupby(
        "Confidence_Bin",
        observed=True
    )
    .agg({

        "Actual":
            ["count", "mean"],

        "Prediction":
            "mean"
    })
)


confidence_results.columns = [

    "Observations",
    "Actual_Positive_Rate",
    "Predicted_Positive_Rate"
]


confidence_results = (
    confidence_results
    .reset_index()
)


print("=" * 80)
print("CLASSIFICATION PERFORMANCE BY CONFIDENCE")
print("=" * 80)


print(
    confidence_results
    .round(6)
    .to_string(index=False)
)


# Notebook cell 236
# ============================================================
# 02.12.14 -- CHECK VIX FEATURES
# ============================================================

vix_features = [
    feature
    for feature in feature_columns
    if "VIX" in feature.upper()
]


print("=" * 80)
print("VIX FEATURES AVAILABLE")
print("=" * 80)


for feature in vix_features:

    print(
        feature
    )


# Notebook cell 237
# ============================================================
# 02.12.15 -- VOLATILITY REGIME ANALYSIS
# ============================================================

if "VIX_Lag_1" in X_validation.columns:

    regime_data = pd.DataFrame({

        "Actual_Return":
            y_validation_regression
            .reset_index(drop=True),

        "Predicted_Return":
            rf_validation_prediction,

        "VIX":
            X_validation[
                "VIX_Lag_1"
            ]
            .reset_index(drop=True)
    })


    regime_data[
        "Absolute_Error"
    ] = (
        regime_data[
            "Actual_Return"
        ]
        -
        regime_data[
            "Predicted_Return"
        ]
    ).abs()


    regime_data[
        "Volatility_Regime"
    ] = pd.qcut(

        regime_data[
            "VIX"
        ],

        q=3,

        labels=[
            "Low VIX",
            "Medium VIX",
            "High VIX"
        ],

        duplicates="drop"
    )


    regime_performance = (
        regime_data
        .groupby(
            "Volatility_Regime",
            observed=True
        )
        .agg({

            "Absolute_Error":
                ["mean", "median"],

            "Actual_Return":
                "std",

            "VIX":
                "mean"
        })
    )


    regime_performance.columns = [

        "MAE",
        "Median_Absolute_Error",
        "Return_Volatility",
        "Average_VIX"
    ]


    regime_performance = (
        regime_performance
        .reset_index()
    )


    print("=" * 80)
    print("RANDOM FOREST -- PERFORMANCE BY VIX REGIME")
    print("=" * 80)


    print(
        regime_performance
        .round(8)
        .to_string(index=False)
    )

else:

    print(
        "VIX_Lag_1 is not available."
    )


# Notebook cell 238
# ============================================================
# 02.12.16 -- SAVE DIAGNOSTIC RESULTS
# ============================================================

regression_diagnostics.to_csv(
    RESULTS_02_DIR /
    "02_12_regression_validation_diagnostics.csv",
    index=False
)


error_by_magnitude.to_csv(
    RESULTS_02_DIR /
    "02_12_regression_error_by_return_magnitude.csv",
    index=False
)


classification_diagnostics.to_csv(
    RESULTS_02_DIR /
    "02_12_classification_validation_diagnostics.csv",
    index=False
)


confidence_results.to_csv(
    RESULTS_02_DIR /
    "02_12_classification_confidence_analysis.csv",
    index=False
)


if "regime_performance" in globals():

    regime_performance.to_csv(
        RESULTS_02_DIR /
        "02_12_vix_regime_performance.csv",
        index=False
    )


print(
    " Diagnostic tables saved."
)


# Notebook cell 239
# ============================================================
# 02.12.17 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 02.12 MODEL DIAGNOSTICS COMPLETE")
print("=" * 80)


print("\nREGRESSION:")

print(
    "MAE:",
    round(
        regression_diagnostics[
            "Absolute_Error"
        ].mean(),
        8
    )
)


print(
    "RMSE:",
    round(
        np.sqrt(
            regression_diagnostics[
                "Squared_Error"
            ].mean()
        ),
        8
    )
)


print(
    "Residual mean:",
    round(
        regression_diagnostics[
            "Residual"
        ].mean(),
        8
    )
)


print("\nCLASSIFICATION:")


print(
    "Accuracy:",
    round(
        (
            classification_diagnostics[
                "Actual"
            ]
            ==
            classification_diagnostics[
                "Prediction"
            ]
        ).mean(),
        6
    )
)


print(
    "ROC-AUC:",
    round(
        roc_auc_value,
        6
    )
)


print("\n")


if "regime_performance" in globals():

    print(
        "VIX regime analysis completed."
    )


print("=" * 80)
print("02.12 COMPLETE")
print("=" * 80)


print(
    "\nNext: 02.13 -- Classical ML Section Final Report"
)


# Notebook cell 240
# ============================================================
# FinSight -- 02.13
# CLASSICAL ML FINAL REPORT
#
# SAME NOTEBOOK
# ============================================================

print("=" * 80)
print("FINSIGHT -- SECTION 02 FINAL REPORT")
print("=" * 80)


# ------------------------------------------------------------
# Regression summary
# ------------------------------------------------------------

final_regression_summary = pd.DataFrame({

    "Metric": [
        "MAE",
        "RMSE",
        "R2",
        "Actual-Predicted Correlation"
    ],

    "Random_Forest": [

        rf_test_metrics["MAE"],

        rf_test_metrics["RMSE"],

        rf_test_metrics["R2"],

        rf_test_metrics[
            "Actual_Predicted_Correlation"
        ]
    ],

    "Tuned_Random_Forest": [

        tuned_rf_test_metrics["MAE"],

        tuned_rf_test_metrics["RMSE"],

        tuned_rf_test_metrics["R2"],

        tuned_rf_test_metrics[
            "Actual_Predicted_Correlation"
        ]
    ],

    "XGBoost": [

        xgb_test_metrics["MAE"],

        xgb_test_metrics["RMSE"],

        xgb_test_metrics["R2"],

        xgb_test_metrics[
            "Actual_Predicted_Correlation"
        ]
    ],

    "Tuned_XGBoost": [

        tuned_xgb_test_metrics["MAE"],

        tuned_xgb_test_metrics["RMSE"],

        tuned_xgb_test_metrics["R2"],

        tuned_xgb_test_metrics[
            "Actual_Predicted_Correlation"
        ]
    ]
})


print("\n")
print("=" * 80)
print("FINAL REGRESSION COMPARISON")
print("=" * 80)


print(
    final_regression_summary
    .round(8)
    .to_string(index=False)
)


# Notebook cell 241
# ============================================================
# 02.13.2 -- FINAL CLASSIFICATION SUMMARY
# ============================================================

final_classification_summary = pd.DataFrame({

    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC-AUC",
        "Average Precision",
        "Log Loss",
        "Brier Score"
    ],

    "Logistic Regression": [

        logistic_test_metrics["Accuracy"],
        logistic_test_metrics["Precision"],
        logistic_test_metrics["Recall"],
        logistic_test_metrics["F1"],
        logistic_test_metrics["ROC_AUC"],
        logistic_test_metrics["Average_Precision"],
        logistic_test_metrics["Log_Loss"],
        logistic_test_metrics["Brier_Score"]
    ],

    "Tuned Logistic Regression": [

        tuned_logistic_test_metrics["Accuracy"],
        tuned_logistic_test_metrics["Precision"],
        tuned_logistic_test_metrics["Recall"],
        tuned_logistic_test_metrics["F1"],
        tuned_logistic_test_metrics["ROC_AUC"],
        tuned_logistic_test_metrics["Average_Precision"],
        tuned_logistic_test_metrics["Log_Loss"],
        tuned_logistic_test_metrics["Brier_Score"]
    ],

    "Random Forest": [

        rf_test_classification_metrics["Accuracy"],
        rf_test_classification_metrics["Precision"],
        rf_test_classification_metrics["Recall"],
        rf_test_classification_metrics["F1"],
        rf_test_classification_metrics["ROC_AUC"],
        rf_test_classification_metrics["Average_Precision"],
        rf_test_classification_metrics["Log_Loss"],
        rf_test_classification_metrics["Brier_Score"]
    ],

    "Tuned Random Forest": [

        tuned_rf_classification_test_metrics["Accuracy"],
        tuned_rf_classification_test_metrics["Precision"],
        tuned_rf_classification_test_metrics["Recall"],
        tuned_rf_classification_test_metrics["F1"],
        tuned_rf_classification_test_metrics["ROC_AUC"],
        tuned_rf_classification_test_metrics["Average_Precision"],
        tuned_rf_classification_test_metrics["Log_Loss"],
        tuned_rf_classification_test_metrics["Brier_Score"]
    ],

    "XGBoost": [

        xgb_test_classification_metrics["Accuracy"],
        xgb_test_classification_metrics["Precision"],
        xgb_test_classification_metrics["Recall"],
        xgb_test_classification_metrics["F1"],
        xgb_test_classification_metrics["ROC_AUC"],
        xgb_test_classification_metrics["Average_Precision"],
        xgb_test_classification_metrics["Log_Loss"],
        xgb_test_classification_metrics["Brier_Score"]
    ],

    "Tuned XGBoost": [

        tuned_xgb_classification_test_metrics["Accuracy"],
        tuned_xgb_classification_test_metrics["Precision"],
        tuned_xgb_classification_test_metrics["Recall"],
        tuned_xgb_classification_test_metrics["F1"],
        tuned_xgb_classification_test_metrics["ROC_AUC"],
        tuned_xgb_classification_test_metrics["Average_Precision"],
        tuned_xgb_classification_test_metrics["Log_Loss"],
        tuned_xgb_classification_test_metrics["Brier_Score"]
    ]
})


print("\n")
print("=" * 80)
print("FINAL CLASSIFICATION COMPARISON")
print("=" * 80)


print(
    final_classification_summary
    .round(6)
    .to_string(index=False)
)


# Notebook cell 242
# ============================================================
# 02.13.3 -- CV STABILITY SUMMARY
# ============================================================

print("\n")
print("=" * 80)
print("REGRESSION -- CV STABILITY")
print("=" * 80)


print(
    regression_cv_summary
    .sort_values(
        "RMSE_Mean"
    )
    .round(8)
    .to_string(index=False)
)


print("\n")
print("=" * 80)
print("CLASSIFICATION -- CV STABILITY")
print("=" * 80)


print(
    classification_cv_summary
    .sort_values(
        "ROC_AUC_Mean",
        ascending=False
    )
    .round(6)
    .to_string(index=False)
)


# Notebook cell 243
# ============================================================
# 02.13.4 -- FINAL FEATURE IMPORTANCE REPORT
# ============================================================

print("\n")
print("=" * 80)
print("TOP 15 FEATURES -- CONSENSUS")
print("=" * 80)


print(
    master_feature_importance
    .head(15)[
        [
            "Consensus_Position",
            "Feature",
            "Consensus_Rank"
        ]
    ]
    .round(4)
    .to_string(index=False)
)


print("\n")
print("=" * 80)
print("TOP 15 RANDOM FOREST SHAP FEATURES")
print("=" * 80)


print(
    rf_shap_importance
    .head(15)
    .round(8)
    .to_string(index=False)
)


print("\n")
print("=" * 80)
print("TOP 15 LOGISTIC SHAP FEATURES")
print("=" * 80)


print(
    logistic_shap_importance
    .head(15)
    .round(8)
    .to_string(index=False)
)


# Notebook cell 244
# ============================================================
# 02.13.5 -- VIX REGIME SUMMARY
# ============================================================

print("\n")
print("=" * 80)
print("REGRESSION PERFORMANCE BY VIX REGIME")
print("=" * 80)


if "regime_performance" in globals():

    print(
        regime_performance
        .round(8)
        .to_string(index=False)
    )

else:

    print(
        "VIX regime analysis not available."
    )


# Notebook cell 245
# ============================================================
# 02.13.6 -- AUTOMATIC MODEL SELECTION SUMMARY
# ============================================================

best_regression_row = (
    regression_cv_summary
    .sort_values(
        "RMSE_Mean",
        ascending=True
    )
    .iloc[0]
)


best_classification_row = (
    classification_cv_summary
    .sort_values(
        "ROC_AUC_Mean",
        ascending=False
    )
    .iloc[0]
)


section_02_model_summary = pd.DataFrame({

    "Task": [
        "Regression",
        "Classification"
    ],

    "Selected_Model": [

        best_regression_row["Model"],

        best_classification_row["Model"]
    ],

    "Primary_Metric": [

        "CV RMSE",

        "CV ROC-AUC"
    ],

    "Mean_Performance": [

        best_regression_row[
            "RMSE_Mean"
        ],

        best_classification_row[
            "ROC_AUC_Mean"
        ]
    ],

    "Standard_Deviation": [

        best_regression_row[
            "RMSE_Std"
        ],

        best_classification_row[
            "ROC_AUC_Std"
        ]
    ]
})


print("\n")
print("=" * 80)
print("SECTION 02 -- SELECTED MODELS")
print("=" * 80)


print(
    section_02_model_summary
    .round(8)
    .to_string(index=False)
)


# Notebook cell 246
# ============================================================
# 02.13.7 -- SECTION 02 RESEARCH CONCLUSIONS
# ============================================================

print("\n")
print("=" * 80)
print("SECTION 02 -- RESEARCH CONCLUSIONS")
print("=" * 80)


print("\n1. REGRESSION")


print(
    f"Selected model: "
    f"{best_regression_row['Model']}"
)


print(
    f"Mean CV RMSE: "
    f"{best_regression_row['RMSE_Mean']:.6f}"
)


print(
    "The regression models show limited "
    "out-of-sample predictive power for "
    "next-period SPY returns."
)


print("\n2. CLASSIFICATION")


print(
    f"Selected model: "
    f"{best_classification_row['Model']}"
)


print(
    f"Mean CV ROC-AUC: "
    f"{best_classification_row['ROC_AUC_Mean']:.6f}"
)


print(
    "Directional prediction remains weak, "
    "with ROC-AUC only modestly above the "
    "random-classifier benchmark of 0.50."
)


print("\n3. FEATURE IMPORTANCE")


print(
    "Lagged SPY returns, volatility measures, "
    "trend indicators, momentum variables, "
    "and cross-asset variables appear among "
    "the most consistently important predictors."
)


print("\n4. SHAP")


print(
    f"Random Forest impurity importance and "
    f"SHAP importance have Spearman correlation "
    f"of {rf_importance_shap_rank_correlation:.4f}."
)


print(
    "This indicates substantial agreement between "
    "the two importance methodologies."
)


print("\n5. VOLATILITY REGIMES")


print(
    "Prediction error increases substantially "
    "as VIX rises."
)


print(
    "The highest-volatility regime therefore "
    "represents a substantially more difficult "
    "prediction environment."
)


print("\n6. RESEARCH IMPLICATION")


print(
    "The results motivate explicit volatility "
    "modelling and nonlinear temporal models."
)


print(
    "These findings provide the motivation for "
    "the subsequent GARCH, LSTM and Transformer "
    "sections of FinSight."
)


# Notebook cell 247
# ============================================================
# 02.13.8 -- SAVE SECTION 02 MASTER RESULTS
# ============================================================

final_regression_summary.to_csv(
    RESULTS_02_DIR /
    "02_13_final_regression_summary.csv",
    index=False
)


final_classification_summary.to_csv(
    RESULTS_02_DIR /
    "02_13_final_classification_summary.csv",
    index=False
)


section_02_model_summary.to_csv(
    RESULTS_02_DIR /
    "02_13_selected_models.csv",
    index=False
)


if "regime_performance" in globals():

    regime_performance.to_csv(
        RESULTS_02_DIR /
        "02_13_final_vix_regime_analysis.csv",
        index=False
    )


print(
    " Section 02 master result files saved."
)


# Notebook cell 248
# ============================================================
# 02.13.9 -- SECTION 02 FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- SECTION 02 COMPLETE")
print("=" * 80)


print("\nCURRENT SELECTED MODELS")


print(
    section_02_model_summary
    .round(8)
    .to_string(index=False)
)


print("\n")


print(
    "Feature importance analysis: COMPLETE"
)


print(
    "SHAP explainability: COMPLETE"
)


print(
    "Residual diagnostics: COMPLETE"
)


print(
    "VIX regime analysis: COMPLETE"
)


print("\n")
print("=" * 80)
print("SECTION 02 -- CLASSICAL ML & XGBOOST -- COMPLETE")
print("=" * 80)


print("\n")
print(
    "NEXT SECTION:"
)


print(
    "03 -- GARCH & VOLATILITY"
)


print("=" * 80)
