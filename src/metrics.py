"""Predictive model evaluation metrics."""


import numpy as np
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, accuracy_score, average_precision_score, brier_score_loss, f1_score, log_loss, precision_score, recall_score, roc_auc_score)


# Original notebook cell 21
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


# Original notebook cell 43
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
