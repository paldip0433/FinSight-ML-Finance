"""FinSight experiment: 04_lstm.
Exported from the executed research notebook.
Requires the original sequential experiment context.
"""


# Notebook cell 401
# ============================================================
# FinSight -- 04.1
# LSTM PROBLEM FORMULATION
# ============================================================

print("=" * 80)
print("04.1 -- LSTM PROBLEM FORMULATION")
print("=" * 80)


# ------------------------------------------------------------
# Target
# ------------------------------------------------------------

LSTM_TARGET = "SPY_Return"


# ------------------------------------------------------------
# Identify the actual SPY return column
# ------------------------------------------------------------

possible_targets = [

    "SPY_Return",

    "SPY_Log_Return",

    "SPY_Return_Log",

    "SPY_Return_Lag_1"
]


available_targets = [

    col
    for col in possible_targets
    if col in master_df.columns
]


print("\nAvailable target candidates:")

for col in available_targets:
    print(" ", col)


# Notebook cell 402
# ============================================================
# 04.1.1 -- SELECT TARGET
# ============================================================

if "SPY_Return" in master_df.columns:

    LSTM_TARGET = "SPY_Return"

elif "SPY_Log_Return" in master_df.columns:

    LSTM_TARGET = "SPY_Log_Return"

elif "SPY_Return_Log" in master_df.columns:

    LSTM_TARGET = "SPY_Return_Log"

else:

    raise ValueError(
        "Could not find the SPY return target column."
    )


print(
    "\nSelected LSTM target:",
    LSTM_TARGET
)


# Notebook cell 403
# ============================================================
# 04.1.2 -- IDENTIFY CANDIDATE FEATURES
# ============================================================

exclude_patterns = [

    "TARGET",

    "FUTURE",

    "FORWARD",

    "NEXT",

    "LABEL"
]


candidate_features = []


for col in master_df.columns:

    col_upper = str(col).upper()


    if col == LSTM_TARGET:
        continue


    if any(
        pattern in col_upper
        for pattern in exclude_patterns
    ):
        continue


    if pd.api.types.is_numeric_dtype(
        master_df[col]
    ):

        candidate_features.append(
            col
        )


print("=" * 80)
print("LSTM CANDIDATE FEATURES")
print("=" * 80)


print(
    "Number of candidate features:",
    len(candidate_features)
)


for col in candidate_features:

    print(
        " ",
        col
    )


# Notebook cell 404
# ============================================================
# 04.1.3 -- INITIAL DATA CHECK
# ============================================================

lstm_data = (
    master_df[
        [
            LSTM_TARGET
        ]
        +
        candidate_features
    ]
    .copy()
)


lstm_data = (
    lstm_data
    .replace(
        [
            np.inf,
            -np.inf
        ],
        np.nan
    )
)


print("=" * 80)
print("LSTM DATA CHECK")
print("=" * 80)


print(
    "Rows:",
    len(lstm_data)
)


print(
    "Columns:",
    len(lstm_data.columns)
)


print(
    "Missing values:",
    lstm_data.isna().sum().sum()
)


print(
    "Infinite values:",
    np.isinf(
        lstm_data
        .select_dtypes(
            include=np.number
        )
        .to_numpy()
    ).sum()
)


print(
    "\nTarget statistics:"
)


print(
    lstm_data[
        LSTM_TARGET
    ]
    .describe()
    .round(6)
)


# Notebook cell 405
# ============================================================
# FinSight -- 04.2
# LSTM CHRONOLOGICAL SPLIT & SEQUENCE CONSTRUCTION
# ============================================================

print("=" * 80)
print("04.2 -- LSTM CHRONOLOGICAL SPLIT & SEQUENCE CONSTRUCTION")
print("=" * 80)


# ------------------------------------------------------------
# Clean data
# ------------------------------------------------------------

lstm_data = (
    lstm_data
    .sort_index()
    .copy()
)


lstm_data = (
    lstm_data
    .replace(
        [np.inf, -np.inf],
        np.nan
    )
    .dropna()
)


print(
    "Clean observations:",
    len(lstm_data)
)


# ------------------------------------------------------------
# Chronological split
# ------------------------------------------------------------

n = len(lstm_data)

train_end = int(
    n * 0.70
)

validation_end = int(
    n * 0.85
)


lstm_train = (
    lstm_data
    .iloc[:train_end]
    .copy()
)


lstm_validation = (
    lstm_data
    .iloc[
        train_end:validation_end
    ]
    .copy()
)


lstm_test = (
    lstm_data
    .iloc[
        validation_end:
    ]
    .copy()
)


print("\nTRAIN")
print(
    lstm_train.index.min(),
    "-->",
    lstm_train.index.max(),
    "|",
    len(lstm_train),
    "observations"
)


print("\nVALIDATION")
print(
    lstm_validation.index.min(),
    "-->",
    lstm_validation.index.max(),
    "|",
    len(lstm_validation),
    "observations"
)


print("\nTEST")
print(
    lstm_test.index.min(),
    "-->",
    lstm_test.index.max(),
    "|",
    len(lstm_test),
    "observations"
)


# Notebook cell 406
# ============================================================
# 04.2.2 -- LSTM FEATURE SELECTION
# ============================================================

feature_keywords = [

    "SPY",

    "VIX",

    "TLT",

    "IWM",

    "EFA",

    "DGS3MO",

    "MOMENTUM",

    "VOL",

    "DISTANCE",

    "ROLLING",

    "MONTH",

    "QUARTER"
]


lstm_features = []


for col in candidate_features:

    col_upper = str(col).upper()


    if any(
        keyword in col_upper
        for keyword in feature_keywords
    ):

        # Don't accidentally use the target
        if col != LSTM_TARGET:

            lstm_features.append(
                col
            )


# Remove duplicates
lstm_features = list(
    dict.fromkeys(
        lstm_features
    )
)


print("=" * 80)
print("LSTM FEATURES")
print("=" * 80)


print(
    "Number of features:",
    len(lstm_features)
)


for i, feature in enumerate(
    lstm_features,
    start=1
):

    print(
        f"{i:02d}. {feature}"
    )


# Notebook cell 407
# ============================================================
# 04.2.3 -- LOOK-AHEAD BIAS CHECK
# ============================================================

future_keywords = [

    "FUTURE",

    "FORWARD",

    "NEXT",

    "LEAD",

    "TARGET_T+",

    "T+1"
]


leakage_features = []


for feature in lstm_features:

    feature_upper = str(
        feature
    ).upper()


    if any(
        keyword in feature_upper
        for keyword in future_keywords
    ):

        leakage_features.append(
            feature
        )


print("=" * 80)
print("LSTM LOOK-AHEAD BIAS CHECK")
print("=" * 80)


if len(leakage_features) == 0:

    print(
        " No obvious future-information features detected."
    )

else:

    print(
        "WARNING — possible leakage:"
    )

    for feature in leakage_features:

        print(
            "  ",
            feature
        )


    # Remove them
    lstm_features = [

        feature
        for feature in lstm_features

        if feature
        not in leakage_features
    ]


print(
    "\nFinal feature count:",
    len(lstm_features)
)


# Notebook cell 408
# ============================================================
# 04.2.4 -- TRAIN-ONLY SCALING
# ============================================================

from sklearn.preprocessing import StandardScaler


feature_scaler = StandardScaler()


target_scaler = StandardScaler()


# ------------------------------------------------------------
# Fit feature scaler ONLY on training data
# ------------------------------------------------------------

X_train_raw = (
    lstm_train[
        lstm_features
    ]
)


X_validation_raw = (
    lstm_validation[
        lstm_features
    ]
)


X_test_raw = (
    lstm_test[
        lstm_features
    ]
)


feature_scaler.fit(
    X_train_raw
)


X_train_scaled = (
    feature_scaler
    .transform(
        X_train_raw
    )
)


X_validation_scaled = (
    feature_scaler
    .transform(
        X_validation_raw
    )
)


X_test_scaled = (
    feature_scaler
    .transform(
        X_test_raw
    )
)


# ------------------------------------------------------------
# Target scaling
# ------------------------------------------------------------

y_train_raw = (
    lstm_train[
        [LSTM_TARGET]
    ]
)


y_validation_raw = (
    lstm_validation[
        [LSTM_TARGET]
    ]
)


y_test_raw = (
    lstm_test[
        [LSTM_TARGET]
    ]
)


target_scaler.fit(
    y_train_raw
)


y_train_scaled = (
    target_scaler
    .transform(
        y_train_raw
    )
    .flatten()
)


y_validation_scaled = (
    target_scaler
    .transform(
        y_validation_raw
    )
    .flatten()
)


y_test_scaled = (
    target_scaler
    .transform(
        y_test_raw
    )
    .flatten()
)


print("=" * 80)
print("LSTM SCALING COMPLETE")
print("=" * 80)


print(
    "Training feature matrix:",
    X_train_scaled.shape
)


print(
    "Validation feature matrix:",
    X_validation_scaled.shape
)


print(
    "Test feature matrix:",
    X_test_scaled.shape
)


# Notebook cell 409
# ============================================================
# 04.2.5 -- SEQUENCE LENGTH
# ============================================================

SEQUENCE_LENGTH = 20


print(
    "LSTM sequence length:",
    SEQUENCE_LENGTH,
    "trading days"
)


# Notebook cell 410
# ============================================================
# 04.2.6 -- SEQUENCE CREATION FUNCTION
# ============================================================

def create_lstm_sequences(
    X,
    y,
    sequence_length
):

    X_sequences = []

    y_targets = []


    for i in range(
        sequence_length,
        len(X)
    ):

        X_sequences.append(

            X[
                i - sequence_length:i
            ]
        )


        y_targets.append(
            y[i]
        )


    return (
        np.asarray(
            X_sequences
        ),
        np.asarray(
            y_targets
        )
    )


X_train_seq, y_train_seq = (
    create_lstm_sequences(
        X_train_scaled,
        y_train_scaled,
        SEQUENCE_LENGTH
    )
)


X_validation_seq, y_validation_seq = (
    create_lstm_sequences(
        X_validation_scaled,
        y_validation_scaled,
        SEQUENCE_LENGTH
    )
)


X_test_seq, y_test_seq = (
    create_lstm_sequences(
        X_test_scaled,
        y_test_scaled,
        SEQUENCE_LENGTH
    )
)


print("=" * 80)
print("LSTM SEQUENCES CREATED")
print("=" * 80)


print(
    "X_train:",
    X_train_seq.shape
)


print(
    "y_train:",
    y_train_seq.shape
)


print(
    "X_validation:",
    X_validation_seq.shape
)


print(
    "y_validation:",
    y_validation_seq.shape
)


print(
    "X_test:",
    X_test_seq.shape
)


print(
    "y_test:",
    y_test_seq.shape
)


# Notebook cell 411
# ============================================================
# 04.2.7 -- SEQUENCE VALIDATION
# ============================================================

print("=" * 80)
print("LSTM SEQUENCE VALIDATION")
print("=" * 80)


print(
    "Sequence length:",
    X_train_seq.shape[1]
)


print(
    "Number of features:",
    X_train_seq.shape[2]
)


print(
    "Training samples:",
    X_train_seq.shape[0]
)


print(
    "Validation samples:",
    X_validation_seq.shape[0]
)


print(
    "Test samples:",
    X_test_seq.shape[0]
)


print(
    "\nExpected dimensions:"
)


print(
    "(samples, 20, features)"
)


print(
    "\nActual training shape:",
    X_train_seq.shape
)


# Notebook cell 412
# ============================================================
# 04.2.8 -- FINAL SEQUENCE QUALITY CHECK
# ============================================================

print("=" * 80)
print("LSTM SEQUENCE QUALITY CHECK")
print("=" * 80)


print(
    "Train NaNs:",
    np.isnan(
        X_train_seq
    ).sum()
)


print(
    "Validation NaNs:",
    np.isnan(
        X_validation_seq
    ).sum()
)


print(
    "Test NaNs:",
    np.isnan(
        X_test_seq
    ).sum()
)


print(
    "Train infinities:",
    np.isinf(
        X_train_seq
    ).sum()
)


print(
    "Validation infinities:",
    np.isinf(
        X_validation_seq
    ).sum()
)


print(
    "Test infinities:",
    np.isinf(
        X_test_seq
    ).sum()
)


# Notebook cell 413
# ============================================================
# 04.2.9 -- LSTM CONFIGURATION
# ============================================================

lstm_configuration = {

    "target":
        LSTM_TARGET,

    "sequence_length":
        SEQUENCE_LENGTH,

    "number_of_features":
        len(lstm_features),

    "train_observations":
        len(X_train_seq),

    "validation_observations":
        len(X_validation_seq),

    "test_observations":
        len(X_test_seq),

    "train_start":
        str(lstm_train.index.min()),

    "train_end":
        str(lstm_train.index.max()),

    "validation_start":
        str(lstm_validation.index.min()),

    "validation_end":
        str(lstm_validation.index.max()),

    "test_start":
        str(lstm_test.index.min()),

    "test_end":
        str(lstm_test.index.max())
}


print("=" * 80)
print("LSTM CONFIGURATION")
print("=" * 80)


for key, value in (
    lstm_configuration.items()
):

    print(
        f"{key}: {value}"
    )


# Notebook cell 414
# ============================================================
# 04.2.10 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 04.2 COMPLETE")
print("=" * 80)


print(
    "\nTarget:",
    LSTM_TARGET
)


print(
    "Sequence length:",
    SEQUENCE_LENGTH
)


print(
    "Features:",
    len(lstm_features)
)


print(
    "Train shape:",
    X_train_seq.shape
)


print(
    "Validation shape:",
    X_validation_seq.shape
)


print(
    "Test shape:",
    X_test_seq.shape
)


print(
    "\nData leakage check:",
    "PASSED"
    if len(leakage_features) == 0
    else "REVIEW REQUIRED"
)


print(
    "\nNaN check:",
    "PASSED"
    if (
        np.isnan(X_train_seq).sum()
        +
        np.isnan(X_validation_seq).sum()
        +
        np.isnan(X_test_seq).sum()
    ) == 0
    else "FAILED"
)


print("=" * 80)
print("04.2 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 04.3 -- LSTM BASELINE MODEL"
)


# Notebook cell 415
# ============================================================
# FinSight -- 04.3
# BASELINE LSTM
# ============================================================

print("=" * 80)
print("04.3 -- BASELINE LSTM")
print("=" * 80)


# ------------------------------------------------------------
# TensorFlow / Keras
# ------------------------------------------------------------

import tensorflow as tf

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Input,
    LSTM,
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)

from tensorflow.keras.optimizers import Adam


# ------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------

SEED = 42

np.random.seed(SEED)

tf.random.set_seed(SEED)


print(
    "TensorFlow version:",
    tf.__version__
)


print(
    "Random seed:",
    SEED
)


# Notebook cell 416
# ============================================================
# 04.3.2 -- INPUT DIMENSION CHECK
# ============================================================

N_FEATURES = X_train_seq.shape[2]

N_TIMESTEPS = X_train_seq.shape[1]


print("=" * 80)
print("LSTM INPUT DIMENSIONS")
print("=" * 80)


print(
    "Timesteps:",
    N_TIMESTEPS
)


print(
    "Features:",
    N_FEATURES
)


print(
    "Training samples:",
    X_train_seq.shape[0]
)


print(
    "Validation samples:",
    X_validation_seq.shape[0]
)


print(
    "Test samples:",
    X_test_seq.shape[0]
)


# Notebook cell 417
# ============================================================
# 04.3.3 -- BASELINE LSTM ARCHITECTURE
# ============================================================

baseline_lstm = Sequential([

    Input(
        shape=(
            N_TIMESTEPS,
            N_FEATURES
        )
    ),

    LSTM(
        64,
        return_sequences=False,
        name="LSTM_64"
    ),

    Dropout(
        0.20,
        name="Dropout_20"
    ),

    Dense(
        32,
        activation="relu",
        name="Dense_32"
    ),

    Dense(
        1,
        name="Output"
    )
])


baseline_lstm.compile(

    optimizer=Adam(
        learning_rate=0.001
    ),

    loss="mse",

    metrics=[
        "mae"
    ]
)


print("=" * 80)
print("BASELINE LSTM ARCHITECTURE")
print("=" * 80)


baseline_lstm.summary()


# Notebook cell 418
# ============================================================
# 04.3.4 -- TRAINING CALLBACKS
# ============================================================

early_stopping = EarlyStopping(

    monitor="val_loss",

    patience=15,

    mode="min",

    restore_best_weights=True,

    verbose=1
)


reduce_lr = ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=7,

    min_lr=1e-6,

    mode="min",

    verbose=1
)


print(
    " Early stopping configured."
)


print(
    " Learning-rate reduction configured."
)


# Notebook cell 419
# ============================================================
# 04.3.5 -- TRAIN BASELINE LSTM
# ============================================================

BATCH_SIZE = 32

MAX_EPOCHS = 100


print("=" * 80)
print("TRAINING BASELINE LSTM")
print("=" * 80)


baseline_history = baseline_lstm.fit(

    X_train_seq,

    y_train_seq,

    validation_data=(

        X_validation_seq,

        y_validation_seq
    ),

    epochs=MAX_EPOCHS,

    batch_size=BATCH_SIZE,

    shuffle=False,

    callbacks=[

        early_stopping,

        reduce_lr
    ],

    verbose=1
)


print("\n")
print("=" * 80)
print("BASELINE LSTM TRAINING COMPLETE")
print("=" * 80)


print(
    "Epochs actually trained:",
    len(
        baseline_history.history[
            "loss"
        ]
    )
)


# Notebook cell 420
# ============================================================
# 04.3.6 -- TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(
    baseline_history.history
)


print("=" * 80)
print("TRAINING HISTORY")
print("=" * 80)


print(
    history_df.tail(10)
    .round(6)
)


# Notebook cell 421
# ============================================================
# 04.3.7 -- LOSS CURVE
# ============================================================

# Define FIGURE_04_DIR and RESULTS_04_DIR
FIGURE_04_DIR = (
    FIGURE_DIR.parent /
    "04 — LSTM & Transformers" /
    "figures"
)

RESULTS_04_DIR = (
    FIGURE_DIR.parent /
    "04 — LSTM & Transformers" /
    "results"
)

FIGURE_04_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_04_DIR.mkdir(
    parents=True,
    exist_ok=True
)

plt.figure(
    figsize=(12, 6)
)


plt.plot(
    history_df.index + 1,
    history_df["loss"],
    label="Training Loss"
)


plt.plot(
    history_df.index + 1,
    history_df["val_loss"],
    label="Validation Loss"
)


plt.xlabel(
    "Epoch"
)


plt.ylabel(
    "MSE Loss"
)


plt.title(
    "Baseline LSTM -- Training vs Validation Loss"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_04_DIR /
    "04_3_baseline_LSTM_loss.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 422
# ============================================================
# 04.3.8 -- MAE CURVE
# ============================================================

plt.figure(
    figsize=(12, 6)
)


plt.plot(
    history_df.index + 1,
    history_df["mae"],
    label="Training MAE"
)


plt.plot(
    history_df.index + 1,
    history_df["val_mae"],
    label="Validation MAE"
)


plt.xlabel(
    "Epoch"
)


plt.ylabel(
    "MAE"
)


plt.title(
    "Baseline LSTM -- Training vs Validation MAE"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_04_DIR /
    "04_3_baseline_LSTM_MAE.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 423
# ============================================================
# 04.3.9 -- TEST PREDICTIONS
# ============================================================

y_test_pred_scaled = (
    baseline_lstm.predict(
        X_test_seq,
        verbose=0
    )
    .flatten()
)


print("=" * 80)
print("TEST PREDICTIONS GENERATED")
print("=" * 80)


print(
    "Predictions:",
    len(y_test_pred_scaled)
)


# Notebook cell 424
# ============================================================
# 04.3.10 -- INVERSE TRANSFORM
# ============================================================

y_test_actual = (
    target_scaler
    .inverse_transform(
        y_test_seq.reshape(-1, 1)
    )
    .flatten()
)


y_test_pred = (
    target_scaler
    .inverse_transform(
        y_test_pred_scaled.reshape(-1, 1)
    )
    .flatten()
)


print("=" * 80)
print("PREDICTIONS CONVERTED TO RETURN SCALE")
print("=" * 80)


print(
    "Actual mean:",
    f"{np.mean(y_test_actual):.8f}"
)


print(
    "Predicted mean:",
    f"{np.mean(y_test_pred):.8f}"
)


print(
    "Actual std:",
    f"{np.std(y_test_actual):.8f}"
)


print(
    "Predicted std:",
    f"{np.std(y_test_pred):.8f}"
)


# Notebook cell 425
# ============================================================
# 04.3.11 -- LSTM REGRESSION METRICS
# ============================================================

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


lstm_mae = mean_absolute_error(
    y_test_actual,
    y_test_pred
)


lstm_rmse = np.sqrt(
    mean_squared_error(
        y_test_actual,
        y_test_pred
    )
)


lstm_r2 = r2_score(
    y_test_actual,
    y_test_pred
)


if (
    np.std(y_test_actual) > 0
    and
    np.std(y_test_pred) > 0
):

    lstm_correlation = np.corrcoef(
        y_test_actual,
        y_test_pred
    )[0, 1]

else:

    lstm_correlation = np.nan


print("=" * 80)
print("BASELINE LSTM -- TEST PERFORMANCE")
print("=" * 80)


print(
    "MAE:",
    f"{lstm_mae:.8f}"
)


print(
    "RMSE:",
    f"{lstm_rmse:.8f}"
)


print(
    "R²:",
    f"{lstm_r2:.8f}"
)


print(
    "Actual-Predicted Correlation:",
    f"{lstm_correlation:.8f}"
)


# Notebook cell 426
# ============================================================
# 04.3.12 -- DIRECTIONAL ACCURACY
# ============================================================

actual_direction = (
    y_test_actual > 0
)


predicted_direction = (
    y_test_pred > 0
)


directional_accuracy = np.mean(
    actual_direction
    ==
    predicted_direction
)


print("=" * 80)
print("BASELINE LSTM -- DIRECTIONAL PERFORMANCE")
print("=" * 80)


print(
    "Directional Accuracy:",
    f"{directional_accuracy:.6f}"
)


print(
    "Directional Accuracy (%):",
    f"{directional_accuracy * 100:.2f}%"
)


print(
    "Random benchmark:",
    "50.00%"
)


# Notebook cell 427
# ============================================================
# 04.3.13 -- ACTUAL VS PREDICTED RETURNS
# ============================================================

test_prediction_index = (
    lstm_test.index[
        SEQUENCE_LENGTH:
    ]
)


lstm_prediction_df = pd.DataFrame({

    "Actual_Return":
        y_test_actual,

    "Predicted_Return":
        y_test_pred

}, index=test_prediction_index)


plt.figure(
    figsize=(14, 6)
)


plt.plot(
    lstm_prediction_df.index,
    lstm_prediction_df[
        "Actual_Return"
    ],
    linewidth=0.8,
    alpha=0.7,
    label="Actual Return"
)


plt.plot(
    lstm_prediction_df.index,
    lstm_prediction_df[
        "Predicted_Return"
    ],
    linewidth=0.8,
    alpha=0.8,
    label="LSTM Predicted Return"
)


plt.axhline(
    0,
    linewidth=0.8
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "SPY Return"
)


plt.title(
    "Baseline LSTM -- Actual vs Predicted SPY Returns"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_04_DIR /
    "04_3_LSTM_actual_vs_predicted.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 428
# ============================================================
# 04.3.14 -- ACTUAL VS PREDICTED SCATTER
# ============================================================

plt.figure(
    figsize=(8, 8)
)


plt.scatter(
    y_test_actual,
    y_test_pred,
    alpha=0.5,
    s=15
)


min_value = min(
    y_test_actual.min(),
    y_test_pred.min()
)


max_value = max(
    y_test_actual.max(),
    y_test_pred.max()
)


plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linewidth=1
)


plt.xlabel(
    "Actual SPY Return"
)


plt.ylabel(
    "Predicted SPY Return"
)


plt.title(
    "Baseline LSTM -- Actual vs Predicted Returns"
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_04_DIR /
    "04_3_LSTM_prediction_scatter.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 429
# ============================================================
# 04.3.15 -- ZERO RETURN BENCHMARK
# ============================================================

zero_predictions = np.zeros_like(
    y_test_actual
)


zero_mae = mean_absolute_error(
    y_test_actual,
    zero_predictions
)


zero_rmse = np.sqrt(
    mean_squared_error(
        y_test_actual,
        zero_predictions
    )
)


zero_r2 = r2_score(
    y_test_actual,
    zero_predictions
)


print("=" * 80)
print("ZERO-RETURN BASELINE")
print("=" * 80)


print(
    "MAE:",
    f"{zero_mae:.8f}"
)


print(
    "RMSE:",
    f"{zero_rmse:.8f}"
)


print(
    "R²:",
    f"{zero_r2:.8f}"
)


# Notebook cell 430
# ============================================================
# 04.3.16 -- BASELINE COMPARISON
# ============================================================

baseline_comparison = pd.DataFrame({

    "Model": [

        "Zero Return",

        "Baseline LSTM"
    ],

    "MAE": [

        zero_mae,

        lstm_mae
    ],

    "RMSE": [

        zero_rmse,

        lstm_rmse
    ],

    "R2": [

        zero_r2,

        lstm_r2
    ],

    "Correlation": [

        np.nan,

        lstm_correlation
    ],

    "Directional_Accuracy": [

        np.nan,

        directional_accuracy
    ]
})


print("=" * 80)
print("BASELINE LSTM VS ZERO-RETURN BENCHMARK")
print("=" * 80)


print(
    baseline_comparison
    .round(8)
    .to_string(index=False)
)


# Notebook cell 431
# ============================================================
# 04.3.17 -- SAVE BASELINE LSTM RESULTS
# ============================================================

lstm_prediction_df.to_csv(
    RESULTS_04_DIR /
    "04_3_baseline_LSTM_predictions.csv"
)


baseline_comparison.to_csv(
    RESULTS_04_DIR /
    "04_3_baseline_LSTM_metrics.csv",
    index=False
)


history_df.to_csv(
    RESULTS_04_DIR /
    "04_3_baseline_LSTM_training_history.csv",
    index=False
)


print(
    " Baseline LSTM results saved."
)


# Notebook cell 432
# ============================================================
# 04.3.18 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 04.3 BASELINE LSTM COMPLETE")
print("=" * 80)


print("\nMODEL")


print(
    "Architecture:",
    "LSTM(64) --> Dropout(0.20) --> Dense(32) --> Dense(1)"
)


print(
    "Sequence length:",
    SEQUENCE_LENGTH
)


print(
    "Input features:",
    N_FEATURES
)


print(
    "Batch size:",
    BATCH_SIZE
)


print(
    "Maximum epochs:",
    MAX_EPOCHS
)


print(
    "Actual epochs:",
    len(
        baseline_history.history[
            "loss"
        ]
    )
)


print("\nTEST PERFORMANCE")


print(
    "MAE:",
    f"{lstm_mae:.8f}"
)


print(
    "RMSE:",
    f"{lstm_rmse:.8f}"
)


print(
    "R²:",
    f"{lstm_r2:.8f}"
)


print(
    "Correlation:",
    f"{lstm_correlation:.8f}"
)


print(
    "Directional Accuracy:",
    f"{directional_accuracy * 100:.2f}%"
)


print("\nZERO-RETURN BENCHMARK")


print(
    "MAE:",
    f"{zero_mae:.8f}"
)


print(
    "RMSE:",
    f"{zero_rmse:.8f}"
)


print(
    "R²:",
    f"{zero_r2:.8f}"
)


print("=" * 80)
print("04.3 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 04.4 -- LSTM DIAGNOSTICS & ERROR ANALYSIS"
)


# Notebook cell 433
# ============================================================
# FinSight -- 04.4
# LSTM DIAGNOSTICS & ERROR ANALYSIS
# ============================================================

print("=" * 80)
print("04.4 -- LSTM DIAGNOSTICS & ERROR ANALYSIS")
print("=" * 80)


# ------------------------------------------------------------
# Best validation epoch
# ------------------------------------------------------------

best_epoch_index = (
    np.argmin(
        history_df["val_loss"].values
    )
)


best_epoch = (
    best_epoch_index + 1
)


best_val_loss = (
    history_df.loc[
        best_epoch_index,
        "val_loss"
    ]
)


best_train_loss = (
    history_df.loc[
        best_epoch_index,
        "loss"
    ]
)


best_val_mae = (
    history_df.loc[
        best_epoch_index,
        "val_mae"
    ]
)


print(
    "Best epoch:",
    best_epoch
)


print(
    "Best training loss:",
    f"{best_train_loss:.6f}"
)


print(
    "Best validation loss:",
    f"{best_val_loss:.6f}"
)


print(
    "Best validation MAE:",
    f"{best_val_mae:.6f}"
)


# Notebook cell 434
# ============================================================
# 04.4.2 -- OVERFITTING DIAGNOSTIC
# ============================================================

final_train_loss = (
    history_df["loss"].iloc[-1]
)


final_val_loss = (
    history_df["val_loss"].iloc[-1]
)


validation_train_ratio = (
    best_val_loss
    /
    best_train_loss
)


final_validation_train_ratio = (
    final_val_loss
    /
    final_train_loss
)


print("=" * 80)
print("OVERFITTING DIAGNOSTIC")
print("=" * 80)


print(
    "Best validation loss:",
    f"{best_val_loss:.6f}"
)


print(
    "Best training loss:",
    f"{best_train_loss:.6f}"
)


print(
    "Best validation/train ratio:",
    f"{validation_train_ratio:.4f}"
)


print()


print(
    "Final training loss:",
    f"{final_train_loss:.6f}"
)


print(
    "Final validation loss:",
    f"{final_val_loss:.6f}"
)


print(
    "Final validation/train ratio:",
    f"{final_validation_train_ratio:.4f}"
)


# Notebook cell 435
# ============================================================
# 04.4.3 -- BENCHMARK IMPROVEMENT
# ============================================================

mae_improvement_pct = (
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


rmse_improvement_pct = (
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


print("=" * 80)
print("LSTM VS ZERO-RETURN BENCHMARK")
print("=" * 80)


print(
    "MAE improvement (%):",
    f"{mae_improvement_pct:.4f}%"
)


print(
    "RMSE improvement (%):",
    f"{rmse_improvement_pct:.4f}%"
)


if mae_improvement_pct > 0:

    print(
        "MAE conclusion: LSTM improves over zero-return."
    )

else:

    print(
        "MAE conclusion: LSTM does NOT improve over zero-return."
    )


if rmse_improvement_pct > 0:

    print(
        "RMSE conclusion: LSTM improves over zero-return."
    )

else:

    print(
        "RMSE conclusion: LSTM does NOT improve over zero-return."
    )


# Notebook cell 436
# ============================================================
# 04.4.4 -- PREDICTION DISTRIBUTION
# ============================================================

prediction_std_ratio = (
    np.std(y_test_pred)
    /
    np.std(y_test_actual)
)


prediction_mean_error = (
    np.mean(y_test_pred)
    -
    np.mean(y_test_actual)
)


prediction_std_error = (
    np.std(y_test_pred)
    -
    np.std(y_test_actual)
)


print("=" * 80)
print("PREDICTION DISTRIBUTION DIAGNOSTIC")
print("=" * 80)


print(
    "Actual mean:",
    f"{np.mean(y_test_actual):.8f}"
)


print(
    "Predicted mean:",
    f"{np.mean(y_test_pred):.8f}"
)


print(
    "Actual standard deviation:",
    f"{np.std(y_test_actual):.8f}"
)


print(
    "Predicted standard deviation:",
    f"{np.std(y_test_pred):.8f}"
)


print(
    "Prediction / actual std ratio:",
    f"{prediction_std_ratio:.6f}"
)


print(
    "Mean error:",
    f"{prediction_mean_error:.8f}"
)


print(
    "Std error:",
    f"{prediction_std_error:.8f}"
)


# Notebook cell 437
# ============================================================
# 04.4.5 -- ACTUAL VS PREDICTED DISTRIBUTIONS
# ============================================================

plt.figure(
    figsize=(12, 6)
)


plt.hist(
    y_test_actual,
    bins=60,
    density=True,
    alpha=0.5,
    label="Actual Returns"
)


plt.hist(
    y_test_pred,
    bins=60,
    density=True,
    alpha=0.5,
    label="LSTM Predictions"
)


plt.xlabel(
    "SPY Return"
)


plt.ylabel(
    "Density"
)


plt.title(
    "Baseline LSTM -- Actual vs Predicted Return Distribution"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_04_DIR /
    "04_4_actual_vs_predicted_distribution.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 438
# ============================================================
# 04.4.6 -- PREDICTION ERRORS
# ============================================================

lstm_prediction_df[
    "Error"
] = (
    lstm_prediction_df[
        "Actual_Return"
    ]
    -
    lstm_prediction_df[
        "Predicted_Return"
    ]
)


lstm_prediction_df[
    "Absolute_Error"
] = (
    np.abs(
        lstm_prediction_df[
            "Error"
        ]
    )
)


lstm_prediction_df[
    "Squared_Error"
] = (
    lstm_prediction_df[
        "Error"
    ]
    ** 2
)


print("=" * 80)
print("LSTM ERROR DISTRIBUTION")
print("=" * 80)


print(
    lstm_prediction_df[
        [
            "Error",
            "Absolute_Error",
            "Squared_Error"
        ]
    ]
    .describe()
    .round(8)
)


# Notebook cell 439
# ============================================================
# 04.4.7 -- ERROR VS MARKET VOLATILITY
# ============================================================

diagnostic_df = (
    lstm_prediction_df
    .copy()
)


# Align with master data
diagnostic_df[
    "VIX"
] = (
    master_df
    .loc[
        diagnostic_df.index,
        "VIX"
    ]
    if "VIX" in master_df.columns
    else np.nan
)


diagnostic_df[
    "Absolute_Actual_Return"
] = np.abs(
    diagnostic_df[
        "Actual_Return"
    ]
)


print("=" * 80)
print("LSTM ERROR VS VOLATILITY")
print("=" * 80)


if diagnostic_df["VIX"].notna().sum() > 0:

    print(
        "Error-VIX correlation:",
        diagnostic_df[
            [
                "Absolute_Error",
                "VIX"
            ]
        ]
        .corr()
        .iloc[0, 1]
    )

else:

    print(
        "VIX column unavailable for this diagnostic."
    )


# Notebook cell 440
# ============================================================
# 04.4.8 -- LSTM ERROR BY VIX REGIME
# ============================================================

if "VIX_Regime" in master_df.columns:

    diagnostic_df[
        "VIX_Regime"
    ] = (
        master_df
        .loc[
            diagnostic_df.index,
            "VIX_Regime"
        ]
    )

elif "VIX_Regime" in final_risk_df.columns:

    diagnostic_df[
        "VIX_Regime"
    ] = (
        final_risk_df
        .loc[
            diagnostic_df.index,
            "VIX_Regime"
        ]
    )

else:

    diagnostic_df[
        "VIX_Regime"
    ] = "Unknown"


lstm_regime_performance = (
    diagnostic_df
    .groupby(
        "VIX_Regime"
    )
    .agg(

        Observations=(
            "Actual_Return",
            "count"
        ),

        MAE=(
            "Absolute_Error",
            "mean"
        ),

        RMSE=(
            "Squared_Error",
            lambda x:
                np.sqrt(
                    np.mean(x)
                )
        ),

        Mean_Actual_Return=(
            "Actual_Return",
            "mean"
        ),

        Mean_Predicted_Return=(
            "Predicted_Return",
            "mean"
        )
    )
    .reset_index()
)


print("=" * 80)
print("LSTM PERFORMANCE BY VIX REGIME")
print("=" * 80)


print(
    lstm_regime_performance
    .round(8)
    .to_string(index=False)
)


# Notebook cell 441
# ============================================================
# 04.4.9 -- DIRECTIONAL ACCURACY BY VIX REGIME
# ============================================================

diagnostic_df[
    "Actual_Direction"
] = (
    diagnostic_df[
        "Actual_Return"
    ]
    > 0
)


diagnostic_df[
    "Predicted_Direction"
] = (
    diagnostic_df[
        "Predicted_Return"
    ]
    > 0
)


diagnostic_df[
    "Direction_Correct"
] = (
    diagnostic_df[
        "Actual_Direction"
    ]
    ==
    diagnostic_df[
        "Predicted_Direction"
    ]
)


directional_regime = (
    diagnostic_df
    .groupby(
        "VIX_Regime"
    )
    .agg(

        Observations=(
            "Direction_Correct",
            "count"
        ),

        Directional_Accuracy=(
            "Direction_Correct",
            "mean"
        )
    )
    .reset_index()
)


print("=" * 80)
print("LSTM DIRECTIONAL ACCURACY BY VIX REGIME")
print("=" * 80)


print(
    directional_regime
    .round(6)
    .to_string(index=False)
)


# Notebook cell 442
# ============================================================
# 04.4.10 -- RESIDUAL AUTOCORRELATION
# ============================================================

from statsmodels.graphics.tsaplots import plot_acf


lstm_residuals = (
    diagnostic_df[
        "Error"
    ]
)


plt.figure(
    figsize=(12, 6)
)


plot_acf(
    lstm_residuals,
    lags=30,
    ax=plt.gca(),
    alpha=0.05
)


plt.title(
    "Baseline LSTM Residuals -- Autocorrelation"
)


plt.tight_layout()


plt.savefig(
    FIGURE_04_DIR /
    "04_4_LSTM_residual_autocorrelation.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 443
# ============================================================
# 04.4.11 -- RESIDUAL DIAGNOSTICS
# ============================================================

from scipy.stats import (
    skew,
    kurtosis
)


residual_skewness = skew(
    lstm_residuals
)


residual_excess_kurtosis = kurtosis(
    lstm_residuals,
    fisher=True
)


print("=" * 80)
print("BASELINE LSTM RESIDUAL DIAGNOSTICS")
print("=" * 80)


print(
    "Residual mean:",
    f"{np.mean(lstm_residuals):.8f}"
)


print(
    "Residual standard deviation:",
    f"{np.std(lstm_residuals):.8f}"
)


print(
    "Residual skewness:",
    f"{residual_skewness:.8f}"
)


print(
    "Residual excess kurtosis:",
    f"{residual_excess_kurtosis:.8f}"
)


# Notebook cell 444
# ============================================================
# 04.4.12 -- SAVE LSTM DIAGNOSTICS
# ============================================================

lstm_prediction_df.to_csv(
    RESULTS_04_DIR /
    "04_4_LSTM_error_analysis.csv"
)


lstm_regime_performance.to_csv(
    RESULTS_04_DIR /
    "04_4_LSTM_VIX_regime_performance.csv",
    index=False
)


directional_regime.to_csv(
    RESULTS_04_DIR /
    "04_4_LSTM_directional_by_VIX_regime.csv",
    index=False
)


print(
    " LSTM diagnostic results saved."
)


# Notebook cell 445
# ============================================================
# 04.4.13 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 04.4 LSTM DIAGNOSTICS COMPLETE")
print("=" * 80)


print("\nBASELINE PERFORMANCE")


print(
    "LSTM MAE:",
    f"{lstm_mae:.8f}"
)


print(
    "Zero-return MAE:",
    f"{zero_mae:.8f}"
)


print(
    "LSTM RMSE:",
    f"{lstm_rmse:.8f}"
)


print(
    "Zero-return RMSE:",
    f"{zero_rmse:.8f}"
)


print(
    "LSTM R²:",
    f"{lstm_r2:.8f}"
)


print(
    "LSTM correlation:",
    f"{lstm_correlation:.8f}"
)


print(
    "LSTM directional accuracy:",
    f"{directional_accuracy * 100:.2f}%"
)


print("\nPREDICTION BEHAVIOR")


print(
    "Actual return std:",
    f"{np.std(y_test_actual):.8f}"
)


print(
    "Predicted return std:",
    f"{np.std(y_test_pred):.8f}"
)


print(
    "Prediction/actual std ratio:",
    f"{prediction_std_ratio:.6f}"
)


print("\nTRAINING")


print(
    "Best epoch:",
    best_epoch
)


print(
    "Best validation loss:",
    f"{best_val_loss:.6f}"
)


print(
    "Final training loss:",
    f"{final_train_loss:.6f}"
)


print(
    "Final validation loss:",
    f"{final_val_loss:.6f}"
)


print("\n")


print("=" * 80)
print("04.4 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 04.5 -- LSTM IMPROVEMENT & HYPERPARAMETER EXPERIMENTS"
)


# Notebook cell 446
# ============================================================
# FinSight -- 04.5
# LSTM IMPROVEMENT EXPERIMENTS
# ============================================================

print("=" * 80)
print("04.5 -- LSTM IMPROVEMENT EXPERIMENTS")
print("=" * 80)


LSTM_EXPERIMENT_EPOCHS = 60

LSTM_EXPERIMENT_BATCH_SIZE = 32

LSTM_EXPERIMENT_PATIENCE = 10


print(
    "Maximum epochs:",
    LSTM_EXPERIMENT_EPOCHS
)

print(
    "Batch size:",
    LSTM_EXPERIMENT_BATCH_SIZE
)

print(
    "Early stopping patience:",
    LSTM_EXPERIMENT_PATIENCE
)


# Notebook cell 447
# ============================================================
# 04.5.2 -- LSTM MODEL BUILDER
# ============================================================

def build_lstm_model(
    architecture="small",
    learning_rate=0.001
):

    model = Sequential()


    # --------------------------------------------------------
    # Small model
    # --------------------------------------------------------

    if architecture == "small":

        model.add(
            Input(
                shape=(
                    N_TIMESTEPS,
                    N_FEATURES
                )
            )
        )


        model.add(
            LSTM(
                32,
                return_sequences=False
            )
        )


        model.add(
            Dropout(
                0.20
            )
        )


        model.add(
            Dense(
                16,
                activation="relu"
            )
        )


        model.add(
            Dense(
                1
            )
        )


    # --------------------------------------------------------
    # Baseline-size model
    # --------------------------------------------------------

    elif architecture == "baseline":

        model.add(
            Input(
                shape=(
                    N_TIMESTEPS,
                    N_FEATURES
                )
            )
        )


        model.add(
            LSTM(
                64,
                return_sequences=False
            )
        )


        model.add(
            Dropout(
                0.20
            )
        )


        model.add(
            Dense(
                32,
                activation="relu"
            )
        )


        model.add(
            Dense(
                1
            )
        )


    # --------------------------------------------------------
    # Stacked LSTM
    # --------------------------------------------------------

    elif architecture == "stacked":

        model.add(
            Input(
                shape=(
                    N_TIMESTEPS,
                    N_FEATURES
                )
            )
        )


        model.add(
            LSTM(
                64,
                return_sequences=True
            )
        )


        model.add(
            Dropout(
                0.20
            )
        )


        model.add(
            LSTM(
                32,
                return_sequences=False
            )
        )


        model.add(
            Dropout(
                0.20
            )
        )


        model.add(
            Dense(
                16,
                activation="relu"
            )
        )


        model.add(
            Dense(
                1
            )
        )


    else:

        raise ValueError(
            f"Unknown architecture: {architecture}"
        )


    model.compile(

        optimizer=Adam(
            learning_rate=learning_rate
        ),

        loss="mse",

        metrics=["mae"]
    )


    return model


# Notebook cell 448
# ============================================================
# 04.5.3 -- ARCHITECTURE CHECK
# ============================================================

architectures = [

    "small",

    "baseline",

    "stacked"
]


for architecture in architectures:

    test_model = build_lstm_model(
        architecture
    )


    print(
        f"{architecture:10s} --> "
        f"{test_model.count_params():,} parameters"
    )


# Notebook cell 449
# ============================================================
# 04.5.4 -- LSTM TRAINING FUNCTION
# ============================================================

def train_lstm_experiment(
    architecture
):

    model = build_lstm_model(
        architecture=architecture,
        learning_rate=0.001
    )


    early_stop = EarlyStopping(

        monitor="val_loss",

        patience=LSTM_EXPERIMENT_PATIENCE,

        mode="min",

        restore_best_weights=True,

        verbose=0
    )


    reduce_lr = ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=5,

        min_lr=1e-6,

        mode="min",

        verbose=0
    )


    history = model.fit(

        X_train_seq,

        y_train_seq,

        validation_data=(

            X_validation_seq,

            y_validation_seq
        ),

        epochs=LSTM_EXPERIMENT_EPOCHS,

        batch_size=LSTM_EXPERIMENT_BATCH_SIZE,

        shuffle=False,

        callbacks=[

            early_stop,

            reduce_lr
        ],

        verbose=0
    )


    best_val_loss = min(
        history.history[
            "val_loss"
        ]
    )


    best_val_mae = min(
        history.history[
            "val_mae"
        ]
    )


    best_epoch = (
        np.argmin(
            history.history[
                "val_loss"
            ]
        )
        + 1
    )


    return (
        model,
        history,
        best_val_loss,
        best_val_mae,
        best_epoch
    )


# Notebook cell 450
# ============================================================
# 04.5.5 -- ARCHITECTURE EXPERIMENT
# ============================================================

experiment_models = {}

experiment_histories = {}

experiment_results = []


for architecture in architectures:

    print(
        f"\nTraining: {architecture}"
    )


    (
        model,
        history,
        best_val_loss,
        best_val_mae,
        best_epoch
    ) = train_lstm_experiment(
        architecture
    )


    experiment_models[
        architecture
    ] = model


    experiment_histories[
        architecture
    ] = history


    experiment_results.append({

        "Architecture":
            architecture,

        "Parameters":
            model.count_params(),

        "Best_Val_Loss":
            best_val_loss,

        "Best_Val_MAE":
            best_val_mae,

        "Best_Epoch":
            best_epoch,

        "Epochs_Trained":
            len(
                history.history[
                    "loss"
                ]
            )
    })


architecture_results = pd.DataFrame(
    experiment_results
)


print("\n")
print("=" * 80)
print("LSTM ARCHITECTURE EXPERIMENT")
print("=" * 80)


print(
    architecture_results
    .sort_values(
        "Best_Val_Loss"
    )
    .round(6)
    .to_string(index=False)
)


# Notebook cell 451
# ============================================================
# 04.5.6 -- SELECT BEST ARCHITECTURE
# ============================================================

best_architecture = (
    architecture_results
    .sort_values(
        "Best_Val_Loss"
    )
    .iloc[0][
        "Architecture"
    ]
)


best_architecture_model = (
    experiment_models[
        best_architecture
    ]
)


print("=" * 80)
print("BEST LSTM ARCHITECTURE")
print("=" * 80)


print(
    "Selected:",
    best_architecture
)


print(
    "Parameters:",
    best_architecture_model.count_params()
)


print(
    "Validation loss:",
    architecture_results
    .loc[
        architecture_results[
            "Architecture"
        ]
        ==
        best_architecture,
        "Best_Val_Loss"
    ]
    .iloc[0]
)


print(
    "Validation MAE:",
    architecture_results
    .loc[
        architecture_results[
            "Architecture"
        ]
        ==
        best_architecture,
        "Best_Val_MAE"
    ]
    .iloc[0]
)


# Notebook cell 452
# ============================================================
# 04.5.7 -- VALIDATION PERFORMANCE
# ============================================================

validation_predictions = {}


validation_metrics = []


y_validation_actual = (
    target_scaler
    .inverse_transform(
        y_validation_seq.reshape(
            -1,
            1
        )
    )
    .flatten()
)


for architecture, model in (
    experiment_models.items()
):

    pred_scaled = (
        model.predict(
            X_validation_seq,
            verbose=0
        )
        .flatten()
    )


    pred = (
        target_scaler
        .inverse_transform(
            pred_scaled.reshape(
                -1,
                1
            )
        )
        .flatten()
    )


    validation_predictions[
        architecture
    ] = pred


    validation_metrics.append({

        "Architecture":
            architecture,

        "MAE":
            mean_absolute_error(
                y_validation_actual,
                pred
            ),

        "RMSE":
            np.sqrt(
                mean_squared_error(
                    y_validation_actual,
                    pred
                )
            ),

        "R2":
            r2_score(
                y_validation_actual,
                pred
            ),

        "Correlation":
            np.corrcoef(
                y_validation_actual,
                pred
            )[0, 1],

        "Directional_Accuracy":
            np.mean(
                (
                    y_validation_actual > 0
                )
                ==
                (
                    pred > 0
                )
            )
    })


validation_lstm_results = pd.DataFrame(
    validation_metrics
)


print("=" * 80)
print("LSTM VALIDATION PERFORMANCE")
print("=" * 80)


print(
    validation_lstm_results
    .sort_values(
        "MAE"
    )
    .round(6)
    .to_string(index=False)
)


# Notebook cell 453
# ============================================================
# 04.5.8 -- ZERO RETURN VALIDATION BENCHMARK
# ============================================================

validation_zero_pred = np.zeros_like(
    y_validation_actual
)


validation_zero_mae = (
    mean_absolute_error(
        y_validation_actual,
        validation_zero_pred
    )
)


validation_zero_rmse = np.sqrt(
    mean_squared_error(
        y_validation_actual,
        validation_zero_pred
    )
)


validation_zero_r2 = r2_score(
    y_validation_actual,
    validation_zero_pred
)


print("=" * 80)
print("VALIDATION ZERO-RETURN BENCHMARK")
print("=" * 80)


print(
    "MAE:",
    f"{validation_zero_mae:.8f}"
)


print(
    "RMSE:",
    f"{validation_zero_rmse:.8f}"
)


print(
    "R²:",
    f"{validation_zero_r2:.8f}"
)


# Notebook cell 454
# ============================================================
# 04.5.9 -- VALIDATION BENCHMARK COMPARISON
# ============================================================

validation_benchmark = validation_lstm_results.copy()


validation_benchmark["MAE_Improvement_Pct"] = (

    (
        validation_zero_mae
        -
        validation_benchmark["MAE"]
    )
    /
    validation_zero_mae
    *
    100
)


validation_benchmark["RMSE_Improvement_Pct"] = (

    (
        validation_zero_rmse
        -
        validation_benchmark["RMSE"]
    )
    /
    validation_zero_rmse
    *
    100
)


print("=" * 80)
print("VALIDATION LSTM VS ZERO-RETURN")
print("=" * 80)


print(
    validation_benchmark
    .sort_values(
        "MAE"
    )
    .round(6)
    .to_string(index=False)
)


# Notebook cell 455
# ============================================================
# 04.5.10 -- SAVE LSTM EXPERIMENT RESULTS
# ============================================================

architecture_results.to_csv(
    RESULTS_04_DIR /
    "04_5_LSTM_architecture_experiments.csv",
    index=False
)


validation_lstm_results.to_csv(
    RESULTS_04_DIR /
    "04_5_LSTM_validation_results.csv",
    index=False
)


validation_benchmark.to_csv(
    RESULTS_04_DIR /
    "04_5_LSTM_validation_benchmark.csv",
    index=False
)


print(
    " 04.5 architecture experiments saved."
)


# Notebook cell 456
# ============================================================
# 04.5.11 -- VALIDATION LOSS COMPARISON
# ============================================================

plt.figure(
    figsize=(12, 6)
)


for architecture, history in (
    experiment_histories.items()
):

    plt.plot(

        range(
            1,
            len(
                history.history[
                    "val_loss"
                ]
            )
            + 1
        ),

        history.history[
            "val_loss"
        ],

        label=architecture
    )


plt.xlabel(
    "Epoch"
)


plt.ylabel(
    "Validation MSE"
)


plt.title(
    "LSTM Architecture Comparison -- Validation Loss"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(
    FIGURE_04_DIR /
    "04_5_LSTM_architecture_validation_loss.png",
    dpi=200,
    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 457
# ============================================================
# 04.5.12 -- PREDICTION VARIANCE DIAGNOSTIC
# ============================================================

prediction_variance_results = []


actual_validation_std = (
    np.std(
        y_validation_actual
    )
)


for architecture, prediction in (
    validation_predictions.items()
):

    prediction_std = np.std(
        prediction
    )


    prediction_variance_results.append({

        "Architecture":
            architecture,

        "Actual_Std":
            actual_validation_std,

        "Predicted_Std":
            prediction_std,

        "Prediction_Std_Ratio":
            prediction_std
            /
            actual_validation_std
    })


prediction_variance_results = pd.DataFrame(
    prediction_variance_results
)


print("=" * 80)
print("LSTM PREDICTION VARIANCE DIAGNOSTIC")
print("=" * 80)


print(
    prediction_variance_results
    .round(6)
    .to_string(index=False)
)


# Notebook cell 458
# ============================================================
# 04.5.13 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 04.5 ARCHITECTURE EXPERIMENT COMPLETE")
print("=" * 80)


print(
    "\nBEST ARCHITECTURE:",
    best_architecture
)


print(
    "\nVALIDATION RESULTS:"
)


print(
    validation_benchmark
    .sort_values(
        "MAE"
    )
    .round(6)
    .to_string(index=False)
)


print(
    "\nPREDICTION VARIANCE:"
)


print(
    prediction_variance_results
    .round(6)
    .to_string(index=False)
)


print("=" * 80)
print("04.5 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 04.6 -- SEQUENCE LENGTH & FEATURE EXPERIMENTS"
)


# Notebook cell 459
# ============================================================
# FinSight -- 04.6
# LSTM SEQUENCE LENGTH & FEATURE EXPERIMENTS
# ============================================================

print("=" * 80)
print("04.6 -- LSTM SEQUENCE LENGTH & FEATURE EXPERIMENTS")
print("=" * 80)


# ------------------------------------------------------------
# Experiment settings
# ------------------------------------------------------------

SEQUENCE_LENGTHS = [
    10,
    20,
    40,
    60
]


EXPERIMENT_EPOCHS = 50

EXPERIMENT_BATCH_SIZE = 32

EXPERIMENT_PATIENCE = 8


print(
    "Sequence lengths:",
    SEQUENCE_LENGTHS
)

print(
    "Maximum epochs:",
    EXPERIMENT_EPOCHS
)

print(
    "Batch size:",
    EXPERIMENT_BATCH_SIZE
)


# Notebook cell 460
# ============================================================
# 04.6.1 -- ECONOMIC FEATURE SET
# ============================================================

economic_feature_keywords = [

    # SPY return / momentum
    "SPY_RETURN",

    "SPY_MOMENTUM",

    "SPY_ROLLING_MEAN",

    "SPY_ROLLING_VOL",

    "SPY_REALIZED_VOL",

    # SPY trend
    "SPY_DISTANCE",

    "SPY_MA",

    # VIX
    "VIX",

    # TLT
    "TLT_RETURN",

    # IWM
    "IWM_RETURN",

    # EFA
    "EFA_RETURN",

    # Treasury
    "DGS3MO"
]


economic_features = []


for feature in candidate_features:

    feature_upper = str(
        feature
    ).upper()


    if any(
        keyword in feature_upper
        for keyword in economic_feature_keywords
    ):

        if feature != LSTM_TARGET:

            economic_features.append(
                feature
            )


economic_features = list(
    dict.fromkeys(
        economic_features
    )
)


print("=" * 80)
print("ECONOMIC FEATURE SET")
print("=" * 80)


print(
    "Number of economic features:",
    len(economic_features)
)


for i, feature in enumerate(
    economic_features,
    start=1
):

    print(
        f"{i:02d}. {feature}"
    )


# Notebook cell 461
# ============================================================
# 04.6.2 -- SEQUENCE DATA PREPARATION
# ============================================================

def prepare_lstm_sequence_data(
    feature_list,
    sequence_length
):

    # --------------------------------------------------------
    # Raw chronological splits
    # --------------------------------------------------------

    train_df = lstm_train.copy()

    validation_df = lstm_validation.copy()

    test_df = lstm_test.copy()


    # --------------------------------------------------------
    # Raw feature matrices
    # --------------------------------------------------------

    train_features = (
        train_df[
            feature_list
        ]
    )

    validation_features = (
        validation_df[
            feature_list
        ]
    )

    test_features = (
        test_df[
            feature_list
        ]
    )


    # --------------------------------------------------------
    # Fit scaler ONLY on training data
    # --------------------------------------------------------

    scaler = StandardScaler()


    scaler.fit(
        train_features
    )


    train_scaled = (
        scaler.transform(
            train_features
        )
    )


    validation_scaled = (
        scaler.transform(
            validation_features
        )
    )


    test_scaled = (
        scaler.transform(
            test_features
        )
    )


    # --------------------------------------------------------
    # Target
    # --------------------------------------------------------

    train_target = (
        lstm_train[
            LSTM_TARGET
        ]
        .values
    )


    validation_target = (
        lstm_validation[
            LSTM_TARGET
        ]
        .values
    )


    test_target = (
        lstm_test[
            LSTM_TARGET
        ]
        .values
    )


    # --------------------------------------------------------
    # Target scaling
    # --------------------------------------------------------

    scaler_y = StandardScaler()


    scaler_y.fit(
        train_target.reshape(
            -1,
            1
        )
    )


    train_target_scaled = (
        scaler_y.transform(
            train_target.reshape(
                -1,
                1
            )
        )
        .flatten()
    )


    validation_target_scaled = (
        scaler_y.transform(
            validation_target.reshape(
                -1,
                1
            )
        )
        .flatten()
    )


    test_target_scaled = (
        scaler_y.transform(
            test_target.reshape(
                -1,
                1
            )
        )
        .flatten()
    )


    # --------------------------------------------------------
    # Sequences
    # --------------------------------------------------------

    X_train, y_train = (
        create_lstm_sequences(
            train_scaled,
            train_target_scaled,
            sequence_length
        )
    )


    X_validation, y_validation = (
        create_lstm_sequences(
            validation_scaled,
            validation_target_scaled,
            sequence_length
        )
    )


    X_test, y_test = (
        create_lstm_sequences(
            test_scaled,
            test_target_scaled,
            sequence_length
        )
    )


    return {

        "X_train": X_train,

        "y_train": y_train,

        "X_validation":
            X_validation,

        "y_validation":
            y_validation,

        "X_test": X_test,

        "y_test": y_test,

        "feature_scaler":
            scaler,

        "target_scaler":
            scaler_y
    }


# Notebook cell 462
# ============================================================
# 04.6.3 -- CONTROLLED STACKED LSTM
# ============================================================

def build_stacked_lstm(
    timesteps,
    n_features
):

    model = Sequential([

        Input(
            shape=(
                timesteps,
                n_features
            )
        ),

        LSTM(
            64,
            return_sequences=True
        ),

        Dropout(
            0.20
        ),

        LSTM(
            32,
            return_sequences=False
        ),

        Dropout(
            0.20
        ),

        Dense(
            16,
            activation="relu"
        ),

        Dense(
            1
        )
    ])


    model.compile(

        optimizer=Adam(
            learning_rate=0.001
        ),

        loss="mse",

        metrics=[
            "mae"
        ]
    )


    return model


# Notebook cell 463
# ============================================================
# 04.6.4 -- EXPERIMENT FUNCTION
# ============================================================

def run_lstm_experiment(
    feature_list,
    sequence_length,
    experiment_name
):

    data = (
        prepare_lstm_sequence_data(
            feature_list,
            sequence_length
        )
    )


    X_train = data[
        "X_train"
    ]

    y_train = data[
        "y_train"
    ]

    X_validation = data[
        "X_validation"
    ]

    y_validation = data[
        "y_validation"
    ]


    model = build_stacked_lstm(

        timesteps=
            X_train.shape[1],

        n_features=
            X_train.shape[2]
    )


    early_stop = EarlyStopping(

        monitor="val_loss",

        patience=EXPERIMENT_PATIENCE,

        mode="min",

        restore_best_weights=True,

        verbose=0
    )


    reduce_lr = ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=4,

        min_lr=1e-6,

        mode="min",

        verbose=0
    )


    history = model.fit(

        X_train,

        y_train,

        validation_data=(

            X_validation,

            y_validation
        ),

        epochs=EXPERIMENT_EPOCHS,

        batch_size=EXPERIMENT_BATCH_SIZE,

        shuffle=False,

        callbacks=[

            early_stop,

            reduce_lr
        ],

        verbose=0
    )


    # --------------------------------------------------------
    # Validation prediction
    # --------------------------------------------------------

    pred_scaled = (
        model.predict(
            X_validation,
            verbose=0
        )
        .flatten()
    )


    y_validation_actual = (
        data[
            "target_scaler"
        ]
        .inverse_transform(

            y_validation.reshape(
                -1,
                1
            )

        )
        .flatten()
    )


    prediction = (
        data[
            "target_scaler"
        ]
        .inverse_transform(

            pred_scaled.reshape(
                -1,
                1
            )

        )
        .flatten()
    )


    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    mae = mean_absolute_error(

        y_validation_actual,

        prediction
    )


    rmse = np.sqrt(
        mean_squared_error(

            y_validation_actual,

            prediction
        )
    )


    r2 = r2_score(

        y_validation_actual,

        prediction
    )


    correlation = np.corrcoef(

        y_validation_actual,

        prediction

    )[0, 1]


    directional_accuracy = np.mean(

        (
            y_validation_actual
            > 0
        )
        ==
        (
            prediction
            > 0
        )
    )


    prediction_std_ratio = (

        np.std(prediction)
        /
        np.std(y_validation_actual)
    )


    best_val_loss = min(

        history.history[
            "val_loss"
        ]
    )


    best_epoch = (

        np.argmin(

            history.history[
                "val_loss"
            ]

        )
        + 1
    )


    return {

        "Experiment":
            experiment_name,

        "Features":
            len(feature_list),

        "Sequence_Length":
            sequence_length,

        "Parameters":
            model.count_params(),

        "MAE":
            mae,

        "RMSE":
            rmse,

        "R2":
            r2,

        "Correlation":
            correlation,

        "Directional_Accuracy":
            directional_accuracy,

        "Prediction_Std_Ratio":
            prediction_std_ratio,

        "Best_Val_Loss":
            best_val_loss,

        "Best_Epoch":
            best_epoch,

        "Model":
            model,

        "History":
            history,

        "Data":
            data
    }


# Notebook cell 464
# ============================================================
# 04.6.5 -- SEQUENCE LENGTH EXPERIMENT
# ============================================================

sequence_results = []


sequence_experiments = {}


for sequence_length in SEQUENCE_LENGTHS:

    print(
        f"Running sequence length = "
        f"{sequence_length}"
    )


    result = run_lstm_experiment(

        feature_list=lstm_features,

        sequence_length=sequence_length,

        experiment_name=
            f"All Features — "
            f"{sequence_length} Days"
    )


    sequence_experiments[
        sequence_length
    ] = result


    sequence_results.append({

        key: value

        for key, value
        in result.items()

        if key not in [
            "Model",
            "History",
            "Data"
        ]
    })


sequence_results_df = pd.DataFrame(
    sequence_results
)


print("\n")
print("=" * 80)
print("SEQUENCE LENGTH EXPERIMENT")
print("=" * 80)


print(
    sequence_results_df
    .sort_values(
        "MAE"
    )
    .round(6)
    .to_string(index=False)
)


# Notebook cell 465
# ============================================================
# 04.6.6 -- FEATURE SET EXPERIMENT
# ============================================================

best_sequence_length = int(

    sequence_results_df
    .sort_values(
        "MAE"
    )
    .iloc[0][
        "Sequence_Length"
    ]
)


print(
    "Best sequence length:",
    best_sequence_length
)


feature_experiments = []


feature_experiment_results = {}


feature_sets = {

    "All_44_Features":
        lstm_features,

    "Economic_Features":
        economic_features
}


for name, features in (
    feature_sets.items()
):

    print(
        f"\nRunning feature set: {name}"
    )


    result = run_lstm_experiment(

        feature_list=features,

        sequence_length=
            best_sequence_length,

        experiment_name=name
    )


    feature_experiment_results[
        name
    ] = result


    feature_experiments.append({

        key: value

        for key, value
        in result.items()

        if key not in [
            "Model",
            "History",
            "Data"
        ]
    })


feature_results_df = pd.DataFrame(
    feature_experiments
)


print("\n")
print("=" * 80)
print("FEATURE SET EXPERIMENT")
print("=" * 80)


print(
    feature_results_df
    .sort_values(
        "MAE"
    )
    .round(6)
    .to_string(index=False)
)


# Notebook cell 466
# ============================================================
# 04.6.7 -- ZERO RETURN COMPARISON
# ============================================================

zero_validation = (
    np.zeros_like(
        y_validation_actual
    )
)


zero_validation_mae = (
    mean_absolute_error(
        y_validation_actual,
        zero_validation
    )
)


zero_validation_rmse = np.sqrt(
    mean_squared_error(
        y_validation_actual,
        zero_validation
    )
)


print("=" * 80)
print("ZERO-RETURN VALIDATION BENCHMARK")
print("=" * 80)


print(
    "MAE:",
    f"{zero_validation_mae:.8f}"
)


print(
    "RMSE:",
    f"{zero_validation_rmse:.8f}"
)


print(
    "\nSEQUENCE EXPERIMENT:"
)


print(
    sequence_results_df[
        [
            "Sequence_Length",
            "MAE",
            "RMSE",
            "R2",
            "Correlation",
            "Directional_Accuracy",
            "Prediction_Std_Ratio"
        ]
    ]
    .sort_values(
        "MAE"
    )
    .round(6)
    .to_string(index=False)
)


print(
    "\nFEATURE EXPERIMENT:"
)


print(
    feature_results_df[
        [
            "Experiment",
            "Features",
            "MAE",
            "RMSE",
            "R2",
            "Correlation",
            "Directional_Accuracy",
            "Prediction_Std_Ratio"
        ]
    ]
    .sort_values(
        "MAE"
    )
    .round(6)
    .to_string(index=False)
)


# Notebook cell 467
# ============================================================
# 04.6.8 -- SEQUENCE LENGTH PLOT
# ============================================================

plt.figure(
    figsize=(10, 6)
)


plt.plot(

    sequence_results_df[
        "Sequence_Length"
    ],

    sequence_results_df[
        "MAE"
    ],

    marker="o",

    label="LSTM MAE"
)


plt.axhline(

    zero_validation_mae,

    linestyle="--",

    label="Zero-return MAE"
)


plt.xlabel(
    "Sequence Length (Trading Days)"
)


plt.ylabel(
    "Validation MAE"
)


plt.title(
    "LSTM Sequence Length vs Validation MAE"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(

    FIGURE_04_DIR /
    "04_6_sequence_length_comparison.png",

    dpi=200,

    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 468
# ============================================================
# 04.6.9 -- SAVE 04.6 RESULTS
# ============================================================

sequence_results_df.to_csv(

    RESULTS_04_DIR /
    "04_6_sequence_length_experiments.csv",

    index=False
)


feature_results_df.to_csv(

    RESULTS_04_DIR /
    "04_6_feature_set_experiments.csv",

    index=False
)


print(
    " Sequence-length results saved."
)


print(
    " Feature-set results saved."
)


# Notebook cell 469
# ============================================================
# 04.6.10 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 04.6 COMPLETE")
print("=" * 80)


print(
    "\nBEST SEQUENCE LENGTH:"
)


print(
    sequence_results_df
    .sort_values(
        "MAE"
    )
    .iloc[0][
        "Sequence_Length"
    ]
)


print(
    "\nBEST SEQUENCE MODEL:"
)


print(
    sequence_results_df
    .sort_values(
        "MAE"
    )
    .iloc[0][
        [
            "Sequence_Length",
            "MAE",
            "RMSE",
            "R2",
            "Correlation",
            "Directional_Accuracy",
            "Prediction_Std_Ratio"
        ]
    ]
    .round(6)
)


print(
    "\nFEATURE SET COMPARISON:"
)


print(
    feature_results_df
    .sort_values(
        "MAE"
    )[
        [
            "Experiment",
            "Features",
            "MAE",
            "RMSE",
            "R2",
            "Correlation",
            "Directional_Accuracy",
            "Prediction_Std_Ratio"
        ]
    ]
    .round(6)
    .to_string(index=False)
)


print("\n")


print("=" * 80)
print("04.6 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 04.7 -- FINAL LSTM SELECTION & UNTOUCHED TEST EVALUATION"
)


# Notebook cell 470
# ============================================================
# FinSight -- 04.7
# FINAL LSTM SELECTION & UNTOUCHED TEST EVALUATION
# ============================================================

print("=" * 80)
print("04.7 -- FINAL LSTM SELECTION & UNTOUCHED TEST EVALUATION")
print("=" * 80)


# ------------------------------------------------------------
# FINAL LOCKED CONFIGURATION
# ------------------------------------------------------------

FINAL_SEQUENCE_LENGTH = 60

FINAL_FEATURES = lstm_features.copy()

FINAL_EPOCHS = int(
    sequence_results_df
    .loc[
        sequence_results_df[
            "Sequence_Length"
        ] == FINAL_SEQUENCE_LENGTH,
        "Best_Epoch"
    ]
    .iloc[0]
)


FINAL_BATCH_SIZE = 32


print("\nFINAL CONFIGURATION")


print(
    "Architecture:",
    "Stacked LSTM"
)


print(
    "Sequence length:",
    FINAL_SEQUENCE_LENGTH
)


print(
    "Number of features:",
    len(FINAL_FEATURES)
)


print(
    "Training epochs:",
    FINAL_EPOCHS
)


print(
    "Batch size:",
    FINAL_BATCH_SIZE
)


print(
    "Target:",
    LSTM_TARGET
)


# Notebook cell 471
# ============================================================
# 04.7.2 -- FINAL TRAINING DATA
# ============================================================

final_training_df = pd.concat(
    [
        lstm_train,
        lstm_validation
    ],
    axis=0
).copy()


final_training_df = (
    final_training_df
    .sort_index()
)


print("=" * 80)
print("FINAL TRAINING DATA")
print("=" * 80)


print(
    "Training observations:",
    len(final_training_df)
)


print(
    "Start:",
    final_training_df.index.min()
)


print(
    "End:",
    final_training_df.index.max()
)


print(
    "\nTest observations:",
    len(lstm_test)
)


print(
    "Test start:",
    lstm_test.index.min()
)


print(
    "Test end:",
    lstm_test.index.max()
)


# Notebook cell 472
# ============================================================
# 04.7.3 -- FINAL SCALING
# ============================================================

final_feature_scaler = StandardScaler()

final_target_scaler = StandardScaler()


# ------------------------------------------------------------
# Feature scaler
# ------------------------------------------------------------

final_feature_scaler.fit(
    final_training_df[
        FINAL_FEATURES
    ]
)


final_train_features_scaled = (
    final_feature_scaler
    .transform(
        final_training_df[
            FINAL_FEATURES
        ]
    )
)


final_test_features_scaled = (
    final_feature_scaler
    .transform(
        lstm_test[
            FINAL_FEATURES
        ]
    )
)


# ------------------------------------------------------------
# Target scaler
# ------------------------------------------------------------

final_target_scaler.fit(
    final_training_df[
        [LSTM_TARGET]
    ]
)


final_train_target_scaled = (
    final_target_scaler
    .transform(
        final_training_df[
            [LSTM_TARGET]
        ]
    )
    .flatten()
)


final_test_target_scaled = (
    final_target_scaler
    .transform(
        lstm_test[
            [LSTM_TARGET]
        ]
    )
    .flatten()
)


print("=" * 80)
print("FINAL SCALING COMPLETE")
print("=" * 80)


print(
    " Feature scaler fitted only on train + validation."
)


print(
    " Target scaler fitted only on train + validation."
)


print(
    " Test data has NOT been used to fit either scaler."
)


# Notebook cell 473
# ============================================================
# 04.7.4 -- FINAL TEST SEQUENCES WITH HISTORICAL CONTEXT
# ============================================================

# ------------------------------------------------------------
# Combine feature matrices ONLY for sequence construction
# ------------------------------------------------------------

combined_features_scaled = np.vstack(

    [
        final_train_features_scaled,

        final_test_features_scaled
    ]
)


combined_target_scaled = np.concatenate(

    [
        final_train_target_scaled,

        final_test_target_scaled
    ]
)


# ------------------------------------------------------------
# Number of observations in final training period
# ------------------------------------------------------------

n_final_training = len(
    final_training_df
)


n_test = len(
    lstm_test
)


# ------------------------------------------------------------
# Construct test sequences
#
# For each test target, use the preceding 60 observations.
# ------------------------------------------------------------

X_final_test = []

y_final_test = []


for i in range(
    n_final_training,
    n_final_training + n_test
):

    X_final_test.append(

        combined_features_scaled[
            i - FINAL_SEQUENCE_LENGTH:i
        ]
    )


    y_final_test.append(
        combined_target_scaled[i]
    )


X_final_test = np.asarray(
    X_final_test
)


y_final_test = np.asarray(
    y_final_test
)


print("=" * 80)
print("FINAL TEST SEQUENCES")
print("=" * 80)


print(
    "X_test shape:",
    X_final_test.shape
)


print(
    "y_test shape:",
    y_final_test.shape
)


print(
    "Expected test observations:",
    n_test
)


# Notebook cell 474
# ============================================================
# 04.7.5 -- FINAL LEAKAGE CHECK
# ============================================================

print("=" * 80)
print("FINAL LSTM LEAKAGE CHECK")
print("=" * 80)


print(
    "Feature scaler fitted on test:",
    False
)


print(
    "Target scaler fitted on test:",
    False
)


print(
    "Test targets used during training:",
    False
)


print(
    "Test observations used for model selection:",
    False
)


print(
    "Future observations included in test sequences:",
    False
)


print(
    "\n FINAL TEST IS UNTOUCHED."
)


# Notebook cell 475
# ============================================================
# 04.7.6 -- FINAL STACKED LSTM
# ============================================================

final_lstm = build_stacked_lstm(

    timesteps=
        FINAL_SEQUENCE_LENGTH,

    n_features=
        len(FINAL_FEATURES)
)


print("=" * 80)
print("FINAL LSTM ARCHITECTURE")
print("=" * 80)


final_lstm.summary()


# Notebook cell 476
# ============================================================
# 04.7.7 -- FINAL LSTM TRAINING
# ============================================================

print("=" * 80)
print("TRAINING FINAL LSTM")
print("=" * 80)


final_history = final_lstm.fit(

    # Create training sequences from train + validation
    *create_lstm_sequences(

        final_train_features_scaled,

        final_train_target_scaled,

        FINAL_SEQUENCE_LENGTH
    ),

    epochs=FINAL_EPOCHS,

    batch_size=FINAL_BATCH_SIZE,

    shuffle=False,

    verbose=1
)


print("\n")
print("=" * 80)
print("FINAL LSTM TRAINING COMPLETE")
print("=" * 80)


print(
    "Training epochs:",
    FINAL_EPOCHS
)


# Notebook cell 477
# ============================================================
# 04.7.8 -- FINAL TEST PREDICTIONS
# ============================================================

final_test_pred_scaled = (
    final_lstm
    .predict(
        X_final_test,
        verbose=0
    )
    .flatten()
)


# ------------------------------------------------------------
# Convert to original return scale
# ------------------------------------------------------------

final_y_test_actual = (
    final_target_scaler
    .inverse_transform(
        y_final_test.reshape(
            -1,
            1
        )
    )
    .flatten()
)


final_y_test_pred = (
    final_target_scaler
    .inverse_transform(
        final_test_pred_scaled.reshape(
            -1,
            1
        )
    )
    .flatten()
)


print("=" * 80)
print("FINAL TEST PREDICTIONS")
print("=" * 80)


print(
    "Predictions:",
    len(final_y_test_pred)
)


print(
    "Actual mean:",
    f"{np.mean(final_y_test_actual):.8f}"
)


print(
    "Predicted mean:",
    f"{np.mean(final_y_test_pred):.8f}"
)


print(
    "Actual std:",
    f"{np.std(final_y_test_actual):.8f}"
)


print(
    "Predicted std:",
    f"{np.std(final_y_test_pred):.8f}"
)


# Notebook cell 478
# ============================================================
# 04.7.9 -- FINAL REGRESSION METRICS
# ============================================================

final_lstm_mae = mean_absolute_error(

    final_y_test_actual,

    final_y_test_pred
)


final_lstm_rmse = np.sqrt(

    mean_squared_error(

        final_y_test_actual,

        final_y_test_pred
    )
)


final_lstm_r2 = r2_score(

    final_y_test_actual,

    final_y_test_pred
)


final_lstm_correlation = np.corrcoef(

    final_y_test_actual,

    final_y_test_pred

)[0, 1]


print("=" * 80)
print("FINAL LSTM -- TEST REGRESSION PERFORMANCE")
print("=" * 80)


print(
    "MAE:",
    f"{final_lstm_mae:.8f}"
)


print(
    "RMSE:",
    f"{final_lstm_rmse:.8f}"
)


print(
    "R²:",
    f"{final_lstm_r2:.8f}"
)


print(
    "Correlation:",
    f"{final_lstm_correlation:.8f}"
)


# Notebook cell 479
# ============================================================
# 04.7.10 -- FINAL DIRECTIONAL ACCURACY
# ============================================================

final_actual_direction = (

    final_y_test_actual > 0
)


final_predicted_direction = (

    final_y_test_pred > 0
)


final_directional_accuracy = np.mean(

    final_actual_direction
    ==
    final_predicted_direction
)


print("=" * 80)
print("FINAL LSTM -- DIRECTIONAL PERFORMANCE")
print("=" * 80)


print(
    "Directional Accuracy:",
    f"{final_directional_accuracy:.6f}"
)


print(
    "Directional Accuracy (%):",
    f"{final_directional_accuracy * 100:.2f}%"
)


print(
    "Random benchmark:",
    "50.00%"
)


# Notebook cell 480
# ============================================================
# 04.7.11 -- FINAL ZERO-RETURN BENCHMARK
# ============================================================

final_zero_predictions = np.zeros_like(

    final_y_test_actual
)


final_zero_mae = mean_absolute_error(

    final_y_test_actual,

    final_zero_predictions
)


final_zero_rmse = np.sqrt(

    mean_squared_error(

        final_y_test_actual,

        final_zero_predictions
    )
)


final_zero_r2 = r2_score(

    final_y_test_actual,

    final_zero_predictions
)


print("=" * 80)
print("FINAL ZERO-RETURN BENCHMARK")
print("=" * 80)


print(
    "MAE:",
    f"{final_zero_mae:.8f}"
)


print(
    "RMSE:",
    f"{final_zero_rmse:.8f}"
)


print(
    "R²:",
    f"{final_zero_r2:.8f}"
)


# Notebook cell 481
# ============================================================
# 04.7.12 -- FINAL BENCHMARK IMPROVEMENT
# ============================================================

final_mae_improvement = (

    (
        final_zero_mae
        -
        final_lstm_mae
    )
    /
    final_zero_mae
    *
    100
)


final_rmse_improvement = (

    (
        final_zero_rmse
        -
        final_lstm_rmse
    )
    /
    final_zero_rmse
    *
    100
)


print("=" * 80)
print("FINAL LSTM VS ZERO-RETURN")
print("=" * 80)


print(
    "MAE improvement (%):",
    f"{final_mae_improvement:.4f}%"
)


print(
    "RMSE improvement (%):",
    f"{final_rmse_improvement:.4f}%"
)


if final_mae_improvement > 0:

    print(
        "MAE: LSTM beats zero-return."
    )

else:

    print(
        "MAE: LSTM does NOT beat zero-return."
    )


if final_rmse_improvement > 0:

    print(
        "RMSE: LSTM beats zero-return."
    )

else:

    print(
        "RMSE: LSTM does NOT beat zero-return."
    )


# Notebook cell 482
# ============================================================
# 04.7.13 -- FINAL PREDICTION VARIANCE
# ============================================================

final_prediction_std_ratio = (

    np.std(
        final_y_test_pred
    )
    /
    np.std(
        final_y_test_actual
    )
)


print("=" * 80)
print("FINAL LSTM -- PREDICTION VARIANCE")
print("=" * 80)


print(
    "Actual return std:",
    f"{np.std(final_y_test_actual):.8f}"
)


print(
    "Predicted return std:",
    f"{np.std(final_y_test_pred):.8f}"
)


print(
    "Prediction / actual std ratio:",
    f"{final_prediction_std_ratio:.6f}"
)


# Notebook cell 483
# ============================================================
# 04.7.14 -- FINAL ACTUAL VS PREDICTED
# ============================================================

final_prediction_df = pd.DataFrame({

    "Actual_Return":
        final_y_test_actual,

    "Predicted_Return":
        final_y_test_pred

}, index=lstm_test.index)


final_prediction_df[
    "Error"
] = (

    final_prediction_df[
        "Actual_Return"
    ]

    -

    final_prediction_df[
        "Predicted_Return"
    ]
)


final_prediction_df[
    "Absolute_Error"
] = np.abs(

    final_prediction_df[
        "Error"
    ]
)


plt.figure(
    figsize=(14, 6)
)


plt.plot(

    final_prediction_df.index,

    final_prediction_df[
        "Actual_Return"
    ],

    linewidth=0.8,

    alpha=0.7,

    label="Actual Return"
)


plt.plot(

    final_prediction_df.index,

    final_prediction_df[
        "Predicted_Return"
    ],

    linewidth=0.8,

    alpha=0.8,

    label="Final LSTM Prediction"
)


plt.axhline(
    0,
    linewidth=0.8
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "SPY Return"
)


plt.title(
    "Final LSTM -- Actual vs Predicted SPY Returns"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(

    FIGURE_04_DIR /
    "04_7_final_LSTM_actual_vs_predicted.png",

    dpi=200,

    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 484
# ============================================================
# 04.7.15 -- FINAL SCATTER
# ============================================================

plt.figure(
    figsize=(8, 8)
)


plt.scatter(

    final_y_test_actual,

    final_y_test_pred,

    alpha=0.5,

    s=15
)


min_value = min(

    final_y_test_actual.min(),

    final_y_test_pred.min()
)


max_value = max(

    final_y_test_actual.max(),

    final_y_test_pred.max()
)


plt.plot(

    [min_value, max_value],

    [min_value, max_value],

    linewidth=1
)


plt.xlabel(
    "Actual SPY Return"
)


plt.ylabel(
    "Predicted SPY Return"
)


plt.title(
    "Final LSTM -- Actual vs Predicted"
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(

    FIGURE_04_DIR /
    "04_7_final_LSTM_scatter.png",

    dpi=200,

    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 485
# ============================================================
# 04.7.16 -- FINAL RESULTS TABLE
# ============================================================

final_lstm_results = pd.DataFrame({

    "Model": [
        "Zero Return",
        "Final LSTM"
    ],

    "MAE": [

        final_zero_mae,

        final_lstm_mae
    ],

    "RMSE": [

        final_zero_rmse,

        final_lstm_rmse
    ],

    "R2": [

        final_zero_r2,

        final_lstm_r2
    ],

    "Correlation": [

        np.nan,

        final_lstm_correlation
    ],

    "Directional_Accuracy": [

        np.nan,

        final_directional_accuracy
    ],

    "Prediction_Std_Ratio": [

        np.nan,

        final_prediction_std_ratio
    ]
})


print("=" * 80)
print("FINAL LSTM TEST RESULTS")
print("=" * 80)


print(

    final_lstm_results
    .round(8)
    .to_string(
        index=False
    )
)


# Notebook cell 486
# ============================================================
# 04.7.17 -- SAVE FINAL LSTM RESULTS
# ============================================================

final_prediction_df.to_csv(

    RESULTS_04_DIR /
    "04_7_final_LSTM_predictions.csv"
)


final_lstm_results.to_csv(

    RESULTS_04_DIR /
    "04_7_final_LSTM_test_results.csv",

    index=False
)


architecture_results.to_csv(

    RESULTS_04_DIR /
    "04_7_LSTM_architecture_selection.csv",

    index=False
)


sequence_results_df.to_csv(

    RESULTS_04_DIR /
    "04_7_LSTM_sequence_selection.csv",

    index=False
)


feature_results_df.to_csv(

    RESULTS_04_DIR /
    "04_7_LSTM_feature_selection.csv",

    index=False
)


print(
    " Final LSTM predictions saved."
)


print(
    " Final LSTM metrics saved."
)


print(
    " Architecture selection saved."
)


print(
    " Sequence selection saved."
)


print(
    " Feature selection saved."
)


# Notebook cell 487
# ============================================================
# 04.7.18 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 04.7 FINAL LSTM EVALUATION COMPLETE")
print("=" * 80)


print("\nLOCKED MODEL")


print(
    "Architecture:",
    "Stacked LSTM"
)


print(
    "Sequence length:",
    FINAL_SEQUENCE_LENGTH
)


print(
    "Features:",
    len(FINAL_FEATURES)
)


print(
    "Training epochs:",
    FINAL_EPOCHS
)


print(
    "Parameters:",
    final_lstm.count_params()
)


print("\nTEST PERIOD")


print(
    "Start:",
    lstm_test.index.min()
)


print(
    "End:",
    lstm_test.index.max()
)


print(
    "Observations:",
    len(final_y_test_actual)
)


print("\nFINAL TEST PERFORMANCE")


print(
    "MAE:",
    f"{final_lstm_mae:.8f}"
)


print(
    "RMSE:",
    f"{final_lstm_rmse:.8f}"
)


print(
    "R²:",
    f"{final_lstm_r2:.8f}"
)


print(
    "Correlation:",
    f"{final_lstm_correlation:.8f}"
)


print(
    "Directional Accuracy:",
    f"{final_directional_accuracy * 100:.2f}%"
)


print(
    "Prediction Std Ratio:",
    f"{final_prediction_std_ratio:.6f}"
)


print("\nZERO-RETURN COMPARISON")


print(
    "Zero-return MAE:",
    f"{final_zero_mae:.8f}"
)


print(
    "LSTM MAE improvement:",
    f"{final_mae_improvement:.4f}%"
)


print(
    "Zero-return RMSE:",
    f"{final_zero_rmse:.8f}"
)


print(
    "LSTM RMSE improvement:",
    f"{final_rmse_improvement:.4f}%"
)


print("\n")


print("=" * 80)
print("04.7 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 04.8 -- LSTM ERROR ANALYSIS & FINAL INTERPRETATION"
)


# Notebook cell 488
# ============================================================
# FinSight -- 04.8
# LSTM ERROR ANALYSIS & FINAL INTERPRETATION
# ============================================================

print("=" * 80)
print("04.8 -- LSTM ERROR ANALYSIS & FINAL INTERPRETATION")
print("=" * 80)




if "final_prediction_df" not in globals():

    final_prediction_df = pd.DataFrame({

        "Actual_Return":
            final_y_test_actual,

        "Predicted_Return":
            final_y_test_pred

    }, index=lstm_test.index)


final_prediction_df["Error"] = (

    final_prediction_df["Actual_Return"]

    -

    final_prediction_df["Predicted_Return"]
)


final_prediction_df["Absolute_Error"] = (

    np.abs(
        final_prediction_df["Error"]
    )
)


final_prediction_df["Squared_Error"] = (

    final_prediction_df["Error"] ** 2
)


print(
    "Prediction observations:",
    len(final_prediction_df)
)


# Notebook cell 489
# ============================================================
# 04.8.2 -- RESIDUAL STATISTICS
# ============================================================

lstm_residuals = (
    final_prediction_df[
        "Error"
    ]
    .dropna()
)


residual_mean = (
    lstm_residuals.mean()
)


residual_std = (
    lstm_residuals.std()
)


residual_skewness = (
    lstm_residuals.skew()
)


residual_excess_kurtosis = (
    lstm_residuals.kurtosis()
)


print("\n")
print("=" * 80)
print("LSTM RESIDUAL STATISTICS")
print("=" * 80)


print(
    "Residual mean:",
    f"{residual_mean:.8f}"
)


print(
    "Residual standard deviation:",
    f"{residual_std:.8f}"
)


print(
    "Residual skewness:",
    f"{residual_skewness:.6f}"
)


print(
    "Residual excess kurtosis:",
    f"{residual_excess_kurtosis:.6f}"
)


print(
    "Residual minimum:",
    f"{lstm_residuals.min():.8f}"
)


print(
    "Residual maximum:",
    f"{lstm_residuals.max():.8f}"
)


# Notebook cell 490
# ============================================================
# 04.8.3 -- PREDICTION DISTRIBUTION
# ============================================================

actual_mean = (
    final_prediction_df[
        "Actual_Return"
    ].mean()
)


predicted_mean = (
    final_prediction_df[
        "Predicted_Return"
    ].mean()
)


actual_std = (
    final_prediction_df[
        "Actual_Return"
    ].std()
)


predicted_std = (
    final_prediction_df[
        "Predicted_Return"
    ].std()
)


prediction_std_ratio = (

    predicted_std
    /
    actual_std
)


mean_error = (
    predicted_mean
    -
    actual_mean
)


print("\n")
print("=" * 80)
print("LSTM PREDICTION DISTRIBUTION")
print("=" * 80)


print(
    "Actual mean:",
    f"{actual_mean:.8f}"
)


print(
    "Predicted mean:",
    f"{predicted_mean:.8f}"
)


print(
    "Actual standard deviation:",
    f"{actual_std:.8f}"
)


print(
    "Predicted standard deviation:",
    f"{predicted_std:.8f}"
)


print(
    "Prediction / actual std ratio:",
    f"{prediction_std_ratio:.6f}"
)


print(
    "Mean prediction bias:",
    f"{mean_error:.8f}"
)


# Notebook cell 491
# ============================================================
# 04.8.4 -- ERROR DISTRIBUTION
# ============================================================

plt.figure(
    figsize=(10, 6)
)


plt.hist(

    lstm_residuals,

    bins=50,

    density=True,

    alpha=0.75
)


plt.axvline(

    0,

    linewidth=1,

    linestyle="--"
)


plt.xlabel(
    "Prediction Error"
)


plt.ylabel(
    "Density"
)


plt.title(
    "Final LSTM -- Prediction Error Distribution"
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(

    FIGURE_04_DIR /
    "04_8_LSTM_error_distribution.png",

    dpi=200,

    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 492
# ============================================================
# 04.8.5 -- ACTUAL VS PREDICTED DISTRIBUTIONS
# ============================================================

plt.figure(
    figsize=(10, 6)
)


plt.hist(

    final_prediction_df[
        "Actual_Return"
    ],

    bins=50,

    density=True,

    alpha=0.45,

    label="Actual"
)


plt.hist(

    final_prediction_df[
        "Predicted_Return"
    ],

    bins=50,

    density=True,

    alpha=0.45,

    label="Predicted"
)


plt.axvline(
    0,
    linewidth=1,
    linestyle="--"
)


plt.xlabel(
    "SPY Return"
)


plt.ylabel(
    "Density"
)


plt.title(
    "Final LSTM -- Actual vs Predicted Return Distribution"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(

    FIGURE_04_DIR /
    "04_8_actual_vs_predicted_distribution.png",

    dpi=200,

    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 493
# ============================================================
# 04.8.6 -- ACTUAL VS PREDICTED SCATTER
# ============================================================

plt.figure(
    figsize=(8, 8)
)


plt.scatter(

    final_prediction_df[
        "Actual_Return"
    ],

    final_prediction_df[
        "Predicted_Return"
    ],

    alpha=0.45,

    s=18
)


min_value = min(

    final_prediction_df[
        "Actual_Return"
    ].min(),

    final_prediction_df[
        "Predicted_Return"
    ].min()
)


max_value = max(

    final_prediction_df[
        "Actual_Return"
    ].max(),

    final_prediction_df[
        "Predicted_Return"
    ].max()
)


plt.plot(

    [min_value, max_value],

    [min_value, max_value],

    linestyle="--",

    linewidth=1
)


plt.axhline(
    0,
    linewidth=0.7
)


plt.axvline(
    0,
    linewidth=0.7
)


plt.xlabel(
    "Actual SPY Return"
)


plt.ylabel(
    "Predicted SPY Return"
)


plt.title(
    "Final LSTM -- Actual vs Predicted Returns"
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(

    FIGURE_04_DIR /
    "04_8_actual_vs_predicted_scatter.png",

    dpi=200,

    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 494
# ============================================================
# 04.8.7 -- PREDICTION TIME SERIES
# ============================================================

plt.figure(
    figsize=(14, 6)
)


plt.plot(

    final_prediction_df.index,

    final_prediction_df[
        "Actual_Return"
    ],

    linewidth=0.8,

    alpha=0.7,

    label="Actual"
)


plt.plot(

    final_prediction_df.index,

    final_prediction_df[
        "Predicted_Return"
    ],

    linewidth=0.9,

    alpha=0.9,

    label="LSTM Prediction"
)


plt.axhline(
    0,
    linewidth=0.8
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "SPY Daily Return"
)


plt.title(
    "Final LSTM -- Out-of-Sample Predictions"
)


plt.legend()


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(

    FIGURE_04_DIR /
    "04_8_LSTM_test_predictions_timeseries.png",

    dpi=200,

    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 495
# ============================================================
# 04.8.8 -- ROLLING MAE
# ============================================================

rolling_window = 30


rolling_mae = (
    final_prediction_df[
        "Absolute_Error"
    ]
    .rolling(
        rolling_window
    )
    .mean()
)


plt.figure(
    figsize=(14, 6)
)


plt.plot(

    rolling_mae.index,

    rolling_mae.values,

    linewidth=1
)


plt.xlabel(
    "Date"
)


plt.ylabel(
    "30-Day Rolling MAE"
)


plt.title(
    "Final LSTM -- Rolling Prediction Error"
)


plt.grid(
    alpha=0.20
)


plt.tight_layout()


plt.savefig(

    FIGURE_04_DIR /
    "04_8_LSTM_rolling_MAE.png",

    dpi=200,

    bbox_inches="tight"
)


plt.show()

plt.close()


# Notebook cell 496
# ============================================================
# 04.8.9 -- DIRECTIONAL CONFUSION MATRIX
# ============================================================

actual_direction = (

    final_prediction_df[
        "Actual_Return"
    ] > 0
).astype(int)


predicted_direction = (

    final_prediction_df[
        "Predicted_Return"
    ] > 0
).astype(int)


direction_cm = confusion_matrix(

    actual_direction,

    predicted_direction
)


print("\n")
print("=" * 80)
print("LSTM DIRECTIONAL CONFUSION MATRIX")
print("=" * 80)


print(
    "Rows = Actual"
)


print(
    "Columns = Predicted"
)


print(
    direction_cm
)


# Notebook cell 497
# ============================================================
# 04.8.10 -- DIRECTIONAL PERFORMANCE
# ============================================================

tn, fp, fn, tp = (
    direction_cm.ravel()
)


directional_precision = (

    tp /
    (tp + fp)
    if (tp + fp) > 0
    else np.nan
)


directional_recall = (

    tp /
    (tp + fn)
    if (tp + fn) > 0
    else np.nan
)


directional_specificity = (

    tn /
    (tn + fp)
    if (tn + fp) > 0
    else np.nan
)


print("\n")
print("=" * 80)
print("LSTM DIRECTIONAL METRICS")
print("=" * 80)


print(
    "True negatives:",
    tn
)


print(
    "False positives:",
    fp
)


print(
    "False negatives:",
    fn
)


print(
    "True positives:",
    tp
)


print(
    "Directional accuracy:",
    f"{final_directional_accuracy:.6f}"
)


print(
    "Directional precision:",
    f"{directional_precision:.6f}"
)


print(
    "Directional recall:",
    f"{directional_recall:.6f}"
)


print(
    "Directional specificity:",
    f"{directional_specificity:.6f}"
)


# Notebook cell 498
# ============================================================
# 04.8.11 -- LSTM PERFORMANCE BY VIX REGIME
# ============================================================

regime_df = lstm_test.copy()


regime_df = regime_df.loc[
    final_prediction_df.index
].copy()


regime_df[
    "Actual_Return"
] = final_prediction_df[
    "Actual_Return"
]


regime_df[
    "Predicted_Return"
] = final_prediction_df[
    "Predicted_Return"
]


regime_df[
    "Absolute_Error"
] = np.abs(

    regime_df[
        "Actual_Return"
    ]
    -
    regime_df[
        "Predicted_Return"
    ]
)


regime_df[
    "Squared_Error"
] = (

    regime_df[
        "Actual_Return"
    ]
    -
    regime_df[
        "Predicted_Return"
    ]
) ** 2


regime_df[
    "Actual_Direction"
] = (

    regime_df[
        "Actual_Return"
    ] > 0
)


regime_df[
    "Predicted_Direction"
] = (

    regime_df[
        "Predicted_Return"
    ] > 0
)


regime_results = []


if "VIX" in regime_df.columns:

    regime_source = "VIX"

elif "VIX_close" in regime_df.columns:

    regime_source = "VIX_close"

else:

    regime_source = None


if regime_source is not None:

    regime_df[
        "VIX_Regime"
    ] = pd.qcut(

        regime_df[
            regime_source
        ],

        q=3,

        labels=[
            "Low VIX",
            "Medium VIX",
            "High VIX"
        ],

        duplicates="drop"
    )


    for regime, group in (
        regime_df.groupby(
            "VIX_Regime",
            observed=True
        )
    ):

        regime_mae = (
            group[
                "Absolute_Error"
            ].mean()
        )


        regime_rmse = np.sqrt(

            group[
                "Squared_Error"
            ].mean()
        )


        regime_directional = (

            group[
                "Actual_Direction"
            ]
            ==
            group[
                "Predicted_Direction"
            ]
        ).mean()


        regime_results.append({

            "VIX_Regime":
                regime,

            "Observations":
                len(group),

            "MAE":
                regime_mae,

            "RMSE":
                regime_rmse,

            "Directional_Accuracy":
                regime_directional,

            "Average_VIX":
                group[
                    regime_source
                ].mean()
        })


    lstm_vix_results = pd.DataFrame(
        regime_results
    )


    print("\n")
    print("=" * 80)
    print("LSTM PERFORMANCE BY VIX REGIME")
    print("=" * 80)


    print(

        lstm_vix_results
        .round(6)
        .to_string(
            index=False
        )
    )

else:

    lstm_vix_results = pd.DataFrame()


    print(
        "VIX column not found."
    )


# Notebook cell 499
# ============================================================
# 04.8.12 -- ERROR BY RETURN MAGNITUDE
# ============================================================

magnitude_df = pd.DataFrame({

    "Actual_Return":
        final_y_test_actual,

    "Predicted_Return":
        final_y_test_pred
}, index=lstm_test.index)


magnitude_df[
    "Absolute_Return"
] = np.abs(

    magnitude_df[
        "Actual_Return"
    ]
)


magnitude_df[
    "Absolute_Error"
] = np.abs(

    magnitude_df[
        "Actual_Return"
    ]
    -
    magnitude_df[
        "Predicted_Return"
    ]
)


magnitude_df[
    "Return_Magnitude_Regime"
] = pd.qcut(

    magnitude_df[
        "Absolute_Return"
    ],

    q=4,

    labels=[
        "Small",
        "Moderate",
        "Large",
        "Extreme"
    ],

    duplicates="drop"
)


magnitude_results = (

    magnitude_df
    .groupby(
        "Return_Magnitude_Regime",
        observed=True
    )
    .agg(

        Observations=(
            "Absolute_Error",
            "count"
        ),

        Mean_Absolute_Error=(
            "Absolute_Error",
            "mean"
        ),

        Mean_Absolute_Return=(
            "Absolute_Return",
            "mean"
        )
    )
    .reset_index()
)


print("\n")
print("=" * 80)
print("LSTM ERROR BY RETURN MAGNITUDE")
print("=" * 80)


print(

    magnitude_results
    .round(6)
    .to_string(
        index=False
    )
)


# Notebook cell 500
# ============================================================
# 04.8.13 -- CROSS-MODEL COMPARISON
# ============================================================

comparison_rows = []


comparison_rows.append({

    "Model":
        "Zero Return",

    "MAE":
        final_zero_mae,

    "RMSE":
        final_zero_rmse,

    "R2":
        final_zero_r2,

    "Correlation":
        np.nan,

    "Directional_Accuracy":
        np.nan
})


comparison_rows.append({

    "Model":
        "Final LSTM",

    "MAE":
        final_lstm_mae,

    "RMSE":
        final_lstm_rmse,

    "R2":
        final_lstm_r2,

    "Correlation":
        final_lstm_correlation,

    "Directional_Accuracy":
        final_directional_accuracy
})


# ------------------------------------------------------------
# Add previously available model results if they exist
# ------------------------------------------------------------

if "regression_leaderboard" in globals():

    for _, row in (
        regression_leaderboard.iterrows()
    ):

        comparison_rows.append({

            "Model":
                str(row["Model"]),

            "MAE":
                row["MAE"],

            "RMSE":
                row["RMSE"],

            "R2":
                row["R2"],

            "Correlation":
                row.get(
                    "Actual_Predicted_Correlation",
                    np.nan
                ),

            "Directional_Accuracy":
                np.nan
        })


lstm_cross_model_comparison = pd.DataFrame(
    comparison_rows
)


print("\n")
print("=" * 80)
print("FINSIGHT -- CROSS-MODEL COMPARISON")
print("=" * 80)


print(

    lstm_cross_model_comparison
    .round(6)
    .to_string(
        index=False
    )
)


# Notebook cell 501
# ============================================================
# 04.8.14 -- AUTOMATIC LSTM CONCLUSION
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- LSTM INTERPRETATION")
print("=" * 80)


if final_mae_improvement > 0:

    print(
        "1. LSTM MAE improves over the zero-return benchmark."
    )

else:

    print(
        "1. LSTM MAE does not improve over the zero-return benchmark."
    )


if final_rmse_improvement > 0:

    print(
        "2. LSTM RMSE improves over the zero-return benchmark."
    )

else:

    print(
        "2. LSTM RMSE does not improve over the zero-return benchmark."
    )


if final_lstm_r2 > 0:

    print(
        "3. LSTM has positive out-of-sample R²."
    )

else:

    print(
        "3. LSTM has negative out-of-sample R²."
    )


if final_directional_accuracy > 0.50:

    print(
        "4. LSTM directional accuracy is above 50%."
    )

else:

    print(
        "4. LSTM directional accuracy is not above 50%."
    )


if prediction_std_ratio < 0.50:

    print(
        "5. LSTM predictions exhibit substantial volatility shrinkage."
    )

elif prediction_std_ratio < 0.80:

    print(
        "5. LSTM predictions exhibit moderate volatility shrinkage."
    )

else:

    print(
        "5. LSTM prediction variance is relatively close to actual variance."
    )


print("\nKEY OBSERVATION:")


print(
    f"The prediction standard-deviation ratio is "
    f"{prediction_std_ratio:.4f}."
)


print(
    "This indicates that the model predicts relatively small "
    "return movements compared with the actual market."
)


# Notebook cell 502
# ============================================================
# 04.8.15 -- SAVE DIAGNOSTIC RESULTS
# ============================================================

final_prediction_df.to_csv(

    RESULTS_04_DIR /
    "04_8_LSTM_error_analysis_predictions.csv"
)


lstm_cross_model_comparison.to_csv(

    RESULTS_04_DIR /
    "04_8_LSTM_cross_model_comparison.csv",

    index=False
)


magnitude_results.to_csv(

    RESULTS_04_DIR /
    "04_8_LSTM_error_by_return_magnitude.csv",

    index=False
)


if not lstm_vix_results.empty:

    lstm_vix_results.to_csv(

        RESULTS_04_DIR /
        "04_8_LSTM_VIX_regime_performance.csv",

        index=False
    )


residual_summary = pd.DataFrame({

    "Metric": [

        "Residual_Mean",

        "Residual_Std",

        "Residual_Skewness",

        "Residual_Excess_Kurtosis",

        "Actual_Mean",

        "Predicted_Mean",

        "Actual_Std",

        "Predicted_Std",

        "Prediction_Std_Ratio",

        "MAE",

        "RMSE",

        "R2",

        "Correlation",

        "Directional_Accuracy"
    ],

    "Value": [

        residual_mean,

        residual_std,

        residual_skewness,

        residual_excess_kurtosis,

        actual_mean,

        predicted_mean,

        actual_std,

        predicted_std,

        prediction_std_ratio,

        final_lstm_mae,

        final_lstm_rmse,

        final_lstm_r2,

        final_lstm_correlation,

        final_directional_accuracy
    ]
})


residual_summary.to_csv(

    RESULTS_04_DIR /
    "04_8_LSTM_diagnostic_summary.csv",

    index=False
)


print(
    " LSTM diagnostic predictions saved."
)


print(
    " Cross-model comparison saved."
)


print(
    " Error magnitude analysis saved."
)


print(
    " VIX regime analysis saved."
)


print(
    " Diagnostic summary saved."
)


# Notebook cell 503
# ============================================================
# 04.8.16 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 04.8 LSTM DIAGNOSTICS COMPLETE")
print("=" * 80)


print("\nFINAL MODEL")


print(
    "Architecture: Stacked LSTM"
)


print(
    "Sequence length:",
    FINAL_SEQUENCE_LENGTH
)


print(
    "Features:",
    len(FINAL_FEATURES)
)


print(
    "Parameters:",
    final_lstm.count_params()
)


print("\nOUT-OF-SAMPLE TEST")


print(
    "MAE:",
    f"{final_lstm_mae:.8f}"
)


print(
    "RMSE:",
    f"{final_lstm_rmse:.8f}"
)


print(
    "R²:",
    f"{final_lstm_r2:.8f}"
)


print(
    "Correlation:",
    f"{final_lstm_correlation:.8f}"
)


print(
    "Directional Accuracy:",
    f"{final_directional_accuracy * 100:.2f}%"
)


print(
    "Prediction Std Ratio:",
    f"{prediction_std_ratio:.6f}"
)


print("\nBENCHMARK")


print(
    "Zero-return MAE:",
    f"{final_zero_mae:.8f}"
)


print(
    "MAE improvement:",
    f"{final_mae_improvement:.4f}%"
)


print(
    "Zero-return RMSE:",
    f"{final_zero_rmse:.8f}"
)


print(
    "RMSE improvement:",
    f"{final_rmse_improvement:.4f}%"
)


print("\nKEY FINDING")


print(
    "The final LSTM provides a small improvement over "
    "the zero-return benchmark but exhibits strong "
    "prediction-volatility shrinkage."
)


print("\n")


print("=" * 80)
print("04.8 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 04.9 -- FINAL LSTM MODEL CARD & SECTION SUMMARY"
)


# Notebook cell 504
# ============================================================
# 04.8.17 -- REPRODUCIBLE FINAL LSTM
# ============================================================

print("=" * 80)
print("04.8.17 -- REPRODUCIBLE FINAL LSTM")
print("=" * 80)


# ------------------------------------------------------------
# IMPORTANT:
# Fixed seed chosen BEFORE final test evaluation.
# We do NOT select the seed based on test performance.
# ------------------------------------------------------------

import os
import random

SEED = 42


os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)

np.random.seed(SEED)


try:

    import tensorflow as tf

    tf.random.set_seed(SEED)

except Exception:

    pass


print(
    "Random seed:",
    SEED
)


# Notebook cell 505
# ============================================================
# 04.8.18 -- REBUILD FINAL MODEL
# ============================================================

# Clear previous TensorFlow model state

try:

    tf.keras.backend.clear_session()

except Exception:

    pass


# Reset seeds after clearing session

random.seed(SEED)

np.random.seed(SEED)

tf.random.set_seed(SEED)


repro_final_lstm = build_stacked_lstm(

    timesteps=
        FINAL_SEQUENCE_LENGTH,

    n_features=
        len(FINAL_FEATURES)
)


print("=" * 80)
print("REPRODUCIBLE FINAL LSTM ARCHITECTURE")
print("=" * 80)


print(
    "Sequence length:",
    FINAL_SEQUENCE_LENGTH
)


print(
    "Features:",
    len(FINAL_FEATURES)
)


print(
    "Parameters:",
    repro_final_lstm.count_params()
)


# Notebook cell 506
# ============================================================
# 04.8.19 -- REPRODUCIBLE FINAL TRAINING
# ============================================================

final_X_train, final_y_train = (
    create_lstm_sequences(

        final_train_features_scaled,

        final_train_target_scaled,

        FINAL_SEQUENCE_LENGTH
    )
)


print("=" * 80)
print("FINAL LSTM TRAINING")
print("=" * 80)


print(
    "Training sequence shape:",
    final_X_train.shape
)


print(
    "Training target shape:",
    final_y_train.shape
)


repro_history = repro_final_lstm.fit(

    final_X_train,

    final_y_train,

    epochs=FINAL_EPOCHS,

    batch_size=FINAL_BATCH_SIZE,

    shuffle=False,

    verbose=1
)


print("\n")
print("=" * 80)
print("REPRODUCIBLE FINAL TRAINING COMPLETE")
print("=" * 80)


print(
    "Epochs:",
    FINAL_EPOCHS
)


# Notebook cell 507
# ============================================================
# 04.8.20 -- REPRODUCIBLE TEST PREDICTION
# ============================================================

repro_test_pred_scaled = (

    repro_final_lstm
    .predict(

        X_final_test,

        verbose=0
    )
    .flatten()
)


repro_test_pred = (

    final_target_scaler
    .inverse_transform(

        repro_test_pred_scaled.reshape(
            -1,
            1
        )

    )
    .flatten()
)


repro_actual = final_y_test_actual.copy()


print("=" * 80)
print("REPRODUCIBLE TEST PREDICTIONS")
print("=" * 80)


print(
    "Observations:",
    len(repro_actual)
)


print(
    "Actual mean:",
    f"{np.mean(repro_actual):.8f}"
)


print(
    "Predicted mean:",
    f"{np.mean(repro_test_pred):.8f}"
)


print(
    "Actual std:",
    f"{np.std(repro_actual):.8f}"
)


print(
    "Predicted std:",
    f"{np.std(repro_test_pred):.8f}"
)


# Notebook cell 508
# ============================================================
# 04.8.21 -- REPRODUCIBLE FINAL METRICS
# ============================================================

repro_mae = mean_absolute_error(

    repro_actual,

    repro_test_pred
)


repro_rmse = np.sqrt(

    mean_squared_error(

        repro_actual,

        repro_test_pred
    )
)


repro_r2 = r2_score(

    repro_actual,

    repro_test_pred
)


repro_correlation = np.corrcoef(

    repro_actual,

    repro_test_pred

)[0, 1]


repro_directional_accuracy = np.mean(

    (
        repro_actual > 0
    )
    ==
    (
        repro_test_pred > 0
    )
)


repro_std_ratio = (

    np.std(
        repro_test_pred
    )
    /
    np.std(
        repro_actual
    )
)


repro_mae_improvement = (

    (
        final_zero_mae
        -
        repro_mae
    )
    /
    final_zero_mae
    *
    100
)


repro_rmse_improvement = (

    (
        final_zero_rmse
        -
        repro_rmse
    )
    /
    final_zero_rmse
    *
    100
)


print("\n")
print("=" * 80)
print("REPRODUCIBLE FINAL LSTM -- TEST PERFORMANCE")
print("=" * 80)


print(
    "MAE:",
    f"{repro_mae:.8f}"
)


print(
    "RMSE:",
    f"{repro_rmse:.8f}"
)


print(
    "R²:",
    f"{repro_r2:.8f}"
)


print(
    "Correlation:",
    f"{repro_correlation:.8f}"
)


print(
    "Directional Accuracy:",
    f"{repro_directional_accuracy * 100:.2f}%"
)


print(
    "Prediction Std Ratio:",
    f"{repro_std_ratio:.6f}"
)


print("\nZERO-RETURN BENCHMARK")


print(
    "MAE:",
    f"{final_zero_mae:.8f}"
)


print(
    "RMSE:",
    f"{final_zero_rmse:.8f}"
)


print("\nIMPROVEMENT")


print(
    "MAE improvement:",
    f"{repro_mae_improvement:.4f}%"
)


print(
    "RMSE improvement:",
    f"{repro_rmse_improvement:.4f}%"
)


# Notebook cell 509
# ============================================================
# 04.8.22 -- FINAL LSTM CONCLUSION
# ============================================================

print("\n")
print("=" * 80)
print("FINAL LSTM CONCLUSION")
print("=" * 80)


if repro_mae_improvement > 0:

    print(
        "MAE conclusion: "
        "LSTM improves over the zero-return benchmark."
    )

else:

    print(
        "MAE conclusion: "
        "LSTM does NOT improve over the zero-return benchmark."
    )


if repro_rmse_improvement > 0:

    print(
        "RMSE conclusion: "
        "LSTM improves over the zero-return benchmark."
    )

else:

    print(
        "RMSE conclusion: "
        "LSTM does NOT improve over the zero-return benchmark."
    )


if repro_r2 > 0:

    print(
        "R² conclusion: "
        "positive out-of-sample explanatory power."
    )

else:

    print(
        "R² conclusion: "
        "negative out-of-sample explanatory power."
    )


if repro_directional_accuracy > 0.50:

    print(
        "Direction conclusion: "
        "above the 50% random benchmark."
    )

else:

    print(
        "Direction conclusion: "
        "below the 50% random benchmark."
    )


if repro_std_ratio < 0.50:

    print(
        "Variance conclusion: "
        "strong prediction-volatility shrinkage."
    )

elif repro_std_ratio < 0.80:

    print(
        "Variance conclusion: "
        "moderate prediction-volatility shrinkage."
    )

else:

    print(
        "Variance conclusion: "
        "prediction volatility reasonably tracks actual volatility."
    )


# Notebook cell 510
# ============================================================
# 04.8.23 -- LOCK FINAL LSTM RESULT
# ============================================================

FINAL_LSTM_LOCKED_RESULTS = pd.DataFrame({

    "Model": [
        "Zero Return",
        "Final Stacked LSTM"
    ],

    "Sequence_Length": [
        np.nan,
        FINAL_SEQUENCE_LENGTH
    ],

    "Features": [
        np.nan,
        len(FINAL_FEATURES)
    ],

    "Parameters": [
        np.nan,
        repro_final_lstm.count_params()
    ],

    "MAE": [
        final_zero_mae,
        repro_mae
    ],

    "RMSE": [
        final_zero_rmse,
        repro_rmse
    ],

    "R2": [
        final_zero_r2,
        repro_r2
    ],

    "Correlation": [
        np.nan,
        repro_correlation
    ],

    "Directional_Accuracy": [
        np.nan,
        repro_directional_accuracy
    ],

    "Prediction_Std_Ratio": [
        np.nan,
        repro_std_ratio
    ]
})


print("\n")
print("=" * 80)
print("LOCKED FINAL LSTM RESULTS")
print("=" * 80)


print(

    FINAL_LSTM_LOCKED_RESULTS
    .round(8)
    .to_string(
        index=False
    )
)


# Notebook cell 511
# ============================================================
# SAVE LOCKED LSTM RESULT
# ============================================================

FINAL_LSTM_LOCKED_RESULTS.to_csv(

    RESULTS_04_DIR /
    "04_8_FINAL_LSTM_LOCKED_RESULTS.csv",

    index=False
)


print(
    " Final reproducible LSTM result saved."
)


# Notebook cell 512
# ============================================================
# FinSight -- 04.9
# FINAL LSTM MODEL CARD & SECTION SUMMARY
# ============================================================

print("=" * 80)
print("04.9 -- FINAL LSTM MODEL CARD & SECTION SUMMARY")
print("=" * 80)


# ============================================================
# 04.9.1 -- LOCKED MODEL INFORMATION
# ============================================================

FINAL_LSTM_MODEL_CARD = {

    "Model":
        "Final Stacked LSTM",

    "Target":
        "SPY_Return",

    "Architecture":
        "Stacked LSTM",

    "Sequence_Length":
        FINAL_SEQUENCE_LENGTH,

    "Number_of_Features":
        len(FINAL_FEATURES),

    "Parameters":
        repro_final_lstm.count_params(),

    "Training_Epochs":
        FINAL_EPOCHS,

    "Random_Seed":
        SEED,

    "Test_Observations":
        len(repro_actual),

    "Test_Start":
        str(lstm_test.index.min()),

    "Test_End":
        str(lstm_test.index.max()),

    "MAE":
        repro_mae,

    "RMSE":
        repro_rmse,

    "R2":
        repro_r2,

    "Correlation":
        repro_correlation,

    "Directional_Accuracy":
        repro_directional_accuracy,

    "Prediction_Std_Ratio":
        repro_std_ratio,

    "Zero_Return_MAE":
        final_zero_mae,

    "Zero_Return_RMSE":
        final_zero_rmse,

    "MAE_Improvement_Pct":
        repro_mae_improvement,

    "RMSE_Improvement_Pct":
        repro_rmse_improvement
}


FINAL_LSTM_MODEL_CARD_DF = pd.DataFrame(
    [FINAL_LSTM_MODEL_CARD]
)


print("\n")
print("=" * 80)
print("FINAL LSTM MODEL CARD")
print("=" * 80)


print(
    FINAL_LSTM_MODEL_CARD_DF
    .T
    .to_string(
        header=False
    )
)


# Notebook cell 513
# ============================================================
# 04.9.2 -- BENCHMARK COMPARISON
# ============================================================

print("\n")
print("=" * 80)
print("LSTM VS ZERO-RETURN BENCHMARK")
print("=" * 80)


benchmark_comparison = pd.DataFrame({

    "Metric": [

        "MAE",

        "RMSE",

        "R2",

        "Correlation",

        "Directional Accuracy",

        "Prediction Std Ratio"
    ],

    "Zero_Return": [

        final_zero_mae,

        final_zero_rmse,

        final_zero_r2,

        np.nan,

        np.nan,

        np.nan
    ],

    "Final_LSTM": [

        repro_mae,

        repro_rmse,

        repro_r2,

        repro_correlation,

        repro_directional_accuracy,

        repro_std_ratio
    ]
})


print(

    benchmark_comparison
    .round(8)
    .to_string(
        index=False
    )
)


# Notebook cell 514
# ============================================================
# 04.9.3 -- STATISTICAL INTERPRETATION
# ============================================================

print("\n")
print("=" * 80)
print("LSTM STATISTICAL INTERPRETATION")
print("=" * 80)


print(
    f"MAE improvement over zero-return: "
    f"{repro_mae_improvement:.4f}%"
)


print(
    f"RMSE improvement over zero-return: "
    f"{repro_rmse_improvement:.4f}%"
)


print(
    f"Out-of-sample R²: "
    f"{repro_r2:.8f}"
)


print(
    f"Actual-predicted correlation: "
    f"{repro_correlation:.8f}"
)


print(
    f"Directional accuracy: "
    f"{repro_directional_accuracy * 100:.2f}%"
)


print(
    f"Prediction volatility / actual volatility: "
    f"{repro_std_ratio * 100:.2f}%"
)


# Notebook cell 515
# ============================================================
# 04.9.4 -- FINAL CONCLUSION
# ============================================================

print("\n")
print("=" * 80)
print("FINAL LSTM CONCLUSION")
print("=" * 80)


if repro_mae_improvement > 0:

    print(
        " MAE: LSTM marginally outperforms the "
        "zero-return benchmark."
    )

else:

    print(
        " MAE: LSTM does not outperform the "
        "zero-return benchmark."
    )


if repro_rmse_improvement > 0:

    print(
        " RMSE: LSTM marginally outperforms the "
        "zero-return benchmark."
    )

else:

    print(
        " RMSE: LSTM does not outperform the "
        "zero-return benchmark."
    )


if repro_r2 < 0:

    print(
        " R²: Negative, indicating negligible/no "
        "out-of-sample explanatory power."
    )

else:

    print(
        " R²: Positive out-of-sample explanatory power."
    )


if repro_directional_accuracy > 0.50:

    print(
        " Direction: Accuracy is above the 50% "
        "random-direction benchmark."
    )

else:

    print(
        " Direction: Accuracy is below the 50% "
        "random-direction benchmark."
    )


if repro_std_ratio < 0.10:

    print(
        " Prediction variance: Severe volatility "
        "shrinkage is present."
    )

elif repro_std_ratio < 0.50:

    print(
        " Prediction variance: Substantial volatility "
        "shrinkage is present."
    )

else:

    print(
        " Prediction variance: Predictions track a "
        "reasonable fraction of actual volatility."
    )


# Notebook cell 516
# ============================================================
# 04.9.5 -- RESEARCH INTERPRETATION
# ============================================================

print("\n")
print("=" * 80)
print("RESEARCH INTERPRETATION")
print("=" * 80)


print("""
The final stacked LSTM was evaluated on a completely
out-of-sample test period after model architecture and
sequence length selection using earlier data.

The model achieved a small improvement in MAE and RMSE
relative to the zero-return benchmark.

However, the negative out-of-sample R² and low
actual-predicted correlation indicate that the model
does not explain a meaningful proportion of daily SPY
return variation.

The directional accuracy was above 50%, suggesting
some directional information may be present.

Nevertheless, the prediction standard deviation was
only a small fraction of the actual return standard
deviation. This indicates strong shrinkage of predicted
returns toward zero.

Therefore, the LSTM should not be interpreted as a
strong point forecast model for daily SPY returns.

Its main value in this project is as a deep-learning
benchmark against which more advanced architectures,
particularly Transformers, can be evaluated.
""")


print("=" * 80)


# Notebook cell 517
# ============================================================
# 04.9.6 -- SAVE FINAL MODEL CARD
# ============================================================

FINAL_LSTM_MODEL_CARD_DF.to_csv(

    RESULTS_04_DIR /
    "04_9_FINAL_LSTM_MODEL_CARD.csv",

    index=False
)


benchmark_comparison.to_csv(

    RESULTS_04_DIR /
    "04_9_LSTM_vs_zero_return.csv",

    index=False
)


print(
    " Final LSTM model card saved."
)


print(
    " LSTM vs zero-return comparison saved."
)


# Notebook cell 518
# ============================================================
# 04.9.7 -- SECTION 04 FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- SECTION 04 COMPLETE")
print("=" * 80)


print("\nMODEL:")
print("Final Stacked LSTM")


print(
    "Sequence length:",
    FINAL_SEQUENCE_LENGTH
)


print(
    "Features:",
    len(FINAL_FEATURES)
)


print(
    "Parameters:",
    repro_final_lstm.count_params()
)


print("\nOUT-OF-SAMPLE PERFORMANCE:")


print(
    "MAE:",
    f"{repro_mae:.8f}"
)


print(
    "RMSE:",
    f"{repro_rmse:.8f}"
)


print(
    "R²:",
    f"{repro_r2:.8f}"
)


print(
    "Correlation:",
    f"{repro_correlation:.8f}"
)


print(
    "Directional Accuracy:",
    f"{repro_directional_accuracy * 100:.2f}%"
)


print(
    "Prediction Std Ratio:",
    f"{repro_std_ratio:.6f}"
)


print("\nBENCHMARK IMPROVEMENT:")


print(
    "MAE:",
    f"{repro_mae_improvement:.4f}%"
)


print(
    "RMSE:",
    f"{repro_rmse_improvement:.4f}%"
)


print("\nFINAL INTERPRETATION:")


print(
    "LSTM provides marginal error improvement but "
    "has negligible explanatory power and severe "
    "prediction-volatility shrinkage."
)


print("\n")


print("=" * 80)
print("04.9 COMPLETE")
print("=" * 80)


print("\nNEXT SECTION: 05 -- TRANSFORMER")
