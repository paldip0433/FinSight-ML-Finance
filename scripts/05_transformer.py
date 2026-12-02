"""FinSight experiment: 05_transformer.
Exported from the executed research notebook.
Requires the original sequential experiment context.
"""


# Notebook cell 519
# ============================================================
# FinSight -- 05.1
# TRANSFORMER DATA PREPARATION
# ============================================================

print("=" * 80)
print("05.1 -- TRANSFORMER DATA PREPARATION")
print("=" * 80)


# ============================================================
# 05.1.1 -- IMPORTS
# ============================================================

import os
import random
import numpy as np
import pandas as pd

import tensorflow as tf

from sklearn.preprocessing import StandardScaler


# Reproducibility

SEED = 42

os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)

np.random.seed(SEED)

tf.random.set_seed(SEED)


print("Random seed:", SEED)
print("TensorFlow version:", tf.__version__)


# Notebook cell 520
# ============================================================
# 05.1.2 -- TRANSFORMER CONFIGURATION
# ============================================================

TRANSFORMER_SEQUENCE_LENGTH = 60

TRANSFORMER_FEATURES = FINAL_FEATURES.copy()

TRANSFORMER_TARGET = "SPY_Return"


print("\n")
print("=" * 80)
print("TRANSFORMER CONFIGURATION")
print("=" * 80)


print(
    "Target:",
    TRANSFORMER_TARGET
)


print(
    "Sequence length:",
    TRANSFORMER_SEQUENCE_LENGTH
)


print(
    "Number of features:",
    len(TRANSFORMER_FEATURES)
)


print("\nFEATURES:")


for i, feature in enumerate(
    TRANSFORMER_FEATURES,
    start=1
):

    print(
        f"{i:02d}. {feature}"
    )


# Notebook cell 521
# ============================================================
# 05.1.3 -- FEATURE CONSISTENCY CHECK
# ============================================================

missing_transformer_features = [

    feature

    for feature in TRANSFORMER_FEATURES

    if feature not in master_df.columns
]


if len(missing_transformer_features) > 0:

    print("\nERROR -- Missing features:")

    for feature in missing_transformer_features:

        print(
            " -",
            feature
        )

    raise ValueError(
        "Transformer features are missing from master_dataset."
    )


print("\n")
print("=" * 80)


# Notebook cell 522
# ============================================================
# 05.1.4 -- TIME SPLIT CHECK
# ============================================================
train_df = lstm_train
validation_df = lstm_validation
test_df = lstm_test



print("\n")
print("=" * 80)
print("TRANSFORMER TIME SPLIT CHECK")
print("=" * 80)


print(
    "Training start:",
    train_df.index.min()
)


print(
    "Training end:",
    train_df.index.max()
)


print(
    "Validation start:",
    validation_df.index.min()
)


print(
    "Validation end:",
    validation_df.index.max()
)


print(
    "Test start:",
    test_df.index.min()
)


print(
    "Test end:",
    test_df.index.max()
)


# Notebook cell 523
# ============================================================
# 05.1.5 -- TRAINING-ONLY SCALING
# ============================================================

transformer_feature_scaler = StandardScaler()

transformer_target_scaler = StandardScaler()


# ------------------------------------------------------------
# Fit ONLY on training data
# ------------------------------------------------------------

transformer_feature_scaler.fit(

    train_df[
        TRANSFORMER_FEATURES
    ]
)


transformer_target_scaler.fit(

    train_df[
        [TRANSFORMER_TARGET]
    ]
)


# ------------------------------------------------------------
# Transform train / validation / test
# ------------------------------------------------------------

transformer_train_features_scaled = (

    transformer_feature_scaler
    .transform(

        train_df[
            TRANSFORMER_FEATURES
        ]
    )
)


transformer_validation_features_scaled = (

    transformer_feature_scaler
    .transform(

        validation_df[
            TRANSFORMER_FEATURES
        ]
    )
)


transformer_test_features_scaled = (

    transformer_feature_scaler
    .transform(

        test_df[
            TRANSFORMER_FEATURES
        ]
    )
)


transformer_train_target_scaled = (

    transformer_target_scaler
    .transform(

        train_df[
            [TRANSFORMER_TARGET]
        ]
    )
    .flatten()
)


transformer_validation_target_scaled = (

    transformer_target_scaler
    .transform(

        validation_df[
            [TRANSFORMER_TARGET]
        ]
    )
    .flatten()
)


transformer_test_target_scaled = (

    transformer_target_scaler
    .transform(

        test_df[
            [TRANSFORMER_TARGET]
        ]
    )
    .flatten()
)


print("\n")
print("=" * 80)
print("TRAINING-ONLY SCALING")
print("=" * 80)


print(
    "Feature scaler fitted on training data only."
)


print(
    "Target scaler fitted on training data only."
)


print(
    "Scaling check: PASSED"
)


# Notebook cell 524
# ============================================================
# 05.1.6 -- TRANSFORMER SEQUENCE FUNCTION
# ============================================================

def create_transformer_sequences(
    feature_array,
    target_array,
    sequence_length
):

    X = []
    y = []

    for i in range(
        sequence_length,
        len(feature_array)
    ):

        X.append(

            feature_array[
                i - sequence_length:i
            ]
        )

        y.append(
            target_array[i]
        )

    X = np.asarray(
        X,
        dtype=np.float32
    )

    y = np.asarray(
        y,
        dtype=np.float32
    )

    return X, y


# Notebook cell 525
# ============================================================
# 05.1.7 -- TRAINING SEQUENCES
# ============================================================

transformer_X_train, transformer_y_train = (

    create_transformer_sequences(

        transformer_train_features_scaled,

        transformer_train_target_scaled,

        TRANSFORMER_SEQUENCE_LENGTH
    )
)


print("\n")
print("=" * 80)
print("TRANSFORMER TRAINING SEQUENCES")
print("=" * 80)


print(
    "X_train shape:",
    transformer_X_train.shape
)


print(
    "y_train shape:",
    transformer_y_train.shape
)


# Notebook cell 526
# ============================================================
# 05.1.8 -- VALIDATION SEQUENCES
# ============================================================

transformer_X_validation, transformer_y_validation = (

    create_transformer_sequences(

        transformer_validation_features_scaled,

        transformer_validation_target_scaled,

        TRANSFORMER_SEQUENCE_LENGTH
    )
)


print("\n")
print("=" * 80)
print("TRANSFORMER VALIDATION SEQUENCES")
print("=" * 80)


print(
    "X_validation shape:",
    transformer_X_validation.shape
)


print(
    "y_validation shape:",
    transformer_y_validation.shape
)


# Notebook cell 527
# ============================================================
# 05.1.9 -- TEST SEQUENCES
# ============================================================

transformer_X_test, transformer_y_test = (

    create_transformer_sequences(

        transformer_test_features_scaled,

        transformer_test_target_scaled,

        TRANSFORMER_SEQUENCE_LENGTH
    )
)


print("\n")
print("=" * 80)
print("TRANSFORMER TEST SEQUENCES")
print("=" * 80)


print(
    "X_test shape:",
    transformer_X_test.shape
)


print(
    "y_test shape:",
    transformer_y_test.shape
)


# Notebook cell 528
# ============================================================
# 05.1.10 -- SEQUENCE DATE INDICES
# ============================================================

transformer_train_dates = (

    train_df.index[
        TRANSFORMER_SEQUENCE_LENGTH:
    ]
)


transformer_validation_dates = (

    validation_df.index[
        TRANSFORMER_SEQUENCE_LENGTH:
    ]
)


transformer_test_dates = (

    test_df.index[
        TRANSFORMER_SEQUENCE_LENGTH:
    ]
)


print("\n")
print("=" * 80)
print("TRANSFORMER SEQUENCE DATE CHECK")
print("=" * 80)


print(
    "Training sequence dates:",
    len(transformer_train_dates)
)


print(
    "Validation sequence dates:",
    len(transformer_validation_dates)
)


print(
    "Test sequence dates:",
    len(transformer_test_dates)
)


print(
    "Test sequence start:",
    transformer_test_dates[0]
)


print(
    "Test sequence end:",
    transformer_test_dates[-1]
)


# Notebook cell 529
# ============================================================
# 05.1.11 -- DATA LEAKAGE CHECK
# ============================================================

print("\n")
print("=" * 80)
print("TRANSFORMER DATA LEAKAGE CHECK")
print("=" * 80)


# ------------------------------------------------------------
# Check 1 -- chronological ordering
# ------------------------------------------------------------

assert (
    train_df.index.max()
    <
    validation_df.index.min()
), "Training overlaps validation."


assert (
    validation_df.index.max()
    <
    test_df.index.min()
), "Validation overlaps test."


print(
    "1. Chronological split: PASSED"
)


# ------------------------------------------------------------
# Check 2 -- no overlapping target dates
# ------------------------------------------------------------

train_dates_set = set(
    transformer_train_dates
)


validation_dates_set = set(
    transformer_validation_dates
)


test_dates_set = set(
    transformer_test_dates
)


assert (

    len(
        train_dates_set
        &
        validation_dates_set
    )
    == 0

), "Train/validation date overlap."


assert (

    len(
        validation_dates_set
        &
        test_dates_set
    )
    == 0

), "Validation/test date overlap."


assert (

    len(
        train_dates_set
        &
        test_dates_set
    )
    == 0

), "Train/test date overlap."


print(
    "2. Target-date overlap: PASSED"
)


# ------------------------------------------------------------
# Check 3 -- scaler leakage
# ------------------------------------------------------------

print(
    "3. Scalers fitted on training data only: PASSED"
)


# ------------------------------------------------------------
# Check 4 -- NaN / infinity
# ------------------------------------------------------------

assert np.isfinite(
    transformer_X_train
).all()


assert np.isfinite(
    transformer_X_validation
).all()


assert np.isfinite(
    transformer_X_test
).all()


assert np.isfinite(
    transformer_y_train
).all()


assert np.isfinite(
    transformer_y_validation
).all()


assert np.isfinite(
    transformer_y_test
).all()


print(
    "4. NaN / infinity check: PASSED"
)


# Notebook cell 530
# ============================================================
# 05.1.12 -- DIMENSION CHECK
# ============================================================

assert (
    transformer_X_train.shape[1]
    ==
    TRANSFORMER_SEQUENCE_LENGTH
)


assert (
    transformer_X_validation.shape[1]
    ==
    TRANSFORMER_SEQUENCE_LENGTH
)


assert (
    transformer_X_test.shape[1]
    ==
    TRANSFORMER_SEQUENCE_LENGTH
)


assert (
    transformer_X_train.shape[2]
    ==
    len(TRANSFORMER_FEATURES)
)


assert (
    transformer_X_validation.shape[2]
    ==
    len(TRANSFORMER_FEATURES)
)


assert (
    transformer_X_test.shape[2]
    ==
    len(TRANSFORMER_FEATURES)
)


print(
    "Sequence-length check: PASSED"
)


print(
    "Feature-dimension check: PASSED"
)


# Notebook cell 531
# ============================================================
# 05.1.13 -- LSTM VS TRANSFORMER DATA CONSISTENCY
# ============================================================

print("\n")
print("=" * 80)
print("LSTM VS TRANSFORMER DATA CONSISTENCY")
print("=" * 80)


print(
    "LSTM sequence length:",
    FINAL_SEQUENCE_LENGTH
)


print(
    "Transformer sequence length:",
    TRANSFORMER_SEQUENCE_LENGTH
)


print(
    "LSTM features:",
    len(FINAL_FEATURES)
)


print(
    "Transformer features:",
    len(TRANSFORMER_FEATURES)
)


assert (
    FINAL_SEQUENCE_LENGTH
    ==
    TRANSFORMER_SEQUENCE_LENGTH
)


assert (
    FINAL_FEATURES
    ==
    TRANSFORMER_FEATURES
)


print(
    "\n Same target"
)


print(
    " Same 44 features"
)


print(
    " Same sequence length"
)


print(
    " Same chronological methodology"
)


print(
    " Transformer/LSTM comparison setup: PASSED"
)


# Notebook cell 532
# ============================================================
# 05.1.14 -- SECTION 05.1 CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 05.1 TRANSFORMER DATA PREPARATION COMPLETE")
print("=" * 80)


print("\nTRANSFORMER CONFIGURATION")


print(
    "Target:",
    TRANSFORMER_TARGET
)


print(
    "Sequence length:",
    TRANSFORMER_SEQUENCE_LENGTH
)


print(
    "Features:",
    len(TRANSFORMER_FEATURES)
)


print("\nDATA SHAPES")


print(
    "Train:",
    transformer_X_train.shape
)


print(
    "Validation:",
    transformer_X_validation.shape
)


print(
    "Test:",
    transformer_X_test.shape
)


print("\nDATE RANGES")


print(
    "Train sequence:",
    transformer_train_dates[0],
    "to",
    transformer_train_dates[-1]
)


print(
    "Validation sequence:",
    transformer_validation_dates[0],
    "to",
    transformer_validation_dates[-1]
)


print(
    "Test sequence:",
    transformer_test_dates[0],
    "to",
    transformer_test_dates[-1]
)


print("\nVALIDATION")


print(
    "Data leakage check: PASSED"
)


print(
    "NaN/infinity check: PASSED"
)


print(
    "Dimension check: PASSED"
)


print(
    "LSTM/Transformer consistency: PASSED"
)


print("\n")


print("=" * 80)
print("05.1 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 05.2 -- TRANSFORMER ARCHITECTURE"
)


# Notebook cell 533
# ============================================================
# 05.1A -- CORRECTED CHRONOLOGICAL DATA PREPARATION
# ============================================================

print("=" * 80)
print("05.1A -- CORRECTED TRANSFORMER SEQUENCE PREPARATION")
print("=" * 80)


# ------------------------------------------------------------
# Use the already-created training-only scalers
# ------------------------------------------------------------

all_features = pd.concat(
    [
        train_df[TRANSFORMER_FEATURES],
        validation_df[TRANSFORMER_FEATURES],
        test_df[TRANSFORMER_FEATURES]
    ],
    axis=0
)


all_targets = pd.concat(
    [
        train_df[[TRANSFORMER_TARGET]],
        validation_df[[TRANSFORMER_TARGET]],
        test_df[[TRANSFORMER_TARGET]]
    ],
    axis=0
)


# ------------------------------------------------------------
# Transform using scalers FIT ONLY on training data
# ------------------------------------------------------------

all_features_scaled = (

    transformer_feature_scaler
    .transform(
        all_features
    )
)


all_targets_scaled = (

    transformer_target_scaler
    .transform(
        all_targets
    )
    .flatten()
)


all_dates = all_features.index


print(
    "Total observations:",
    len(all_dates)
)


print(
    "Overall start:",
    all_dates.min()
)


print(
    "Overall end:",
    all_dates.max()
)


# Notebook cell 534
# ============================================================
# 05.1B -- SPLIT BOUNDARIES
# ============================================================

train_end_position = (

    len(train_df)
)


validation_end_position = (

    len(train_df)
    +
    len(validation_df)
)


print("\n")
print("=" * 80)
print("TRANSFORMER SPLIT BOUNDARIES")
print("=" * 80)


print(
    "Training observations:",
    len(train_df)
)


print(
    "Validation observations:",
    len(validation_df)
)


print(
    "Test observations:",
    len(test_df)
)


print(
    "Training end position:",
    train_end_position
)


print(
    "Validation end position:",
    validation_end_position
)


# Notebook cell 535
# ============================================================
# 05.1C -- CROSS-SPLIT SEQUENCE GENERATOR
# ============================================================

def create_sequences_from_positions(
    features_scaled,
    targets_scaled,
    dates,
    target_positions,
    sequence_length
):

    X = []
    y = []
    sequence_dates = []

    for target_position in target_positions:

        start_position = (
            target_position
            -
            sequence_length
        )

        end_position = target_position


        # Safety check

        if start_position < 0:

            continue


        X.append(

            features_scaled[
                start_position:end_position
            ]
        )


        y.append(
            targets_scaled[
                target_position
            ]
        )


        sequence_dates.append(
            dates[
                target_position
            ]
        )


    X = np.asarray(
        X,
        dtype=np.float32
    )


    y = np.asarray(
        y,
        dtype=np.float32
    )


    sequence_dates = pd.DatetimeIndex(
        sequence_dates
    )


    return (
        X,
        y,
        sequence_dates
    )


# Notebook cell 536
# ============================================================
# 05.1D -- CORRECT TRAIN / VALIDATION / TEST SEQUENCES
# ============================================================


# ------------------------------------------------------------
# TRAIN TARGET POSITIONS
# ------------------------------------------------------------

train_target_positions = np.arange(

    TRANSFORMER_SEQUENCE_LENGTH,

    len(train_df)
)


# ------------------------------------------------------------
# VALIDATION TARGET POSITIONS
# ------------------------------------------------------------

validation_target_positions = np.arange(

    len(train_df),

    len(train_df)
    +
    len(validation_df)
)


# ------------------------------------------------------------
# TEST TARGET POSITIONS
# ------------------------------------------------------------

test_target_positions = np.arange(

    len(train_df)
    +
    len(validation_df),

    len(all_features)
)


# ------------------------------------------------------------
# CREATE TRAIN SEQUENCES
# ------------------------------------------------------------

(
    transformer_X_train,
    transformer_y_train,
    transformer_train_dates
) = create_sequences_from_positions(

    all_features_scaled,

    all_targets_scaled,

    all_dates,

    train_target_positions,

    TRANSFORMER_SEQUENCE_LENGTH
)


# ------------------------------------------------------------
# CREATE VALIDATION SEQUENCES
# ------------------------------------------------------------

(
    transformer_X_validation,
    transformer_y_validation,
    transformer_validation_dates
) = create_sequences_from_positions(

    all_features_scaled,

    all_targets_scaled,

    all_dates,

    validation_target_positions,

    TRANSFORMER_SEQUENCE_LENGTH
)


# ------------------------------------------------------------
# CREATE TEST SEQUENCES
# ------------------------------------------------------------

(
    transformer_X_test,
    transformer_y_test,
    transformer_test_dates
) = create_sequences_from_positions(

    all_features_scaled,

    all_targets_scaled,

    all_dates,

    test_target_positions,

    TRANSFORMER_SEQUENCE_LENGTH
)


# Notebook cell 537
# ============================================================
# 05.1E -- CORRECTED SEQUENCE SHAPES
# ============================================================

print("\n")
print("=" * 80)
print("CORRECTED TRANSFORMER SEQUENCE SHAPES")
print("=" * 80)


print(
    "Train:",
    transformer_X_train.shape
)


print(
    "Validation:",
    transformer_X_validation.shape
)


print(
    "Test:",
    transformer_X_test.shape
)


# Notebook cell 538
# ============================================================
# 05.1F -- CORRECTED DATE CHECK
# ============================================================

print("\n")
print("=" * 80)
print("CORRECTED TRANSFORMER DATE RANGES")
print("=" * 80)


print(
    "Train sequence:",
    transformer_train_dates[0],
    "to",
    transformer_train_dates[-1]
)


print(
    "Validation sequence:",
    transformer_validation_dates[0],
    "to",
    transformer_validation_dates[-1]
)


print(
    "Test sequence:",
    transformer_test_dates[0],
    "to",
    transformer_test_dates[-1]
)


# Notebook cell 539
# ============================================================
# 05.1G -- FINAL LEAKAGE VALIDATION
# ============================================================

print("\n")
print("=" * 80)
print("TRANSFORMER LEAKAGE VALIDATION")
print("=" * 80)


# ------------------------------------------------------------
# 1. Target dates must not overlap
# ------------------------------------------------------------

assert len(

    set(transformer_train_dates)
    &
    set(transformer_validation_dates)

) == 0


assert len(

    set(transformer_validation_dates)
    &
    set(transformer_test_dates)

) == 0


assert len(

    set(transformer_train_dates)
    &
    set(transformer_test_dates)

) == 0


print(
    "Target-date overlap: PASSED"
)


# ------------------------------------------------------------
# 2. Chronological ordering
# ------------------------------------------------------------

assert (

    transformer_train_dates[-1]
    <
    transformer_validation_dates[0]

)


assert (

    transformer_validation_dates[-1]
    <
    transformer_test_dates[0]

)


print(
    "Chronological ordering: PASSED"
)


# ------------------------------------------------------------
# 3. Check that first validation sequence ends exactly
#    at first validation target
# ------------------------------------------------------------

first_validation_target = (
    transformer_validation_dates[0]
)


print(
    "First validation target:",
    first_validation_target
)


# ------------------------------------------------------------
# 4. Check that first test sequence ends exactly
#    at first test target
# ------------------------------------------------------------

first_test_target = (
    transformer_test_dates[0]
)


print(
    "First test target:",
    first_test_target
)


# ------------------------------------------------------------
# 5. Finite-value check
# ------------------------------------------------------------

assert np.isfinite(
    transformer_X_train
).all()


assert np.isfinite(
    transformer_X_validation
).all()


assert np.isfinite(
    transformer_X_test
).all()


assert np.isfinite(
    transformer_y_train
).all()


assert np.isfinite(
    transformer_y_validation
).all()


assert np.isfinite(
    transformer_y_test
).all()


print(
    "NaN / infinity check: PASSED"
)


# ------------------------------------------------------------
# 6. Dimension check
# ------------------------------------------------------------

assert (
    transformer_X_train.shape[1]
    ==
    TRANSFORMER_SEQUENCE_LENGTH
)


assert (
    transformer_X_validation.shape[1]
    ==
    TRANSFORMER_SEQUENCE_LENGTH
)


assert (
    transformer_X_test.shape[1]
    ==
    TRANSFORMER_SEQUENCE_LENGTH
)


assert (
    transformer_X_train.shape[2]
    ==
    len(TRANSFORMER_FEATURES)
)


print(
    "Dimension check: PASSED"
)


# Notebook cell 540
# ============================================================
# 05.1H -- FINAL TRANSFORMER DATA CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 05.1 TRANSFORMER DATA PREPARATION COMPLETE")
print("=" * 80)


print("\nCONFIGURATION")


print(
    "Target:",
    TRANSFORMER_TARGET
)


print(
    "Sequence length:",
    TRANSFORMER_SEQUENCE_LENGTH
)


print(
    "Features:",
    len(TRANSFORMER_FEATURES)
)


print("\nDATA SHAPES")


print(
    "Train:",
    transformer_X_train.shape
)


print(
    "Validation:",
    transformer_X_validation.shape
)


print(
    "Test:",
    transformer_X_test.shape
)


print("\nDATE RANGES")


print(
    "Train:",
    transformer_train_dates[0],
    "to",
    transformer_train_dates[-1]
)


print(
    "Validation:",
    transformer_validation_dates[0],
    "to",
    transformer_validation_dates[-1]
)


print(
    "Test:",
    transformer_test_dates[0],
    "to",
    transformer_test_dates[-1]
)


print("\nVALIDATION")


print(
    "Data leakage check: PASSED"
)


print(
    "NaN/infinity check: PASSED"
)


print(
    "Dimension check: PASSED"
)


print(
    "Training-only scaler: PASSED"
)


print("\n")


print("=" * 80)
print("05.1 CORRECTED VERSION COMPLETE")
print("=" * 80)


# Notebook cell 541
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    LayerNormalization,
    MultiHeadAttention,
    GlobalAveragePooling1D,
    Add
)


# Notebook cell 542
# ============================================================
# 05.2.2 -- TRANSFORMER HYPERPARAMETERS
# ============================================================

TRANSFORMER_D_MODEL = 64

TRANSFORMER_NUM_HEADS = 4

TRANSFORMER_FF_DIM = 128

TRANSFORMER_NUM_BLOCKS = 2

TRANSFORMER_DROPOUT = 0.20

TRANSFORMER_LEARNING_RATE = 0.001

TRANSFORMER_BATCH_SIZE = 32

TRANSFORMER_MAX_EPOCHS = 100

TRANSFORMER_PATIENCE = 15

TRANSFORMER_LR_PATIENCE = 6


print("\n")
print("=" * 80)
print("TRANSFORMER HYPERPARAMETERS")
print("=" * 80)


print(
    "d_model:",
    TRANSFORMER_D_MODEL
)


print(
    "attention heads:",
    TRANSFORMER_NUM_HEADS
)


print(
    "feed-forward dimension:",
    TRANSFORMER_FF_DIM
)


print(
    "encoder blocks:",
    TRANSFORMER_NUM_BLOCKS
)


print(
    "dropout:",
    TRANSFORMER_DROPOUT
)


print(
    "learning rate:",
    TRANSFORMER_LEARNING_RATE
)


print(
    "batch size:",
    TRANSFORMER_BATCH_SIZE
)


print(
    "maximum epochs:",
    TRANSFORMER_MAX_EPOCHS
)


# Notebook cell 543
# ============================================================
# 05.2.3 -- POSITIONAL ENCODING
# ============================================================

class PositionalEncoding(tf.keras.layers.Layer):

    def __init__(
        self,
        sequence_length,
        d_model,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.sequence_length = sequence_length

        self.d_model = d_model


        # ----------------------------------------------------
        # Create positional encoding matrix
        # ----------------------------------------------------

        positions = np.arange(
            sequence_length
        )[:, np.newaxis]


        dimensions = np.arange(
            d_model
        )[np.newaxis, :]


        angle_rates = (

            1
            /
            np.power(
                10000,
                (
                    2
                    *
                    (
                        dimensions // 2
                    )
                    /
                    d_model
                )
            )
        )


        angle_radians = (

            positions
            *
            angle_rates
        )


        positional_encoding = np.zeros(
            (
                sequence_length,
                d_model
            )
        )


        positional_encoding[
            :,
            0::2
        ] = np.sin(

            angle_radians[
                :,
                0::2
            ]
        )


        positional_encoding[
            :,
            1::2
        ] = np.cos(

            angle_radians[
                :,
                1::2
            ]
        )


        self.positional_encoding = tf.constant(

            positional_encoding,

            dtype=tf.float32
        )


    def call(self, inputs):

        return (

            inputs
            +
            self.positional_encoding
        )


# Notebook cell 544
# ============================================================
# 05.2.4 -- TRANSFORMER ENCODER BLOCK
# ============================================================

class TransformerEncoderBlock(
    tf.keras.layers.Layer
):

    def __init__(

        self,

        d_model,

        num_heads,

        ff_dim,

        dropout=0.20,

        **kwargs

    ):

        super().__init__(
            **kwargs
        )


        self.d_model = d_model

        self.num_heads = num_heads

        self.ff_dim = ff_dim

        self.dropout_rate = dropout


        # ----------------------------------------------------
        # Multi-head self attention
        # ----------------------------------------------------

        self.attention = MultiHeadAttention(

            num_heads=num_heads,

            key_dim=(
                d_model // num_heads
            ),

            dropout=dropout
        )


        # ----------------------------------------------------
        # Feed-forward network
        # ----------------------------------------------------

        self.ffn = tf.keras.Sequential([

            Dense(
                ff_dim,
                activation="gelu"
            ),

            Dropout(
                dropout
            ),

            Dense(
                d_model
            )

        ])


        # ----------------------------------------------------
        # Normalization
        # ----------------------------------------------------

        self.norm1 = LayerNormalization(
            epsilon=1e-6
        )


        self.norm2 = LayerNormalization(
            epsilon=1e-6
        )


        # ----------------------------------------------------
        # Dropout
        # ----------------------------------------------------

        self.dropout1 = Dropout(
            dropout
        )


        self.dropout2 = Dropout(
            dropout
        )


    def call(
        self,
        inputs,
        training=False
    ):

        # ----------------------------------------------------
        # Self-attention
        # ----------------------------------------------------

        attention_output = self.attention(

            inputs,

            inputs,

            training=training
        )


        attention_output = self.dropout1(

            attention_output,

            training=training
        )


        # Residual connection

        out1 = self.norm1(

            inputs
            +
            attention_output
        )


        # ----------------------------------------------------
        # Feed-forward network
        # ----------------------------------------------------

        ffn_output = self.ffn(

            out1,

            training=training
        )


        ffn_output = self.dropout2(

            ffn_output,

            training=training
        )


        # Residual connection

        return self.norm2(

            out1
            +
            ffn_output
        )


# Notebook cell 545
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    LayerNormalization,
    MultiHeadAttention,
    GlobalAveragePooling1D,
    Add,
    Input
)


# ============================================================
# 05.2.5 -- BUILD TRANSFORMER MODEL
# ============================================================

def build_transformer_model(

    sequence_length,

    n_features,

    d_model=64,

    num_heads=4,

    ff_dim=128,

    num_blocks=2,

    dropout=0.20,

    learning_rate=0.001

):


    # --------------------------------------------------------
    # Input
    # --------------------------------------------------------

    inputs = Input(

        shape=(

            sequence_length,

            n_features
        ),

        name="Transformer_Input"
    )


    # --------------------------------------------------------
    # Project original features to d_model
    # --------------------------------------------------------

    x = Dense(

        d_model,

        name="Feature_Projection"

    )(inputs)


    # --------------------------------------------------------
    # Add temporal positional information
    # --------------------------------------------------------

    x = PositionalEncoding(

        sequence_length,

        d_model,

        name="Positional_Encoding"

    )(x)


    # --------------------------------------------------------
    # Transformer encoder blocks
    # --------------------------------------------------------

    for block_number in range(
        num_blocks
    ):

        x = TransformerEncoderBlock(

            d_model=d_model,

            num_heads=num_heads,

            ff_dim=ff_dim,

            dropout=dropout,

            name=(
                f"Transformer_Encoder_{block_number + 1}"
            )

        )(x)


    # --------------------------------------------------------
    # Aggregate information across the 60-day sequence
    # --------------------------------------------------------

    x = GlobalAveragePooling1D(

        name="Global_Average_Pooling"

    )(x)


    # --------------------------------------------------------
    # Dense prediction head
    # --------------------------------------------------------

    x = Dense(

        32,

        activation="gelu",

        name="Dense_32"

    )(x)


    x = Dropout(

        dropout,

        name="Prediction_Dropout"

    )(x)


    # --------------------------------------------------------
    # Final regression output
    # --------------------------------------------------------

    outputs = Dense(

        1,

        name="SPY_Return_Output"

    )(x)


    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = Model(

        inputs=inputs,

        outputs=outputs,

        name="FinSight_Transformer"
    )


    # --------------------------------------------------------
    # Compile
    # --------------------------------------------------------

    model.compile(

        optimizer=Adam(

            learning_rate=learning_rate
        ),

        loss="mse",

        metrics=[
            "mae"
        ]
    )


    return model


# Notebook cell 546
# ============================================================
# 05.2.6 -- CREATE TRANSFORMER
# ============================================================

tf.keras.backend.clear_session()

np.random.seed(
    SEED
)

tf.random.set_seed(
    SEED
)


transformer_model = build_transformer_model(

    sequence_length=
        TRANSFORMER_SEQUENCE_LENGTH,

    n_features=
        len(TRANSFORMER_FEATURES),

    d_model=
        TRANSFORMER_D_MODEL,

    num_heads=
        TRANSFORMER_NUM_HEADS,

    ff_dim=
        TRANSFORMER_FF_DIM,

    num_blocks=
        TRANSFORMER_NUM_BLOCKS,

    dropout=
        TRANSFORMER_DROPOUT,

    learning_rate=
        TRANSFORMER_LEARNING_RATE
)


print("\n")
print("=" * 80)
print("TRANSFORMER MODEL CREATED")
print("=" * 80)


transformer_model.summary()


# Notebook cell 547
# ============================================================
# 05.2.7 -- TRANSFORMER MODEL CARD
# ============================================================

print("\n")
print("=" * 80)
print("TRANSFORMER MODEL CONFIGURATION")
print("=" * 80)


print(
    "Architecture:",
    "Dense Projection --> Positional Encoding --> "
    "2× Transformer Encoder --> GAP --> Dense(32) --> Output"
)


print(
    "Sequence length:",
    TRANSFORMER_SEQUENCE_LENGTH
)


print(
    "Input features:",
    len(TRANSFORMER_FEATURES)
)


print(
    "d_model:",
    TRANSFORMER_D_MODEL
)


print(
    "Attention heads:",
    TRANSFORMER_NUM_HEADS
)


print(
    "Feed-forward dimension:",
    TRANSFORMER_FF_DIM
)


print(
    "Encoder blocks:",
    TRANSFORMER_NUM_BLOCKS
)


print(
    "Dropout:",
    TRANSFORMER_DROPOUT
)


print(
    "Parameters:",
    transformer_model.count_params()
)


# Notebook cell 548
# ============================================================
# 05.2.8 -- LSTM VS TRANSFORMER PARAMETER COMPARISON
# ============================================================

print("\n")
print("=" * 80)
print("LSTM VS TRANSFORMER MODEL COMPLEXITY")
print("=" * 80)


parameter_comparison = pd.DataFrame({

    "Model": [

        "Final Stacked LSTM",

        "Transformer"
    ],

    "Parameters": [

        repro_final_lstm.count_params(),

        transformer_model.count_params()
    ],

    "Sequence_Length": [

        FINAL_SEQUENCE_LENGTH,

        TRANSFORMER_SEQUENCE_LENGTH
    ],

    "Features": [

        len(FINAL_FEATURES),

        len(TRANSFORMER_FEATURES)
    ]
})


print(

    parameter_comparison
    .to_string(
        index=False
    )
)


# Notebook cell 549
# ============================================================
# 05.2.9 -- ARCHITECTURE VALIDATION
# ============================================================

assert (
    TRANSFORMER_SEQUENCE_LENGTH == 60
)


assert (
    len(TRANSFORMER_FEATURES) == 44
)


assert (
    TRANSFORMER_D_MODEL
    %
    TRANSFORMER_NUM_HEADS
    == 0
)


assert (
    transformer_model.count_params()
    > 0
)


print("\n")
print("=" * 80)
print("TRANSFORMER ARCHITECTURE VALIDATION")
print("=" * 80)


print(
    "Sequence length check: PASSED"
)


print(
    "Feature count check: PASSED"
)


print(
    "Attention dimension check: PASSED"
)


print(
    "Trainable parameter check: PASSED"
)


# Notebook cell 550
# ============================================================
# 05.2.10 -- SECTION CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 05.2 TRANSFORMER ARCHITECTURE COMPLETE")
print("=" * 80)


print("\nARCHITECTURE")


print(
    "Input:",
    f"(60, {len(TRANSFORMER_FEATURES)})"
)


print(
    "Feature projection:",
    TRANSFORMER_D_MODEL
)


print(
    "Attention heads:",
    TRANSFORMER_NUM_HEADS
)


print(
    "Encoder blocks:",
    TRANSFORMER_NUM_BLOCKS
)


print(
    "Feed-forward dimension:",
    TRANSFORMER_FF_DIM
)


print(
    "Dropout:",
    TRANSFORMER_DROPOUT
)


print(
    "Parameters:",
    transformer_model.count_params()
)


print("\nVALIDATION")


print(
    "Architecture validation: PASSED"
)


print("\n")


print("=" * 80)
print("05.2 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 05.3 -- TRANSFORMER BASELINE TRAINING"
)


# Notebook cell 551
# ============================================================
# FinSight -- 05.3
# TRANSFORMER BASELINE TRAINING
# ============================================================

print("=" * 80)
print("05.3 -- TRAINING BASELINE TRANSFORMER")
print("=" * 80)


# ============================================================
# 05.3.1 -- CALLBACKS
# ============================================================

transformer_early_stopping = EarlyStopping(

    monitor="val_loss",

    patience=TRANSFORMER_PATIENCE,

    restore_best_weights=True,

    verbose=1
)


transformer_reduce_lr = ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=TRANSFORMER_LR_PATIENCE,

    min_lr=1e-6,

    verbose=1
)


print("\nCALLBACK CONFIGURATION")

print(
    "Early stopping patience:",
    TRANSFORMER_PATIENCE
)

print(
    "Learning-rate patience:",
    TRANSFORMER_LR_PATIENCE
)

print(
    "LR reduction factor:",
    0.5
)

print(
    "Minimum learning rate:",
    1e-6
)


# Notebook cell 552
# ============================================================
# 05.3.2 -- TRAIN TRANSFORMER
# ============================================================

print("\n")
print("=" * 80)
print("TRAINING BASELINE TRANSFORMER")
print("=" * 80)


transformer_history = transformer_model.fit(

    transformer_X_train,

    transformer_y_train,

    validation_data=(

        transformer_X_validation,

        transformer_y_validation

    ),

    epochs=TRANSFORMER_MAX_EPOCHS,

    batch_size=TRANSFORMER_BATCH_SIZE,

    callbacks=[

        transformer_early_stopping,

        transformer_reduce_lr

    ],

    verbose=1,

    shuffle=False
)


# Notebook cell 553
# ============================================================
# 05.3.3 -- TRAINING HISTORY
# ============================================================

transformer_history_df = pd.DataFrame(
    transformer_history.history
)


transformer_history_df.index = (
    transformer_history_df.index + 1
)


transformer_history_df.index.name = "Epoch"


print("\n")
print("=" * 80)
print("TRANSFORMER TRAINING HISTORY")
print("=" * 80)


print(
    transformer_history_df.to_string()
)


# Notebook cell 554
# ============================================================
# 05.3.4 -- BEST EPOCH
# ============================================================

transformer_best_epoch = (

    transformer_history_df[
        "val_loss"
    ].idxmin()
)


transformer_best_val_loss = (

    transformer_history_df.loc[
        transformer_best_epoch,
        "val_loss"
    ]
)


transformer_best_val_mae = (

    transformer_history_df.loc[
        transformer_best_epoch,
        "val_mae"
    ]
)


transformer_best_train_loss = (

    transformer_history_df.loc[
        transformer_best_epoch,
        "loss"
    ]
)


transformer_epochs_trained = (

    len(transformer_history_df)
)


print("\n")
print("=" * 80)
print("TRANSFORMER TRAINING SUMMARY")
print("=" * 80)


print(
    "Best epoch:",
    transformer_best_epoch
)


print(
    "Best training loss:",
    transformer_best_train_loss
)


print(
    "Best validation loss:",
    transformer_best_val_loss
)


print(
    "Best validation MAE:",
    transformer_best_val_mae
)


print(
    "Epochs actually trained:",
    transformer_epochs_trained
)


# Notebook cell 555
# ============================================================
# 05.3.5 -- OVERFITTING DIAGNOSTIC
# ============================================================

transformer_final_train_loss = (

    transformer_history_df[
        "loss"
    ].iloc[-1]
)


transformer_final_val_loss = (

    transformer_history_df[
        "val_loss"
    ].iloc[-1]
)


transformer_best_val_train_ratio = (

    transformer_best_val_loss
    /
    transformer_best_train_loss
)


transformer_final_val_train_ratio = (

    transformer_final_val_loss
    /
    transformer_final_train_loss
)


print("\n")
print("=" * 80)
print("TRANSFORMER OVERFITTING DIAGNOSTIC")
print("=" * 80)


print(
    "Best validation loss:",
    transformer_best_val_loss
)


print(
    "Best training loss:",
    transformer_best_train_loss
)


print(
    "Best validation/training ratio:",
    transformer_best_val_train_ratio
)


print(
    "Final training loss:",
    transformer_final_train_loss
)


print(
    "Final validation loss:",
    transformer_final_val_loss
)


print(
    "Final validation/training ratio:",
    transformer_final_val_train_ratio
)


# Notebook cell 556
# ============================================================
# 05.3.6 -- SAVE TRANSFORMER TRAINING HISTORY
# ============================================================

TRANSFORMER_HISTORY_FILE = (
    "transformer_baseline_training_history.csv"
)


transformer_history_df.to_csv(
    TRANSFORMER_HISTORY_FILE
)


print("\n")
print(
    "Training history saved:",
    TRANSFORMER_HISTORY_FILE
)


# Notebook cell 557
# ============================================================
# 05.3.7 -- TRANSFORMER TRAINING CURVES
# ============================================================

import matplotlib.pyplot as plt


plt.figure(
    figsize=(10, 5)
)

plt.plot(

    transformer_history_df.index,

    transformer_history_df["loss"],

    label="Training Loss"
)


plt.plot(

    transformer_history_df.index,

    transformer_history_df["val_loss"],

    label="Validation Loss"
)


plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "MSE Loss"
)

plt.title(
    "Transformer Training vs Validation Loss"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.show()


# Notebook cell 558
# ============================================================
# 05.3.8 -- MAE CURVE
# ============================================================

plt.figure(
    figsize=(10, 5)
)

plt.plot(

    transformer_history_df.index,

    transformer_history_df["mae"],

    label="Training MAE"
)


plt.plot(

    transformer_history_df.index,

    transformer_history_df["val_mae"],

    label="Validation MAE"
)


plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "MAE"
)

plt.title(
    "Transformer Training vs Validation MAE"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.show()


# Notebook cell 559
# ============================================================
# 05.3.9 -- SECTION CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 05.3 TRANSFORMER BASELINE TRAINING COMPLETE")
print("=" * 80)


print("\nMODEL")

print(
    "Architecture: Transformer Encoder"
)

print(
    "Sequence length:",
    TRANSFORMER_SEQUENCE_LENGTH
)

print(
    "Features:",
    len(TRANSFORMER_FEATURES)
)

print(
    "Parameters:",
    transformer_model.count_params()
)


print("\nTRAINING")

print(
    "Maximum epochs:",
    TRANSFORMER_MAX_EPOCHS
)

print(
    "Actual epochs:",
    transformer_epochs_trained
)

print(
    "Best epoch:",
    transformer_best_epoch
)


print("\nBEST VALIDATION PERFORMANCE")

print(
    "Training loss:",
    transformer_best_train_loss
)

print(
    "Validation loss:",
    transformer_best_val_loss
)

print(
    "Validation MAE:",
    transformer_best_val_mae
)


print("\nVALIDATION")

print(
    "Best weights restored:",
    True
)

print(
    "Test data used during training:",
    False
)


print("\n")


print("=" * 80)
print("05.3 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 05.4 -- TRANSFORMER TEST PERFORMANCE"
)


# Notebook cell 560
# ============================================================
# FinSight -- 05.4
# TRANSFORMER OUT-OF-SAMPLE TEST PERFORMANCE
# ============================================================

print("=" * 80)
print("05.4 -- TRANSFORMER TEST PERFORMANCE")
print("=" * 80)


# ============================================================
# 05.4.1 -- IMPORT METRICS
# ============================================================

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 05.4.2 -- GENERATE TEST PREDICTIONS
# ============================================================

transformer_test_predictions_scaled = (

    transformer_model.predict(

        transformer_X_test,

        verbose=0
    )
    .reshape(-1)
)


print(
    "Scaled predictions generated:",
    len(transformer_test_predictions_scaled)
)


# ============================================================
# 05.4.3 -- CONVERT BACK TO RETURN SCALE
# ============================================================

transformer_test_predictions = (

    transformer_target_scaler
    .inverse_transform(

        transformer_test_predictions_scaled
        .reshape(-1, 1)

    )
    .reshape(-1)
)


transformer_test_actual = (

    transformer_target_scaler
    .inverse_transform(

        transformer_y_test
        .reshape(-1, 1)

    )
    .reshape(-1)
)


print(
    "Predictions converted to return scale."
)


# ============================================================
# 05.4.4 -- BASIC VALIDATION
# ============================================================

assert len(
    transformer_test_predictions
) == len(
    transformer_test_actual
)


assert np.isfinite(
    transformer_test_predictions
).all()


assert np.isfinite(
    transformer_test_actual
).all()


print(
    "Prediction validation: PASSED"
)


# Notebook cell 561
# ============================================================
# 05.4.5 -- TRANSFORMER PERFORMANCE METRICS
# ============================================================

transformer_mae = (

    mean_absolute_error(

        transformer_test_actual,

        transformer_test_predictions
    )
)


transformer_rmse = np.sqrt(

    mean_squared_error(

        transformer_test_actual,

        transformer_test_predictions
    )
)


transformer_r2 = (

    r2_score(

        transformer_test_actual,

        transformer_test_predictions
    )
)


# ------------------------------------------------------------
# Correlation
# ------------------------------------------------------------

if (

    np.std(transformer_test_actual) > 0
    and
    np.std(transformer_test_predictions) > 0

):

    transformer_correlation = (

        np.corrcoef(

            transformer_test_actual,

            transformer_test_predictions

        )[0, 1]
    )

else:

    transformer_correlation = np.nan


# ------------------------------------------------------------
# Directional accuracy
# ------------------------------------------------------------

actual_direction = (

    np.sign(
        transformer_test_actual
    )
)


predicted_direction = (

    np.sign(
        transformer_test_predictions
    )
)


transformer_directional_accuracy = np.mean(

    actual_direction
    ==
    predicted_direction
)


# ------------------------------------------------------------
# Prediction variability
# ------------------------------------------------------------

transformer_actual_std = (

    np.std(
        transformer_test_actual
    )
)


transformer_predicted_std = (

    np.std(
        transformer_test_predictions
    )
)


transformer_prediction_std_ratio = (

    transformer_predicted_std
    /
    transformer_actual_std
)


print("\n")
print("=" * 80)
print("TRANSFORMER TEST PERFORMANCE")
print("=" * 80)


print(
    f"MAE: {transformer_mae:.8f}"
)


print(
    f"RMSE: {transformer_rmse:.8f}"
)


print(
    f"R²: {transformer_r2:.8f}"
)


print(
    f"Correlation: {transformer_correlation:.8f}"
)


print(
    f"Directional Accuracy: "
    f"{transformer_directional_accuracy:.2%}"
)


print(
    f"Actual return std: "
    f"{transformer_actual_std:.8f}"
)


print(
    f"Predicted return std: "
    f"{transformer_predicted_std:.8f}"
)


print(
    f"Prediction Std Ratio: "
    f"{transformer_prediction_std_ratio:.6f}"
)


# Notebook cell 562
# ============================================================
# 05.4.6 -- ZERO-RETURN BENCHMARK
# ============================================================

transformer_zero_return_predictions = np.zeros_like(

    transformer_test_actual
)


transformer_zero_mae = (

    mean_absolute_error(

        transformer_test_actual,

        transformer_zero_return_predictions
    )
)


transformer_zero_rmse = np.sqrt(

    mean_squared_error(

        transformer_test_actual,

        transformer_zero_return_predictions
    )
)


transformer_zero_r2 = (

    r2_score(

        transformer_test_actual,

        transformer_zero_return_predictions
    )
)


print("\n")
print("=" * 80)
print("ZERO-RETURN BENCHMARK")
print("=" * 80)


print(
    f"MAE: {transformer_zero_mae:.8f}"
)


print(
    f"RMSE: {transformer_zero_rmse:.8f}"
)


print(
    f"R²: {transformer_zero_r2:.8f}"
)


# Notebook cell 563
# ============================================================
# 05.4.7 -- BENCHMARK IMPROVEMENT
# ============================================================

transformer_mae_improvement_pct = (

    (
        transformer_zero_mae
        -
        transformer_mae
    )
    /
    transformer_zero_mae
    *
    100
)


transformer_rmse_improvement_pct = (

    (
        transformer_zero_rmse
        -
        transformer_rmse
    )
    /
    transformer_zero_rmse
    *
    100
)


print("\n")
print("=" * 80)
print("TRANSFORMER VS ZERO-RETURN BENCHMARK")
print("=" * 80)


print(
    f"MAE improvement: "
    f"{transformer_mae_improvement_pct:.4f}%"
)


print(
    f"RMSE improvement: "
    f"{transformer_rmse_improvement_pct:.4f}%"
)


if transformer_mae_improvement_pct > 0:

    print(
        "MAE conclusion: "
        "Transformer improves over zero-return."
    )

else:

    print(
        "MAE conclusion: "
        "Transformer does NOT improve over zero-return."
    )


if transformer_rmse_improvement_pct > 0:

    print(
        "RMSE conclusion: "
        "Transformer improves over zero-return."
    )

else:

    print(
        "RMSE conclusion: "
        "Transformer does NOT improve over zero-return."
    )


# Notebook cell 564
# ============================================================
# 05.4.8 -- PREDICTION DISTRIBUTION DIAGNOSTIC
# ============================================================

transformer_prediction_mean = (

    np.mean(
        transformer_test_predictions
    )
)


transformer_actual_mean = (

    np.mean(
        transformer_test_actual
    )
)


transformer_mean_error = (

    transformer_prediction_mean
    -
    transformer_actual_mean
)


transformer_error = (

    transformer_test_actual
    -
    transformer_test_predictions
)


transformer_error_std = (

    np.std(
        transformer_error
    )
)


print("\n")
print("=" * 80)
print("TRANSFORMER PREDICTION DISTRIBUTION DIAGNOSTIC")
print("=" * 80)


print(
    f"Actual mean: "
    f"{transformer_actual_mean:.8f}"
)


print(
    f"Predicted mean: "
    f"{transformer_prediction_mean:.8f}"
)


print(
    f"Actual standard deviation: "
    f"{transformer_actual_std:.8f}"
)


print(
    f"Predicted standard deviation: "
    f"{transformer_predicted_std:.8f}"
)


print(
    f"Prediction / actual std ratio: "
    f"{transformer_prediction_std_ratio:.6f}"
)


print(
    f"Mean error: "
    f"{transformer_mean_error:.8f}"
)


print(
    f"Residual standard deviation: "
    f"{transformer_error_std:.8f}"
)


# Notebook cell 565
# ============================================================
# 05.4.9 -- SAVE TRANSFORMER TEST PREDICTIONS
# ============================================================

transformer_test_predictions_df = pd.DataFrame({

    "Date":
        transformer_test_dates,

    "Actual_Return":
        transformer_test_actual,

    "Transformer_Predicted_Return":
        transformer_test_predictions,

    "Error":
        transformer_test_actual
        -
        transformer_test_predictions,

    "Absolute_Error":
        np.abs(
            transformer_test_actual
            -
            transformer_test_predictions
        ),

    "Squared_Error":
        (
            transformer_test_actual
            -
            transformer_test_predictions
        ) ** 2,

    "Actual_Direction":
        np.sign(
            transformer_test_actual
        ),

    "Predicted_Direction":
        np.sign(
            transformer_test_predictions
        )
})


TRANSFORMER_PREDICTIONS_FILE = (

    "transformer_test_predictions.csv"
)


transformer_test_predictions_df.to_csv(

    TRANSFORMER_PREDICTIONS_FILE,

    index=False
)


print("\n")
print(
    "Saved:",
    TRANSFORMER_PREDICTIONS_FILE
)


# Notebook cell 566
# ============================================================
# 05.4.10 -- SAVE TRANSFORMER PERFORMANCE
# ============================================================

transformer_performance_df = pd.DataFrame({

    "Model": [
        "Transformer"
    ],

    "Sequence_Length": [
        TRANSFORMER_SEQUENCE_LENGTH
    ],

    "Features": [
        len(TRANSFORMER_FEATURES)
    ],

    "Parameters": [
        transformer_model.count_params()
    ],

    "MAE": [
        transformer_mae
    ],

    "RMSE": [
        transformer_rmse
    ],

    "R2": [
        transformer_r2
    ],

    "Correlation": [
        transformer_correlation
    ],

    "Directional_Accuracy": [
        transformer_directional_accuracy
    ],

    "Actual_Std": [
        transformer_actual_std
    ],

    "Predicted_Std": [
        transformer_predicted_std
    ],

    "Prediction_Std_Ratio": [
        transformer_prediction_std_ratio
    ],

    "MAE_Improvement_Pct": [
        transformer_mae_improvement_pct
    ],

    "RMSE_Improvement_Pct": [
        transformer_rmse_improvement_pct
    ],

    "Best_Epoch": [
        transformer_best_epoch
    ],

    "Best_Validation_Loss": [
        transformer_best_val_loss
    ],

    "Best_Validation_MAE": [
        transformer_best_val_mae
    ]
})


TRANSFORMER_PERFORMANCE_FILE = (

    "transformer_test_performance.csv"
)


transformer_performance_df.to_csv(

    TRANSFORMER_PERFORMANCE_FILE,

    index=False
)


print(
    "Saved:",
    TRANSFORMER_PERFORMANCE_FILE
)


# Notebook cell 567
# ============================================================
# 05.4.11 -- SECTION CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 05.4 TRANSFORMER TEST EVALUATION COMPLETE")
print("=" * 80)


print("\nMODEL")

print(
    "Architecture: Transformer Encoder"
)

print(
    "Sequence length:",
    TRANSFORMER_SEQUENCE_LENGTH
)

print(
    "Features:",
    len(TRANSFORMER_FEATURES)
)

print(
    "Parameters:",
    transformer_model.count_params()
)


print("\nOUT-OF-SAMPLE TEST")

print(
    f"MAE: {transformer_mae:.8f}"
)

print(
    f"RMSE: {transformer_rmse:.8f}"
)

print(
    f"R²: {transformer_r2:.8f}"
)

print(
    f"Correlation: {transformer_correlation:.8f}"
)

print(
    f"Directional Accuracy: "
    f"{transformer_directional_accuracy:.2%}"
)

print(
    f"Prediction Std Ratio: "
    f"{transformer_prediction_std_ratio:.6f}"
)


print("\nZERO-RETURN BENCHMARK")

print(
    f"MAE: {transformer_zero_mae:.8f}"
)

print(
    f"RMSE: {transformer_zero_rmse:.8f}"
)

print(
    f"MAE improvement: "
    f"{transformer_mae_improvement_pct:.4f}%"
)

print(
    f"RMSE improvement: "
    f"{transformer_rmse_improvement_pct:.4f}%"
)


print("\nFILES")

print(
    TRANSFORMER_PREDICTIONS_FILE
)

print(
    TRANSFORMER_PERFORMANCE_FILE
)

print(
    TRANSFORMER_HISTORY_FILE
)


print("\n")


print("=" * 80)
print("05.4 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 05.5 -- TRANSFORMER DIAGNOSTICS"
)


# Notebook cell 568
# ============================================================
# FinSight -- 05.5.1
# TRANSFORMER RESIDUAL DIAGNOSTICS
# ============================================================

print("=" * 80)
print("05.5.1 -- TRANSFORMER RESIDUAL DIAGNOSTICS")
print("=" * 80)


transformer_residuals = (
    transformer_test_actual
    -
    transformer_test_predictions
)


transformer_abs_errors = np.abs(
    transformer_residuals
)


transformer_squared_errors = (
    transformer_residuals ** 2
)


print("\nRESIDUAL STATISTICS")

print(
    f"Residual mean: "
    f"{np.mean(transformer_residuals):.8f}"
)

print(
    f"Residual std: "
    f"{np.std(transformer_residuals):.8f}"
)

print(
    f"Residual skewness: "
    f"{pd.Series(transformer_residuals).skew():.8f}"
)

print(
    f"Residual excess kurtosis: "
    f"{pd.Series(transformer_residuals).kurtosis():.8f}"
)


print("\nERROR DISTRIBUTION")

print(
    f"MAE: "
    f"{np.mean(transformer_abs_errors):.8f}"
)

print(
    f"RMSE: "
    f"{np.sqrt(np.mean(transformer_squared_errors)):.8f}"
)

print(
    f"Minimum error: "
    f"{np.min(transformer_residuals):.8f}"
)

print(
    f"Maximum error: "
    f"{np.max(transformer_residuals):.8f}"
)


# Notebook cell 569
# ============================================================
# 05.5.2 -- PREDICTION SHRINKAGE DIAGNOSTIC
# ============================================================

print("\n")
print("=" * 80)
print("TRANSFORMER PREDICTION SHRINKAGE DIAGNOSTIC")
print("=" * 80)


transformer_actual_mean = np.mean(
    transformer_test_actual
)

transformer_predicted_mean = np.mean(
    transformer_test_predictions
)

transformer_actual_std = np.std(
    transformer_test_actual
)

transformer_predicted_std = np.std(
    transformer_test_predictions
)

transformer_std_ratio = (

    transformer_predicted_std
    /
    transformer_actual_std
)


print(
    f"Actual mean: "
    f"{transformer_actual_mean:.8f}"
)

print(
    f"Predicted mean: "
    f"{transformer_predicted_mean:.8f}"
)

print(
    f"Actual std: "
    f"{transformer_actual_std:.8f}"
)

print(
    f"Predicted std: "
    f"{transformer_predicted_std:.8f}"
)

print(
    f"Prediction/actual std ratio: "
    f"{transformer_std_ratio:.6f}"
)


if transformer_std_ratio < 0.25:

    print(
        "\nWARNING:"
        "\nTransformer exhibits strong prediction "
        "volatility shrinkage."
    )

elif transformer_std_ratio < 0.50:

    print(
        "\nWARNING:"
        "\nTransformer exhibits moderate prediction "
        "volatility shrinkage."
    )

else:

    print(
        "\nPrediction variability is relatively preserved."
    )


# Notebook cell 570
# ============================================================
# 05.5.3 -- PREDICTION RANGE DIAGNOSTIC
# ============================================================

print("\n")
print("=" * 80)
print("TRANSFORMER PREDICTION RANGE")
print("=" * 80)


print(
    f"Actual minimum: "
    f"{np.min(transformer_test_actual):.8f}"
)

print(
    f"Actual maximum: "
    f"{np.max(transformer_test_actual):.8f}"
)

print(
    f"Predicted minimum: "
    f"{np.min(transformer_test_predictions):.8f}"
)

print(
    f"Predicted maximum: "
    f"{np.max(transformer_test_predictions):.8f}"
)


print("\nPREDICTION QUANTILES")

print(
    pd.Series(
        transformer_test_predictions
    ).quantile(
        [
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


# Notebook cell 571
# ============================================================
# 05.5.4 -- TRANSFORMER ERROR DISTRIBUTION
# ============================================================

transformer_error_distribution = (

    pd.DataFrame({

        "Error":
            transformer_residuals,

        "Absolute_Error":
            transformer_abs_errors,

        "Squared_Error":
            transformer_squared_errors

    })
    .describe()
)


print("\n")
print("=" * 80)
print("TRANSFORMER ERROR DISTRIBUTION")
print("=" * 80)


print(
    transformer_error_distribution
    .to_string()
)


transformer_error_distribution.to_csv(
    "transformer_error_distribution.csv"
)


print(
    "\nSaved: transformer_error_distribution.csv"
)


# Notebook cell 572
# ============================================================
# 05.5.5 -- DIRECTIONAL DIAGNOSTICS
# ============================================================

transformer_actual_direction = np.sign(
    transformer_test_actual
)

transformer_predicted_direction = np.sign(
    transformer_test_predictions
)


directional_table = pd.crosstab(

    transformer_actual_direction,

    transformer_predicted_direction,

    rownames=["Actual"],

    colnames=["Predicted"]
)


print("\n")
print("=" * 80)
print("TRANSFORMER DIRECTIONAL CONFUSION TABLE")
print("=" * 80)


print(
    directional_table
)


print("\n")

print(
    f"Directional accuracy: "
    f"{transformer_directional_accuracy:.2%}"
)

print(
    "Random directional benchmark: 50.00%"
)


# Notebook cell 573
# ============================================================
# 05.5.6 -- VIX REGIME ANALYSIS
# ============================================================

print("\n")
print("=" * 80)
print("TRANSFORMER PERFORMANCE BY VIX REGIME")
print("=" * 80)


# ------------------------------------------------------------
# Training-only VIX thresholds
# ------------------------------------------------------------

vix_training = train_df["VIX"].dropna()


vix_low_threshold = (
    vix_training.quantile(1 / 3)
)


vix_high_threshold = (
    vix_training.quantile(2 / 3)
)


print(
    f"Low VIX threshold: "
    f"{vix_low_threshold:.4f}"
)

print(
    f"High VIX threshold: "
    f"{vix_high_threshold:.4f}"
)


# ------------------------------------------------------------
# Align VIX with Transformer test predictions
# ------------------------------------------------------------

transformer_test_vix = (

    test_df.loc[
        transformer_test_dates,
        "VIX"
    ]
)


def classify_vix_regime(vix):

    if vix <= vix_low_threshold:

        return "Low VIX"

    elif vix >= vix_high_threshold:

        return "High VIX"

    else:

        return "Medium VIX"


transformer_vix_regimes = (

    transformer_test_vix
    .apply(
        classify_vix_regime
    )
)


# ------------------------------------------------------------
# Build diagnostic dataframe
# ------------------------------------------------------------

transformer_regime_df = pd.DataFrame({

    "Date":
        transformer_test_dates,

    "Actual":
        transformer_test_actual,

    "Predicted":
        transformer_test_predictions,

    "Error":
        transformer_residuals,

    "Absolute_Error":
        transformer_abs_errors,

    "VIX":
        transformer_test_vix.values,

    "VIX_Regime":
        transformer_vix_regimes.values
})


# ------------------------------------------------------------
# Aggregate
# ------------------------------------------------------------

transformer_vix_results = []


for regime in [
    "Low VIX",
    "Medium VIX",
    "High VIX"
]:

    subset = transformer_regime_df[
        transformer_regime_df[
            "VIX_Regime"
        ]
        ==
        regime
    ]


    if len(subset) == 0:

        continue


    regime_mae = mean_absolute_error(

        subset["Actual"],

        subset["Predicted"]
    )


    regime_rmse = np.sqrt(

        mean_squared_error(

            subset["Actual"],

            subset["Predicted"]
        )
    )


    regime_direction = np.mean(

        np.sign(
            subset["Actual"]
        )
        ==
        np.sign(
            subset["Predicted"]
        )
    )


    transformer_vix_results.append({

        "VIX_Regime":
            regime,

        "Observations":
            len(subset),

        "MAE":
            regime_mae,

        "RMSE":
            regime_rmse,

        "Directional_Accuracy":
            regime_direction,

        "Average_VIX":
            subset["VIX"].mean()
    })


transformer_vix_results_df = pd.DataFrame(
    transformer_vix_results
)


print("\n")

print(
    transformer_vix_results_df
    .to_string(
        index=False
    )
)


transformer_vix_results_df.to_csv(

    "transformer_vix_regime_performance.csv",

    index=False
)


print(
    "\nSaved: "
    "transformer_vix_regime_performance.csv"
)


# Notebook cell 574
# ============================================================
# 05.5.7 -- ACTUAL VS PREDICTED RETURNS
# ============================================================

plt.figure(
    figsize=(14, 6)
)


plt.plot(

    transformer_test_dates,

    transformer_test_actual,

    label="Actual SPY Return",

    linewidth=1
)


plt.plot(

    transformer_test_dates,

    transformer_test_predictions,

    label="Transformer Prediction",

    linewidth=1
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
    "SPY Return"
)

plt.title(
    "Transformer -- Actual vs Predicted SPY Returns"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.show()


# Notebook cell 575
# ============================================================
# 05.5.8 -- ACTUAL VS PREDICTED SCATTER
# ============================================================

plt.figure(
    figsize=(7, 7)
)


plt.scatter(

    transformer_test_actual,

    transformer_test_predictions,

    alpha=0.5
)


min_value = min(

    transformer_test_actual.min(),

    transformer_test_predictions.min()
)


max_value = max(

    transformer_test_actual.max(),

    transformer_test_predictions.max()
)


plt.plot(

    [min_value, max_value],

    [min_value, max_value],

    linestyle="--"
)


plt.xlabel(
    "Actual SPY Return"
)

plt.ylabel(
    "Transformer Predicted Return"
)

plt.title(
    "Transformer -- Actual vs Predicted Returns"
)

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.show()


# Notebook cell 576
# ============================================================
# 05.5.9 -- RESIDUALS OVER TIME
# ============================================================

plt.figure(
    figsize=(14, 5)
)


plt.plot(

    transformer_test_dates,

    transformer_residuals,

    linewidth=1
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
    "Residual"
)

plt.title(
    "Transformer -- Residuals Over Time"
)

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.show()


# Notebook cell 577
# ============================================================
# 05.5.10 -- LSTM VS TRANSFORMER
# ============================================================

print("\n")
print("=" * 80)
print("FINAL LSTM VS TRANSFORMER COMPARISON")
print("=" * 80)


lstm_transformer_comparison = pd.DataFrame({

    "Model": [

        "Zero Return",

        "Final Stacked LSTM",

        "Transformer"
    ],

    "MAE": [

        transformer_zero_mae,

        0.00671100,

        transformer_mae
    ],

    "RMSE": [

        transformer_zero_rmse,

        0.01019032,

        transformer_rmse
    ],

    "R2": [

        transformer_zero_r2,

        -0.00074083,

        transformer_r2
    ],

    "Correlation": [

        np.nan,

        0.03043406,

        transformer_correlation
    ],

    "Directional_Accuracy": [

        np.nan,

        0.5616,

        transformer_directional_accuracy
    ],

    "Prediction_Std_Ratio": [

        np.nan,

        0.049677,

        transformer_prediction_std_ratio
    ]
})


print(
    lstm_transformer_comparison
    .to_string(
        index=False
    )
)


lstm_transformer_comparison.to_csv(

    "lstm_vs_transformer_comparison.csv",

    index=False
)


print(
    "\nSaved: lstm_vs_transformer_comparison.csv"
)


# Notebook cell 578
# ============================================================
# 05.5.11 -- AUTOMATIC INTERPRETATION
# ============================================================

print("\n")
print("=" * 80)
print("TRANSFORMER DIAGNOSTIC INTERPRETATION")
print("=" * 80)


if transformer_mae < transformer_zero_mae:

    print(
        "1. MAE:"
        " Transformer beats the zero-return benchmark."
    )

else:

    print(
        "1. MAE:"
        " Transformer does not beat zero-return."
    )


if transformer_rmse < transformer_zero_rmse:

    print(
        "2. RMSE:"
        " Transformer beats the zero-return benchmark."
    )

else:

    print(
        "2. RMSE:"
        " Transformer does not beat zero-return."
    )


if transformer_r2 > 0:

    print(
        "3. R²:"
        " Transformer explains positive out-of-sample variance."
    )

else:

    print(
        "3. R²:"
        " Transformer has negative out-of-sample explanatory power."
    )


if transformer_correlation > 0:

    print(
        "4. Correlation:"
        " Positive but weak relationship between predictions "
        "and actual returns."
    )

else:

    print(
        "4. Correlation:"
        " No useful positive relationship detected."
    )


if transformer_prediction_std_ratio < 0.25:

    print(
        "5. Prediction variance:"
        " SEVERE prediction-volatility shrinkage."
    )

elif transformer_prediction_std_ratio < 0.50:

    print(
        "5. Prediction variance:"
        " Moderate prediction-volatility shrinkage."
    )

else:

    print(
        "5. Prediction variance:"
        " Prediction variability is relatively preserved."
    )


if transformer_directional_accuracy > 0.50:

    print(
        "6. Direction:"
        " Directional accuracy is above the 50% random benchmark."
    )

else:

    print(
        "6. Direction:"
        " Directional accuracy is not above the random benchmark."
    )


# Notebook cell 579
# ============================================================
# 05.5.12 -- SECTION CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 05.5 TRANSFORMER DIAGNOSTICS COMPLETE")
print("=" * 80)


print("\nTRANSFORMER")

print(
    f"MAE: {transformer_mae:.8f}"
)

print(
    f"RMSE: {transformer_rmse:.8f}"
)

print(
    f"R²: {transformer_r2:.8f}"
)

print(
    f"Correlation: {transformer_correlation:.8f}"
)

print(
    f"Directional Accuracy: "
    f"{transformer_directional_accuracy:.2%}"
)

print(
    f"Prediction Std Ratio: "
    f"{transformer_prediction_std_ratio:.6f}"
)


print("\nBENCHMARK")

print(
    f"Zero-return MAE: "
    f"{transformer_zero_mae:.8f}"
)

print(
    f"Zero-return RMSE: "
    f"{transformer_zero_rmse:.8f}"
)


print("\nSAVED FILES")

print(
    "transformer_test_predictions.csv"
)

print(
    "transformer_test_performance.csv"
)

print(
    "transformer_baseline_training_history.csv"
)

print(
    "transformer_error_distribution.csv"
)

print(
    "transformer_vix_regime_performance.csv"
)

print(
    "lstm_vs_transformer_comparison.csv"
)


print("\n")


print("=" * 80)
print("05.5 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 05.6 -- TRANSFORMER ARCHITECTURE/REGULARIZATION EXPERIMENT"
)


# Notebook cell 580
# ============================================================
# FinSight -- 05.6
# TRANSFORMER ARCHITECTURE EXPERIMENT
# ============================================================

print("=" * 80)
print("05.6 -- TRANSFORMER ARCHITECTURE EXPERIMENT")
print("=" * 80)


# ============================================================
# 05.6.1 -- EXPERIMENT CONFIGURATION
# ============================================================

TRANSFORMER_EXPERIMENT_CONFIGS = {

    "baseline": {
        "projection_dim": 64,
        "num_heads": 4,
        "num_blocks": 2,
        "ff_dim": 128,
        "dropout": 0.20
    },

    "small": {
        "projection_dim": 32,
        "num_heads": 2,
        "num_blocks": 1,
        "ff_dim": 64,
        "dropout": 0.20
    },

    "regularized": {
        "projection_dim": 64,
        "num_heads": 4,
        "num_blocks": 2,
        "ff_dim": 128,
        "dropout": 0.35
    }
}


print("\nEXPERIMENT CONFIGURATIONS")

for name, config in TRANSFORMER_EXPERIMENT_CONFIGS.items():

    print("\n", name)

    for key, value in config.items():

        print(
            f"  {key}: {value}"
        )


# Notebook cell 581
# ============================================================
# 05.6.2 -- TRANSFORMER MODEL BUILDER
# ============================================================

def build_transformer_experiment(
    sequence_length,
    n_features,
    projection_dim,
    num_heads,
    num_blocks,
    ff_dim,
    dropout
):

    inputs = Input(
        shape=(
            sequence_length,
            n_features
        )
    )


    # --------------------------------------------------------
    # Feature projection
    # --------------------------------------------------------

    x = Dense(
        projection_dim
    )(inputs)


    # --------------------------------------------------------
    # Transformer encoder blocks
    # --------------------------------------------------------

    for _ in range(num_blocks):

        # Pre-attention normalization
        attention_input = LayerNormalization()(
            x
        )


        attention_output = MultiHeadAttention(

            num_heads=num_heads,

            key_dim=projection_dim // num_heads,

            dropout=dropout

        )(
            attention_input,

            attention_input
        )


        attention_output = Dropout(
            dropout
        )(
            attention_output
        )


        x = Add()(
            [
                x,
                attention_output
            ]
        )


        # ----------------------------------------------------
        # Feed-forward network
        # ----------------------------------------------------

        ffn_input = LayerNormalization()(
            x
        )


        ffn_output = Dense(
            ff_dim,
            activation="relu"
        )(
            ffn_input
        )


        ffn_output = Dropout(
            dropout
        )(
            ffn_output
        )


        ffn_output = Dense(
            projection_dim
        )(
            ffn_output
        )


        ffn_output = Dropout(
            dropout
        )(
            ffn_output
        )


        x = Add()(
            [
                x,
                ffn_output
            ]
        )


    # --------------------------------------------------------
    # Final representation
    # --------------------------------------------------------

    x = GlobalAveragePooling1D()(
        x
    )


    x = Dense(
        32,
        activation="relu"
    )(
        x
    )


    x = Dropout(
        dropout
    )(
        x
    )


    outputs = Dense(
        1
    )(
        x
    )


    model = Model(
        inputs=inputs,
        outputs=outputs
    )


    model.compile(

        optimizer=Adam(
            learning_rate=1e-3
        ),

        loss="mse",

        metrics=["mae"]
    )


    return model


# Notebook cell 582
# ============================================================
# 05.6.3 -- RUN TRANSFORMER EXPERIMENTS
# ============================================================

transformer_experiment_results = []

transformer_experiment_histories = {}

transformer_experiment_models = {}


for experiment_name, config in TRANSFORMER_EXPERIMENT_CONFIGS.items():

    print("\n")
    print("=" * 80)

    print(
        f"RUNNING TRANSFORMER EXPERIMENT: "
        f"{experiment_name.upper()}"
    )

    print("=" * 80)


    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    experiment_model = build_transformer_experiment(

        sequence_length=
            TRANSFORMER_SEQUENCE_LENGTH,

        n_features=
            len(TRANSFORMER_FEATURES),

        projection_dim=
            config["projection_dim"],

        num_heads=
            config["num_heads"],

        num_blocks=
            config["num_blocks"],

        ff_dim=
            config["ff_dim"],

        dropout=
            config["dropout"]
    )


    parameter_count = (
        experiment_model.count_params()
    )


    print(
        "\nParameters:",
        parameter_count
    )


    # --------------------------------------------------------
    # Callbacks
    # --------------------------------------------------------

    experiment_early_stopping = EarlyStopping(

        monitor="val_loss",

        patience=10,

        restore_best_weights=True,

        verbose=1
    )


    experiment_reduce_lr = ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=5,

        min_lr=1e-6,

        verbose=1
    )


    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    experiment_history = experiment_model.fit(

        transformer_X_train,

        transformer_y_train,

        validation_data=(

            transformer_X_validation,

            transformer_y_validation

        ),

        epochs=50,

        batch_size=32,

        callbacks=[

            experiment_early_stopping,

            experiment_reduce_lr

        ],

        shuffle=False,

        verbose=1
    )


    # --------------------------------------------------------
    # Save history in memory
    # --------------------------------------------------------

    experiment_history_df = pd.DataFrame(

        experiment_history.history
    )


    experiment_history_df.index = (
        experiment_history_df.index + 1
    )

    experiment_history_df.index.name = "Epoch"


    transformer_experiment_histories[
        experiment_name
    ] = experiment_history_df


    transformer_experiment_models[
        experiment_name
    ] = experiment_model


    # --------------------------------------------------------
    # Best validation epoch
    # --------------------------------------------------------

    best_epoch = (

        experiment_history_df[
            "val_loss"
        ].idxmin()
    )


    best_val_loss = (

        experiment_history_df.loc[
            best_epoch,
            "val_loss"
        ]
    )


    best_val_mae = (

        experiment_history_df.loc[
            best_epoch,
            "val_mae"
        ]
    )


    epochs_trained = (

        len(
            experiment_history_df
        )
    )


    transformer_experiment_results.append({

        "Experiment":
            experiment_name,

        "Projection_Dim":
            config["projection_dim"],

        "Attention_Heads":
            config["num_heads"],

        "Encoder_Blocks":
            config["num_blocks"],

        "FeedForward_Dim":
            config["ff_dim"],

        "Dropout":
            config["dropout"],

        "Parameters":
            parameter_count,

        "Best_Val_Loss":
            best_val_loss,

        "Best_Val_MAE":
            best_val_mae,

        "Best_Epoch":
            best_epoch,

        "Epochs_Trained":
            epochs_trained
    })


    print("\nEXPERIMENT COMPLETE")

    print(
        "Best epoch:",
        best_epoch
    )

    print(
        "Best validation loss:",
        best_val_loss
    )

    print(
        "Best validation MAE:",
        best_val_mae
    )

    print(
        "Epochs trained:",
        epochs_trained
    )


# Notebook cell 583
# ============================================================
# 05.6.4 -- VALIDATION RESULTS
# ============================================================

transformer_experiment_results_df = pd.DataFrame(
    transformer_experiment_results
)


print("\n")
print("=" * 80)
print("TRANSFORMER ARCHITECTURE -- VALIDATION RESULTS")
print("=" * 80)


print(

    transformer_experiment_results_df[
        [
            "Experiment",
            "Parameters",
            "Best_Val_Loss",
            "Best_Val_MAE",
            "Best_Epoch",
            "Epochs_Trained"
        ]
    ]
    .sort_values(
        "Best_Val_Loss"
    )
    .to_string(
        index=False
    )
)


# Notebook cell 584
# ============================================================
# 05.6.5 -- SAVE ARCHITECTURE EXPERIMENT
# ============================================================

TRANSFORMER_ARCHITECTURE_FILE = (
    "transformer_architecture_experiment.csv"
)


transformer_experiment_results_df.to_csv(

    TRANSFORMER_ARCHITECTURE_FILE,

    index=False
)


print(
    "\nSaved:",
    TRANSFORMER_ARCHITECTURE_FILE
)


# Notebook cell 585
# ============================================================
# 05.6.6 -- VALIDATION LOSS COMPARISON
# ============================================================

plt.figure(
    figsize=(10, 6)
)


for experiment_name, history_df in (

    transformer_experiment_histories.items()

):

    plt.plot(

        history_df.index,

        history_df["val_loss"],

        label=experiment_name
    )


plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Validation Loss"
)

plt.title(
    "Transformer Architecture Experiment -- Validation Loss"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.show()


# Notebook cell 586
# ============================================================
# 05.6.7 -- SELECT BEST ARCHITECTURE
# ============================================================

best_transformer_experiment = (

    transformer_experiment_results_df
    .sort_values(
        "Best_Val_Loss"
    )
    .iloc[0]
)


best_transformer_name = (

    best_transformer_experiment[
        "Experiment"
    ]
)


print("\n")
print("=" * 80)
print("BEST TRANSFORMER ARCHITECTURE")
print("=" * 80)


print(
    "Experiment:",
    best_transformer_name
)


print(
    "Parameters:",
    int(
        best_transformer_experiment[
            "Parameters"
        ]
    )
)


print(
    "Best validation loss:",
    best_transformer_experiment[
        "Best_Val_Loss"
    ]
)


print(
    "Best validation MAE:",
    best_transformer_experiment[
        "Best_Val_MAE"
    ]
)


print(
    "Best epoch:",
    int(
        best_transformer_experiment[
            "Best_Epoch"
        ]
    )
)


# Notebook cell 587
# ============================================================
# 05.6.8 -- SECTION CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 05.6 COMPLETE")
print("=" * 80)


print(
    "\nTransformer architecture experiment completed."
)


print(
    "Experiments:",
    len(
        transformer_experiment_results_df
    )
)


print(
    "Best architecture:",
    best_transformer_name
)


print(
    "\nSaved:"
)

print(
    TRANSFORMER_ARCHITECTURE_FILE
)


print(
    "\nNEXT: 05.7 -- LOCK BEST TRANSFORMER AND TEST"
)


# Notebook cell 588
# ============================================================
# FinSight -- 05.7
# LOCK BEST TRANSFORMER AND FINAL TEST EVALUATION
# ============================================================

print("=" * 80)
print("05.7 -- LOCK BEST TRANSFORMER")
print("=" * 80)


# ============================================================
# 05.7.1 -- IDENTIFY WINNING MODEL
# ============================================================

best_transformer_name = (

    transformer_experiment_results_df
    .sort_values(
        "Best_Val_Loss"
    )
    .iloc[0]["Experiment"]
)


final_transformer_model = (

    transformer_experiment_models[
        best_transformer_name
    ]
)


best_transformer_row = (

    transformer_experiment_results_df[
        transformer_experiment_results_df[
            "Experiment"
        ]
        ==
        best_transformer_name
    ]
    .iloc[0]
)


print("\nLOCKED MODEL")

print(
    "Experiment:",
    best_transformer_name
)

print(
    "Parameters:",
    final_transformer_model.count_params()
)

print(
    "Best validation loss:",
    best_transformer_row[
        "Best_Val_Loss"
    ]
)

print(
    "Best validation MAE:",
    best_transformer_row[
        "Best_Val_MAE"
    ]
)

print(
    "Best epoch:",
    int(
        best_transformer_row[
            "Best_Epoch"
        ]
    )
)


# Notebook cell 589
# ============================================================
# 05.7.2 -- FINAL TRANSFORMER TEST PREDICTIONS
# ============================================================

final_transformer_predictions_scaled = (

    final_transformer_model.predict(

        transformer_X_test,

        verbose=0
    )
    .reshape(-1)
)


final_transformer_predictions = (

    transformer_target_scaler
    .inverse_transform(

        final_transformer_predictions_scaled
        .reshape(-1, 1)

    )
    .reshape(-1)
)


final_transformer_actual = (

    transformer_target_scaler
    .inverse_transform(

        transformer_y_test
        .reshape(-1, 1)

    )
    .reshape(-1)
)


assert len(
    final_transformer_predictions
) == len(
    final_transformer_actual
)


assert np.isfinite(
    final_transformer_predictions
).all()


assert np.isfinite(
    final_transformer_actual
).all()


print("\nFINAL TEST PREDICTIONS")

print(
    "Observations:",
    len(final_transformer_actual)
)

print(
    "Prediction check: PASSED"
)

print(
    "NaN/infinity check: PASSED"
)


# Notebook cell 590
# ============================================================
# 05.7.3 -- FINAL TRANSFORMER METRICS
# ============================================================

final_transformer_mae = (

    mean_absolute_error(

        final_transformer_actual,

        final_transformer_predictions
    )
)


final_transformer_rmse = np.sqrt(

    mean_squared_error(

        final_transformer_actual,

        final_transformer_predictions
    )
)


final_transformer_r2 = (

    r2_score(

        final_transformer_actual,

        final_transformer_predictions
    )
)


if (

    np.std(final_transformer_actual) > 0
    and
    np.std(final_transformer_predictions) > 0

):

    final_transformer_correlation = (

        np.corrcoef(

            final_transformer_actual,

            final_transformer_predictions

        )[0, 1]
    )

else:

    final_transformer_correlation = np.nan


final_transformer_directional_accuracy = np.mean(

    np.sign(
        final_transformer_actual
    )
    ==
    np.sign(
        final_transformer_predictions
    )
)


final_transformer_actual_std = np.std(

    final_transformer_actual
)


final_transformer_predicted_std = np.std(

    final_transformer_predictions
)


final_transformer_std_ratio = (

    final_transformer_predicted_std
    /
    final_transformer_actual_std
)


print("\n")
print("=" * 80)
print("FINAL TRANSFORMER TEST PERFORMANCE")
print("=" * 80)


print(
    f"MAE: "
    f"{final_transformer_mae:.8f}"
)

print(
    f"RMSE: "
    f"{final_transformer_rmse:.8f}"
)

print(
    f"R²: "
    f"{final_transformer_r2:.8f}"
)

print(
    f"Correlation: "
    f"{final_transformer_correlation:.8f}"
)

print(
    f"Directional Accuracy: "
    f"{final_transformer_directional_accuracy:.2%}"
)

print(
    f"Actual Std: "
    f"{final_transformer_actual_std:.8f}"
)

print(
    f"Predicted Std: "
    f"{final_transformer_predicted_std:.8f}"
)

print(
    f"Prediction Std Ratio: "
    f"{final_transformer_std_ratio:.6f}"
)


# Notebook cell 591
# ============================================================
# 05.7.4 -- ZERO-RETURN BENCHMARK
# ============================================================

final_zero_predictions = np.zeros_like(

    final_transformer_actual
)


final_zero_mae = (

    mean_absolute_error(

        final_transformer_actual,

        final_zero_predictions
    )
)


final_zero_rmse = np.sqrt(

    mean_squared_error(

        final_transformer_actual,

        final_zero_predictions
    )
)


final_zero_r2 = (

    r2_score(

        final_transformer_actual,

        final_zero_predictions
    )
)


print("\n")
print("=" * 80)
print("ZERO-RETURN BENCHMARK")
print("=" * 80)


print(
    f"MAE: {final_zero_mae:.8f}"
)

print(
    f"RMSE: {final_zero_rmse:.8f}"
)

print(
    f"R²: {final_zero_r2:.8f}"
)


# Notebook cell 592
# ============================================================
# 05.7.5 -- BENCHMARK IMPROVEMENT
# ============================================================

final_transformer_mae_improvement = (

    (
        final_zero_mae
        -
        final_transformer_mae
    )
    /
    final_zero_mae
    *
    100
)


final_transformer_rmse_improvement = (

    (
        final_zero_rmse
        -
        final_transformer_rmse
    )
    /
    final_zero_rmse
    *
    100
)


print("\n")
print("=" * 80)
print("FINAL TRANSFORMER VS ZERO-RETURN")
print("=" * 80)


print(
    f"MAE improvement: "
    f"{final_transformer_mae_improvement:.4f}%"
)


print(
    f"RMSE improvement: "
    f"{final_transformer_rmse_improvement:.4f}%"
)


# Notebook cell 593
# ============================================================
# 05.7.6 -- ARCHITECTURE TEST COMPARISON
# ============================================================

architecture_test_results = []


for experiment_name, model in (

    transformer_experiment_models.items()

):

    predictions_scaled = (

        model.predict(

            transformer_X_test,

            verbose=0
        )
        .reshape(-1)
    )


    predictions = (

        transformer_target_scaler
        .inverse_transform(

            predictions_scaled
            .reshape(-1, 1)

        )
        .reshape(-1)
    )


    mae = mean_absolute_error(

        final_transformer_actual,

        predictions
    )


    rmse = np.sqrt(

        mean_squared_error(

            final_transformer_actual,

            predictions
        )
    )


    r2 = r2_score(

        final_transformer_actual,

        predictions
    )


    if np.std(predictions) > 0:

        correlation = np.corrcoef(

            final_transformer_actual,

            predictions

        )[0, 1]

    else:

        correlation = np.nan


    directional_accuracy = np.mean(

        np.sign(
            final_transformer_actual
        )
        ==
        np.sign(
            predictions
        )
    )


    predicted_std = np.std(
        predictions
    )


    std_ratio = (

        predicted_std
        /
        final_transformer_actual_std
    )


    architecture_test_results.append({

        "Experiment":
            experiment_name,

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
            std_ratio
    })


architecture_test_results_df = pd.DataFrame(

    architecture_test_results
)


print("\n")
print("=" * 80)
print("TRANSFORMER ARCHITECTURE -- FINAL TEST COMPARISON")
print("=" * 80)


print(
    architecture_test_results_df
    .to_string(
        index=False
    )
)


# Notebook cell 594
# ============================================================
# 05.7.7 -- FINAL LSTM VS TRANSFORMER
# ============================================================

final_model_comparison = pd.DataFrame({

    "Model": [

        "Zero Return",

        "Final Stacked LSTM",

        "Final Transformer"
    ],

    "MAE": [

        final_zero_mae,

        0.00671100,

        final_transformer_mae
    ],

    "RMSE": [

        final_zero_rmse,

        0.01019032,

        final_transformer_rmse
    ],

    "R2": [

        final_zero_r2,

        -0.00074083,

        final_transformer_r2
    ],

    "Correlation": [

        np.nan,

        0.03043406,

        final_transformer_correlation
    ],

    "Directional_Accuracy": [

        np.nan,

        0.5616,

        final_transformer_directional_accuracy
    ],

    "Prediction_Std_Ratio": [

        np.nan,

        0.049677,

        final_transformer_std_ratio
    ]
})


print("\n")
print("=" * 80)
print("FINAL DEEP LEARNING MODEL COMPARISON")
print("=" * 80)


print(
    final_model_comparison
    .to_string(
        index=False
    )
)


final_model_comparison.to_csv(

    "final_lstm_transformer_comparison.csv",

    index=False
)


print(
    "\nSaved: final_lstm_transformer_comparison.csv"
)


# Notebook cell 595
# ============================================================
# 05.7.8 -- SAVE FINAL TRANSFORMER RESULTS
# ============================================================

final_transformer_results_df = pd.DataFrame({

    "Model": [
        "Final Transformer"
    ],

    "Architecture": [
        "Transformer Encoder"
    ],

    "Sequence_Length": [
        TRANSFORMER_SEQUENCE_LENGTH
    ],

    "Features": [
        len(TRANSFORMER_FEATURES)
    ],

    "Parameters": [
        final_transformer_model.count_params()
    ],

    "Best_Validation_Loss": [
        best_transformer_row[
            "Best_Val_Loss"
        ]
    ],

    "Best_Validation_MAE": [
        best_transformer_row[
            "Best_Val_MAE"
        ]
    ],

    "Best_Epoch": [
        best_transformer_row[
            "Best_Epoch"
        ]
    ],

    "Test_MAE": [
        final_transformer_mae
    ],

    "Test_RMSE": [
        final_transformer_rmse
    ],

    "Test_R2": [
        final_transformer_r2
    ],

    "Test_Correlation": [
        final_transformer_correlation
    ],

    "Directional_Accuracy": [
        final_transformer_directional_accuracy
    ],

    "Prediction_Std_Ratio": [
        final_transformer_std_ratio
    ],

    "MAE_Improvement_Pct": [
        final_transformer_mae_improvement
    ],

    "RMSE_Improvement_Pct": [
        final_transformer_rmse_improvement
    ]
})


final_transformer_results_df.to_csv(

    "final_transformer_results.csv",

    index=False
)


print(
    "Saved: final_transformer_results.csv"
)


# Notebook cell 596
# ============================================================
# 05.7.9 -- SAVE FINAL TRANSFORMER PREDICTIONS
# ============================================================

final_transformer_predictions_df = pd.DataFrame({

    "Date":
        transformer_test_dates,

    "Actual_Return":
        final_transformer_actual,

    "Transformer_Predicted_Return":
        final_transformer_predictions,

    "Residual":
        (
            final_transformer_actual
            -
            final_transformer_predictions
        ),

    "Absolute_Error":
        np.abs(
            final_transformer_actual
            -
            final_transformer_predictions
        ),

    "Squared_Error":
        (
            final_transformer_actual
            -
            final_transformer_predictions
        ) ** 2,

    "Actual_Direction":
        np.sign(
            final_transformer_actual
        ),

    "Predicted_Direction":
        np.sign(
            final_transformer_predictions
        )
})


final_transformer_predictions_df.to_csv(

    "final_transformer_test_predictions.csv",

    index=False
)


print(
    "Saved: final_transformer_test_predictions.csv"
)


# Notebook cell 597
# ============================================================
# 05.7.10 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 05.7 FINAL TRANSFORMER COMPLETE")
print("=" * 80)


print("\nLOCKED MODEL")

print(
    "Architecture: Transformer Encoder"
)

print(
    "Sequence length:",
    TRANSFORMER_SEQUENCE_LENGTH
)

print(
    "Features:",
    len(TRANSFORMER_FEATURES)
)

print(
    "Parameters:",
    final_transformer_model.count_params()
)


print("\nVALIDATION")

print(
    "Best epoch:",
    int(
        best_transformer_row[
            "Best_Epoch"
        ]
    )
)

print(
    "Best validation loss:",
    best_transformer_row[
        "Best_Val_Loss"
    ]
)

print(
    "Best validation MAE:",
    best_transformer_row[
        "Best_Val_MAE"
    ]
)


print("\nOUT-OF-SAMPLE TEST")

print(
    f"MAE: "
    f"{final_transformer_mae:.8f}"
)

print(
    f"RMSE: "
    f"{final_transformer_rmse:.8f}"
)

print(
    f"R²: "
    f"{final_transformer_r2:.8f}"
)

print(
    f"Correlation: "
    f"{final_transformer_correlation:.8f}"
)

print(
    f"Directional Accuracy: "
    f"{final_transformer_directional_accuracy:.2%}"
)

print(
    f"Prediction Std Ratio: "
    f"{final_transformer_std_ratio:.6f}"
)


print("\nBENCHMARK")

print(
    f"Zero-return MAE: "
    f"{final_zero_mae:.8f}"
)

print(
    f"Zero-return RMSE: "
    f"{final_zero_rmse:.8f}"
)

print(
    f"MAE improvement: "
    f"{final_transformer_mae_improvement:.4f}%"
)

print(
    f"RMSE improvement: "
    f"{final_transformer_rmse_improvement:.4f}%"
)


print("\nSAVED FILES")

print(
    "transformer_architecture_experiment.csv"
)

print(
    "final_lstm_transformer_comparison.csv"
)

print(
    "final_transformer_results.csv"
)

print(
    "final_transformer_test_predictions.csv"
)


print("\n")


print("=" * 80)
print("05.7 COMPLETE")
print("=" * 80)


print(
    "\nNEXT: 05.8 -- FINAL TRANSFORMER DIAGNOSTICS"
)


# Notebook cell 598
# ============================================================
# FinSight -- 05.8
# FINAL TRANSFORMER DIAGNOSTICS & MODEL COMPARISON
# ============================================================

print("=" * 80)
print("05.8 -- FINAL TRANSFORMER DIAGNOSTICS")
print("=" * 80)


# ============================================================
# 05.8.1 -- FINAL RESIDUAL DIAGNOSTICS
# ============================================================

final_transformer_residuals = (

    final_transformer_actual
    -
    final_transformer_predictions
)


final_transformer_abs_errors = np.abs(
    final_transformer_residuals
)


final_transformer_squared_errors = (

    final_transformer_residuals ** 2
)


print("\n")
print("=" * 80)
print("FINAL TRANSFORMER RESIDUAL DIAGNOSTICS")
print("=" * 80)


print(
    f"Residual mean: "
    f"{np.mean(final_transformer_residuals):.8f}"
)


print(
    f"Residual std: "
    f"{np.std(final_transformer_residuals):.8f}"
)


print(
    f"Residual skewness: "
    f"{pd.Series(final_transformer_residuals).skew():.8f}"
)


print(
    f"Residual excess kurtosis: "
    f"{pd.Series(final_transformer_residuals).kurtosis():.8f}"
)


print(
    f"Minimum residual: "
    f"{np.min(final_transformer_residuals):.8f}"
)


print(
    f"Maximum residual: "
    f"{np.max(final_transformer_residuals):.8f}"
)


# Notebook cell 599
# ============================================================
# 05.8.2 -- FINAL PREDICTION DISTRIBUTION
# ============================================================

print("\n")
print("=" * 80)
print("FINAL TRANSFORMER PREDICTION DISTRIBUTION")
print("=" * 80)


print(
    f"Actual mean: "
    f"{np.mean(final_transformer_actual):.8f}"
)


print(
    f"Predicted mean: "
    f"{np.mean(final_transformer_predictions):.8f}"
)


print(
    f"Actual std: "
    f"{final_transformer_actual_std:.8f}"
)


print(
    f"Predicted std: "
    f"{final_transformer_predicted_std:.8f}"
)


print(
    f"Prediction std ratio: "
    f"{final_transformer_std_ratio:.6f}"
)


print(
    f"Actual minimum: "
    f"{np.min(final_transformer_actual):.8f}"
)


print(
    f"Actual maximum: "
    f"{np.max(final_transformer_actual):.8f}"
)


print(
    f"Predicted minimum: "
    f"{np.min(final_transformer_predictions):.8f}"
)


print(
    f"Predicted maximum: "
    f"{np.max(final_transformer_predictions):.8f}"
)


# Notebook cell 600
# ============================================================
# 05.8.3 -- ERROR DISTRIBUTION
# ============================================================

final_transformer_error_distribution = pd.DataFrame({

    "Error":
        final_transformer_residuals,

    "Absolute_Error":
        final_transformer_abs_errors,

    "Squared_Error":
        final_transformer_squared_errors

}).describe()


print("\n")
print("=" * 80)
print("FINAL TRANSFORMER ERROR DISTRIBUTION")
print("=" * 80)


print(
    final_transformer_error_distribution
    .to_string()
)


final_transformer_error_distribution.to_csv(

    "final_transformer_error_distribution.csv"
)


print(
    "\nSaved: final_transformer_error_distribution.csv"
)


# Notebook cell 601
# ============================================================
# 05.8.4 -- DIRECTIONAL PERFORMANCE
# ============================================================

final_actual_direction = np.sign(
    final_transformer_actual
)


final_predicted_direction = np.sign(
    final_transformer_predictions
)


final_directional_table = pd.crosstab(

    final_actual_direction,

    final_predicted_direction,

    rownames=["Actual"],

    colnames=["Predicted"]
)


print("\n")
print("=" * 80)
print("FINAL TRANSFORMER DIRECTIONAL CONFUSION TABLE")
print("=" * 80)


print(
    final_directional_table
)


print("\n")

print(
    f"Directional accuracy: "
    f"{final_transformer_directional_accuracy:.2%}"
)


print(
    "Random benchmark: 50.00%"
)


# Notebook cell 602
# ============================================================
# 05.8.5 -- FINAL VIX REGIME PERFORMANCE
# ============================================================

print("\n")
print("=" * 80)
print("FINAL TRANSFORMER PERFORMANCE BY VIX REGIME")
print("=" * 80)


final_test_vix = (

    test_df.loc[
        transformer_test_dates,
        "VIX"
    ]
)


final_vix_regimes = (

    final_test_vix
    .apply(
        classify_vix_regime
    )
)


final_transformer_regime_df = pd.DataFrame({

    "Date":
        transformer_test_dates,

    "Actual_Return":
        final_transformer_actual,

    "Predicted_Return":
        final_transformer_predictions,

    "Residual":
        final_transformer_residuals,

    "Absolute_Error":
        final_transformer_abs_errors,

    "VIX":
        final_test_vix.values,

    "VIX_Regime":
        final_vix_regimes.values
})


final_vix_results = []


for regime in [

    "Low VIX",

    "Medium VIX",

    "High VIX"

]:

    subset = final_transformer_regime_df[

        final_transformer_regime_df[
            "VIX_Regime"
        ]
        ==
        regime

    ]


    if len(subset) == 0:
        continue


    regime_mae = mean_absolute_error(

        subset["Actual_Return"],

        subset["Predicted_Return"]
    )


    regime_rmse = np.sqrt(

        mean_squared_error(

            subset["Actual_Return"],

            subset["Predicted_Return"]
        )
    )


    regime_directional_accuracy = np.mean(

        np.sign(
            subset["Actual_Return"]
        )
        ==
        np.sign(
            subset["Predicted_Return"]
        )
    )


    final_vix_results.append({

        "VIX_Regime":
            regime,

        "Observations":
            len(subset),

        "MAE":
            regime_mae,

        "RMSE":
            regime_rmse,

        "Directional_Accuracy":
            regime_directional_accuracy,

        "Average_VIX":
            subset["VIX"].mean()
    })


final_vix_results_df = pd.DataFrame(
    final_vix_results
)


print(
    final_vix_results_df
    .to_string(
        index=False
    )
)


final_vix_results_df.to_csv(

    "final_transformer_vix_regime_performance.csv",

    index=False
)


print(
    "\nSaved: "
    "final_transformer_vix_regime_performance.csv"
)


# Notebook cell 603
# ============================================================
# 05.8.6 -- ACTUAL VS PREDICTED
# ============================================================

plt.figure(
    figsize=(14, 6)
)


plt.plot(

    transformer_test_dates,

    final_transformer_actual,

    label="Actual SPY Return",

    linewidth=1
)


plt.plot(

    transformer_test_dates,

    final_transformer_predictions,

    label="Final Transformer",

    linewidth=1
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
    "SPY Return"
)


plt.title(
    "Final Transformer -- Actual vs Predicted SPY Returns"
)


plt.legend()


plt.grid(
    alpha=0.3
)


plt.tight_layout()


plt.show()


# Notebook cell 604
# ============================================================
# 05.8.7 -- PREDICTION SCATTER
# ============================================================

plt.figure(
    figsize=(7, 7)
)


plt.scatter(

    final_transformer_actual,

    final_transformer_predictions,

    alpha=0.5
)


min_value = min(

    final_transformer_actual.min(),

    final_transformer_predictions.min()
)


max_value = max(

    final_transformer_actual.max(),

    final_transformer_predictions.max()
)


plt.plot(

    [min_value, max_value],

    [min_value, max_value],

    linestyle="--"
)


plt.xlabel(
    "Actual SPY Return"
)


plt.ylabel(
    "Transformer Prediction"
)


plt.title(
    "Final Transformer -- Actual vs Predicted"
)


plt.grid(
    alpha=0.3
)


plt.tight_layout()


plt.show()


# Notebook cell 605
# ============================================================
# 05.8.8 -- RESIDUALS OVER TIME
# ============================================================

plt.figure(
    figsize=(14, 5)
)


plt.plot(

    transformer_test_dates,

    final_transformer_residuals,

    linewidth=1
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
    "Residual"
)


plt.title(
    "Final Transformer -- Residuals Over Time"
)


plt.grid(
    alpha=0.3
)


plt.tight_layout()


plt.show()


# Notebook cell 606
# ============================================================
# 05.8.9 -- FINAL MODEL COMPARISON
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- FINAL FORECASTING MODEL COMPARISON")
print("=" * 80)


final_forecasting_comparison = pd.DataFrame({

    "Model": [

        "Zero Return",

        "Final Stacked LSTM",

        "Final Transformer"
    ],

    "MAE": [

        final_zero_mae,

        0.00671100,

        final_transformer_mae
    ],

    "RMSE": [

        final_zero_rmse,

        0.01019032,

        final_transformer_rmse
    ],

    "R2": [

        final_zero_r2,

        -0.00074083,

        final_transformer_r2
    ],

    "Correlation": [

        np.nan,

        0.03043406,

        final_transformer_correlation
    ],

    "Directional_Accuracy": [

        np.nan,

        0.5616,

        final_transformer_directional_accuracy
    ],

    "Prediction_Std_Ratio": [

        np.nan,

        0.049677,

        final_transformer_std_ratio
    ]
})


print(

    final_forecasting_comparison
    .to_string(
        index=False
    )
)


final_forecasting_comparison.to_csv(

    "final_forecasting_model_comparison.csv",

    index=False
)


print(
    "\nSaved: final_forecasting_model_comparison.csv"
)


# Notebook cell 607
# ============================================================
# 05.8.10 -- FINAL TRANSFORMER INTERPRETATION
# ============================================================

print("\n")
print("=" * 80)
print("FINAL TRANSFORMER INTERPRETATION")
print("=" * 80)


if final_transformer_mae < final_zero_mae:

    print(
        "MAE: Transformer marginally improves "
        "over the zero-return benchmark."
    )

else:

    print(
        "MAE: Transformer does not improve "
        "over the zero-return benchmark."
    )


if final_transformer_rmse < final_zero_rmse:

    print(
        "RMSE: Transformer marginally improves "
        "over the zero-return benchmark."
    )

else:

    print(
        "RMSE: Transformer does not improve "
        "over the zero-return benchmark."
    )


if final_transformer_r2 < 0:

    print(
        "R²: Negative out-of-sample explanatory power."
    )

else:

    print(
        "R²: Positive out-of-sample explanatory power."
    )


if abs(final_transformer_correlation) < 0.10:

    print(
        "Correlation: Very weak actual-predicted "
        "return relationship."
    )


if final_transformer_std_ratio < 0.25:

    print(
        "Prediction variance: Strong prediction "
        "volatility shrinkage."
    )

elif final_transformer_std_ratio < 0.50:

    print(
        "Prediction variance: Moderate prediction "
        "volatility shrinkage."
    )

else:

    print(
        "Prediction variance: Reasonably preserved."
    )


if final_transformer_directional_accuracy > 0.50:

    print(
        "Direction: Above the 50% random benchmark."
    )

else:

    print(
        "Direction: Not above the 50% random benchmark."
    )


# Notebook cell 608
# ============================================================
# 05.8.11 -- FINAL CHECKPOINT
# ============================================================

print("\n")
print("=" * 80)
print("FINSIGHT -- 05.8 COMPLETE")
print("=" * 80)


print("\nFINAL TRANSFORMER")

print(
    f"MAE: {final_transformer_mae:.8f}"
)

print(
    f"RMSE: {final_transformer_rmse:.8f}"
)

print(
    f"R²: {final_transformer_r2:.8f}"
)

print(
    f"Correlation: "
    f"{final_transformer_correlation:.8f}"
)

print(
    f"Directional Accuracy: "
    f"{final_transformer_directional_accuracy:.2%}"
)

print(
    f"Prediction Std Ratio: "
    f"{final_transformer_std_ratio:.6f}"
)


print("\nFILES CREATED")

print(
    "final_transformer_error_distribution.csv"
)

print(
    "final_transformer_vix_regime_performance.csv"
)

print(
    "final_forecasting_model_comparison.csv"
)


print("\n")
print("=" * 80)
print("SECTION 05 -- DEEP LEARNING FORECASTING COMPLETE")
print("=" * 80)
