"""Transformer layers and forecasting architectures."""


import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.layers import (Dense, Dropout, LayerNormalization, MultiHeadAttention, GlobalAveragePooling1D, Add, Input)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam


# Original notebook cell 524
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


# Original notebook cell 535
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


# Original notebook cell 543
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


# Original notebook cell 544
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


# Original notebook cell 545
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


# Original notebook cell 581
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
