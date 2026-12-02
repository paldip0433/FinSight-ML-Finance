"""LSTM sequence preparation and architecture."""


import numpy as np
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam


# Original notebook cell 410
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


# Original notebook cell 462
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
