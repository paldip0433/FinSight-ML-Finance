"""Original FinSight research implementations.

Requires notebook-specific dependencies.
Not an independently executable public API.
"""


# Original notebook cell 447
# Dependencies: Adam, Dense, Dropout, Input, LSTM, N_FEATURES, N_TIMESTEPS, Sequential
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


# Original notebook cell 449
# Dependencies: EarlyStopping, LSTM_EXPERIMENT_BATCH_SIZE, LSTM_EXPERIMENT_EPOCHS, LSTM_EXPERIMENT_PATIENCE, ReduceLROnPlateau, X_train_seq, X_validation_seq, build_lstm_model, np, y_train_seq, y_validation_seq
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


# Original notebook cell 461
# Dependencies: LSTM_TARGET, StandardScaler, create_lstm_sequences, lstm_test, lstm_train, lstm_validation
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


# Original notebook cell 463
# Dependencies: EXPERIMENT_BATCH_SIZE, EXPERIMENT_EPOCHS, EXPERIMENT_PATIENCE, EarlyStopping, ReduceLROnPlateau, build_stacked_lstm, mean_absolute_error, mean_squared_error, np, prepare_lstm_sequence_data, r2_score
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
