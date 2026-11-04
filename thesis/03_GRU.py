#  GRU Deep Learning Model
import tensorflow as tf
from tensorflow import keras
from keras.callbacks import EarlyStopping
from keras.regularizers import l2, l1
from thesis_deeplearning_train_val import X_train, y_train, X_val, y_val, lag, ahead, type_of_output, input_min_val, input_max_val, output_min_val, output_max_val, output_val, \
stock
import pandas as pd  

tf.random.set_seed(5)
max_epoch = 2000
batch_size = 32
if type_of_output == "modern":
    def last_step_mse(Y_true, Y_pred):
        return keras.metrics.mean_squared_error(Y_true[:, -1], Y_pred[:, -1])
    def rnn(n_units = 32, reg = 0.01, learning_rate = 0.01, seed = 5):
        model = keras.models.Sequential(
            [
                keras.layers.GRU(
                    n_units,
                    kernel_initializer = keras.initializers.glorot_uniform(seed),
                    bias_initializer = keras.initializers.glorot_uniform(seed),
                    recurrent_initializer = keras.initializers.orthogonal(seed = seed),
                    input_shape = (X_train.shape[1], X_train.shape[-1]),
                    kernel_regularizer = l2(reg),
                    return_sequences = True,
                ),
                keras.layers.GRU(
                    n_units,
                    kernel_initializer = keras.initializers.glorot_uniform(seed),
                    bias_initializer = keras.initializers.glorot_uniform(seed),
                    recurrent_initializer = keras.initializers.orthogonal(seed=seed),
                    kernel_regularizer = l2(reg),
                    return_sequences = True,
                ),
                keras.layers.GRU(
                    n_units,
                    kernel_initializer=keras.initializers.glorot_uniform(seed),
                    bias_initializer=keras.initializers.glorot_uniform(seed),
                    recurrent_initializer=keras.initializers.orthogonal(seed=seed),
                    kernel_regularizer=l2(reg),
                    return_sequences=True,
                ),
                keras.layers.TimeDistributed(
                    keras.layers.Dense(
                        ahead,
                        kernel_initializer = keras.initializers.glorot_uniform(seed),
                        bias_initializer = keras.initializers.glorot_uniform(seed),
                        kernel_regularizer = keras.regularizers.l2(reg)
                    )
                )
            ]
        )

        model.compile(
            optimizer = keras.optimizers.RMSprop(learning_rate = learning_rate, rho = 0.75),
            loss = "mean_squared_error",
            metrics = [last_step_mse]
        )
        return model

    early_stopping = EarlyStopping(
            monitor = "val_last_step_mse",
            mode = "min",
            verbose = True,
            patience = 100,
            min_delta = 1e-5,
            restore_best_weights = True
        )

    """TRAINING PROCESS"""
    retrain_after_crossval = True
    if retrain_after_crossval:
        model = rnn(
            n_units = 8,
            reg = 1e-06,
            learning_rate = 1e-03,
            seed = 5
        )
    
        model.fit(
            X_train,
            y_train,
            epochs = max_epoch,
            batch_size = batch_size,
            validation_data = (X_val, y_val),
            callbacks = [early_stopping]
        )
    
        print(min(model.history.history["val_last_step_mse"]))
        pd.DataFrame(
            {
                "origin_reference": output_val[(lag + ahead - 1):].values.flatten(),"actual": y_val[:, -1].flatten()*(output_max_val-input_min_val)
                + input_min_val,
                "pred": model.predict(X_val)[:, -1].flatten()
                * (input_max_val - input_min_val)
                + input_min_val,
            },
            index = output_val[(lag + ahead -1): ].index
        ).to_csv(f"thesis_vis/{stock}_type_{type_of_output}_test_GRU.csv")
else:
    def rnn(n_units = 32, reg = 0.01, learning_rate = 0.01, seed = 5):
        model = keras.models.Sequential(
            [
                keras.layers.SimpleRNN(
                    n_units,
                    kernel_initializer = keras.initializers.glorot_uniform(seed),
                    bias_initializer = keras.initializers.glorot_uniform(seed),
                    recurrent_initializer = keras.initializers.orthogonal(seed=seed),
                    input_shape = (X_train.shape[1], X_train.shape[-1]),
                    kernel_regularizer = l2(reg),
                    return_sequences = False
                ),
                keras.layers.Dense(
                    ahead,
                    kernel_initializer = keras.initializers.glorot_uniform(seed),
                    bias_initializer = keras.initializers.glorot_uniform(seed),
                    kernel_regularizer = keras.regularizers.l2(reg)
                )
            ]
        )

        model.compile(
            optimizer = keras.optimizers.RMSprop(learning_rate = learning_rate,
            rho = 0.9),
            loss = "mean_squared_error"
        )
        return model


    early_stopping = EarlyStopping(
        monitor = "val_loss",
        mode = "min",
        verbose = True,
        patience = 100,
        min_delta = 1e-5,
        restore_best_weights = True
    )
    retrain_after_crossval = True
    if retrain_after_crossval:
        model = rnn(
        n_units = 8,
        reg = 1e-06,
        learning_rate = 1e-04,
        seed = 5
    )
        model.fit(
            X_train,
            y_train,
            epochs = max_epoch,
            batch_size = batch_size,
            validation_data = (X_val, y_val),
            callbacks = [early_stopping]
        )
        print(min(model.history.history["val_loss"]))
        pd.DataFrame(
            {
            "origin_reference": output_val[(lag + ahead - 1):].values.flatten(),"actual": y_val[:, -1].flatten()*(output_max_val-input_min_val)
            + input_min_val,
            "pred": model.predict(X_val)[:, -1].flatten()
            * (input_max_val - input_min_val)
            + input_min_val,
            },
            index = output_val[(lag + ahead -1): ].index
        ).to_csv(f"thesis_vis/{stock}_type_{type_of_output}_test_GRU.csv")