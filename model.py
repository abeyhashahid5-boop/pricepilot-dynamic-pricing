from __future__ import annotations

from typing import List, Optional
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers


def build_mlp_model(
    input_dim: int,
    hidden_units: Optional[List[int]] = None,
    dropout_rate: float = 0.2,
    l1_reg: float = 1e-5,
    l2_reg: float = 1e-4,
    optimizer_name: str = "adam",
    learning_rate: float = 0.001,
) -> keras.Model:
    """Build and compile a tabular MLP regressor in TensorFlow/Keras."""
    if hidden_units is None:
        hidden_units = [128, 64, 32]

    reg = regularizers.L1L2(l1=l1_reg, l2=l2_reg)

    inputs = keras.Input(shape=(input_dim,), name="market_features")
    x = inputs

    for idx, units in enumerate(hidden_units):
        x = layers.Dense(
            units=units,
            activation="relu",
            kernel_regularizer=reg,
            name=f"dense_{idx + 1}_{units}",
        )(x)
        if dropout_rate > 0:
            x = layers.Dropout(rate=dropout_rate, name=f"dropout_{idx + 1}")(x)

    outputs = layers.Dense(1, activation="linear", name="predicted_price_pkr")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name="pricepilot_mlp")

    opt_lower = optimizer_name.strip().lower()
    if opt_lower == "adam":
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    elif opt_lower == "sgd":
        optimizer = keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}. Choose 'adam' or 'sgd'.")

    model.compile(
        optimizer=optimizer,
        loss="huber",
        metrics=[
            keras.metrics.MeanAbsoluteError(name="mae"),
            keras.metrics.RootMeanSquaredError(name="rmse"),
        ],
    )
    return model
