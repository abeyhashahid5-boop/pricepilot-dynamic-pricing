"""
Step 4 - The neural network (TensorFlow / Keras MLP).

Architecture of the final model:

    category_group --> Embedding(4) --+
    month          --> Embedding(3) --+--> Concatenate
    numeric features (5) -------------+         |
                                         Dense(128, ReLU) + Dropout
                                         Dense(64,  ReLU) + Dropout
                                         Dense(32,  ReLU) + Dropout
                                         Dense(3, linear)
                                         OrderedQuantiles  -> [low, typical, high]

The three outputs are the 10th, 50th and 90th percentile of the log price
change (market price / reference price). "Typical" is the price prediction;
"low" to "high" is the 80% market price range.

Why three outputs and not one? With a single output neuron the network
either did worse than simply repeating the last price (Huber / MSE loss) or
learned to always output "no change" (MAE loss), because 77% of products keep
the same price from one month to the next. The experiment is kept in
train.py (stage "A"). Predicting a range gives the network something it can
genuinely learn: how far prices tend to move in a given category and month.

A single-output version (brief's original design) is still available with
build_model(..., output="single").
"""
import keras
from keras import layers, ops, regularizers

import config

EMBEDDING_DIMS = {"category_group": 4, "month": 3}


@keras.saving.register_keras_serializable(package="pricepilot")
class OrderedQuantiles(layers.Layer):
    """Turns 3 raw outputs into low <= typical <= high.

    typical = raw[1]; low = typical - softplus(raw[0]); high = typical + softplus(raw[2]).
    softplus is always positive, so the three values can never cross.
    """

    def call(self, raw):
        typical = raw[:, 1:2]
        low = typical - ops.softplus(raw[:, 0:1])
        high = typical + ops.softplus(raw[:, 2:3])
        return ops.concatenate([low, typical, high], axis=-1)


@keras.saving.register_keras_serializable(package="pricepilot")
class PinballLoss(keras.losses.Loss):
    """Quantile (pinball) loss averaged over the predicted quantiles.

    For quantile q and error e = actual - predicted:
        loss = q * e        if e >= 0   (prediction too low)
        loss = (q - 1) * e  if e < 0    (prediction too high)
    At q = 0.5 this is half the absolute error (the median is learned).
    """

    def __init__(self, quantiles=config.QUANTILES, name="pinball", **kwargs):
        super().__init__(name=name, **kwargs)
        self.quantiles = list(quantiles)

    def call(self, y_true, y_pred):
        q = ops.convert_to_tensor(self.quantiles, dtype=y_pred.dtype)
        error = ops.reshape(ops.cast(y_true, y_pred.dtype), (-1, 1)) - y_pred
        return ops.mean(ops.maximum(q * error, (q - 1.0) * error), axis=-1)

    def get_config(self):
        return {**super().get_config(), "quantiles": self.quantiles}


def build_model(vocab_sizes, n_numeric, hidden_units=(128, 64, 32), dropout=0.2,
                l1=0.0, l2=0.0, output="quantile", seed=config.SEED):
    inputs = {
        "category_group": keras.Input(shape=(1,), dtype="int32", name="category_group"),
        "month": keras.Input(shape=(1,), dtype="int32", name="month"),
        "numeric": keras.Input(shape=(n_numeric,), dtype="float32", name="numeric"),
    }
    embedded = []
    for name in ["category_group", "month"]:
        emb = layers.Embedding(vocab_sizes[name], EMBEDDING_DIMS[name], name=f"{name}_embedding")(inputs[name])
        embedded.append(layers.Flatten(name=f"{name}_flat")(emb))

    x = layers.Concatenate(name="all_features")(embedded + [inputs["numeric"]])
    for i, units in enumerate(hidden_units):
        x = layers.Dense(
            units, activation="relu",
            kernel_initializer=keras.initializers.HeNormal(seed=seed + i),
            kernel_regularizer=regularizers.L1L2(l1=l1, l2=l2) if (l1 or l2) else None,
            name=f"dense_{i + 1}_{units}",
        )(x)
        if dropout > 0:
            x = layers.Dropout(dropout, seed=seed + i, name=f"dropout_{i + 1}")(x)

    if output == "single":
        out = layers.Dense(1, activation="linear", name="log_price_change")(x)
    else:
        raw = layers.Dense(len(config.QUANTILES), activation="linear", name="raw_quantiles")(x)
        out = OrderedQuantiles(name="price_change_quantiles")(raw)
    return keras.Model(inputs=inputs, outputs=out, name="price_mlp")


def make_optimizer(name, learning_rate):
    name = name.lower()
    if name == "adam":
        return keras.optimizers.Adam(learning_rate=learning_rate)
    if name == "sgd":
        # Mini-batch SGD with classical momentum (0.9).
        return keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
    raise ValueError(f"Unknown optimizer: {name}")


def make_loss(name, huber_delta=0.1):
    if name == "pinball":
        return PinballLoss()
    if name == "mse":
        return keras.losses.MeanSquaredError()
    if name == "huber":
        return keras.losses.Huber(delta=huber_delta)
    if name == "mae":
        return keras.losses.MeanAbsoluteError()
    raise ValueError(f"Unknown loss: {name}")


def compile_model(model, optimizer="adam", learning_rate=1e-3, loss="pinball"):
    model.compile(optimizer=make_optimizer(optimizer, learning_rate), loss=make_loss(loss))
    return model
