from tensorflow.keras import layers, models
from stochastic_pooling import StochasticPooling2D


def build_model(num_classes, pooling="max", input_shape=(64, 64, 1)):
    pooling = pooling.lower()
    if pooling not in {"max", "stochastic"}:
        raise ValueError("pooling must be 'max' or 'stochastic'")

    Pool = layers.MaxPooling2D if pooling == "max" else StochasticPooling2D

    model = models.Sequential(name=f"hand_gesture_cnn_{pooling}")
    model.add(layers.Input(shape=input_shape))
    model.add(layers.Conv2D(32, (5, 5), padding="same", activation="relu"))
    model.add(Pool(pool_size=(2, 2), strides=(2, 2)))
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu"))
    model.add(Pool(pool_size=(2, 2), strides=(2, 2)))
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dropout(0.35))
    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
