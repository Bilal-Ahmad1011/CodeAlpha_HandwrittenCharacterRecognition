"""Compact CPU-friendly CNN for single handwritten character classification."""

import tensorflow as tf

from src.config import EMNIST_BALANCED_NUM_CLASSES, INPUT_SHAPE


def build_cnn(
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
    num_classes: int = EMNIST_BALANCED_NUM_CLASSES,
    print_summary: bool = False,
) -> tf.keras.Model:
    """Build a compact CNN for 28x28 grayscale images.

    Set ``num_classes`` to the number of labels for the dataset being trained,
    such as 10 for MNIST or 47 for EMNIST Balanced.
    """
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")
    if (
        len(input_shape) != 3
        or any(dimension < 1 for dimension in input_shape)
        or input_shape[-1] != 1
    ):
        raise ValueError("input_shape must be a positive-height grayscale image shape.")

    inputs = tf.keras.Input(shape=input_shape, name="character_image")
    x = tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Dropout(0.1)(x)
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Dropout(0.15)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="character_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    if print_summary:
        model.summary()
    return model
