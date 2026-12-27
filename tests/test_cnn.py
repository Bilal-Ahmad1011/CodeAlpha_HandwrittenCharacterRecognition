import numpy as np
import pytest
import tensorflow as tf

from src.config import (
    EMNIST_BALANCED_NUM_CLASSES,
    INPUT_SHAPE,
    MNIST_NUM_CLASSES,
)
from src.models.cnn import build_cnn


@pytest.mark.parametrize(
    "num_classes",
    (MNIST_NUM_CLASSES, EMNIST_BALANCED_NUM_CLASSES),
)
def test_cnn_supports_dataset_class_counts_and_preprocessed_input(num_classes):
    model = build_cnn(num_classes=num_classes)

    predictions = model(np.zeros((2, *INPUT_SHAPE), dtype=np.float32))

    assert model.input_shape == (None, 28, 28, 1)
    assert tuple(predictions.shape) == (2, num_classes)
    assert model.count_params() < 50_000
    assert isinstance(model.optimizer, tf.keras.optimizers.Adam)
    assert model.loss == "sparse_categorical_crossentropy"


def test_cnn_can_print_model_summary(capsys):
    build_cnn(num_classes=MNIST_NUM_CLASSES, print_summary=True)

    assert "character_cnn" in capsys.readouterr().out


@pytest.mark.parametrize("num_classes", (0, 1))
def test_cnn_rejects_invalid_class_counts(num_classes):
    with pytest.raises(ValueError, match="num_classes"):
        build_cnn(num_classes=num_classes)
