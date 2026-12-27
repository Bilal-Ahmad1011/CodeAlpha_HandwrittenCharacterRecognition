from io import BytesIO

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image, ImageDraw

from src.config import (
    EMNIST_BALANCED_CLASS_NAMES,
    MNIST_CLASS_NAMES,
    INPUT_SHAPE,
)
from src.models.inference import load_model, predict_character
from src.preprocessing import preprocess_emnist_image


class MockModel:
    def __init__(self, num_classes, probabilities=None):
        self.input_shape = (None, *INPUT_SHAPE)
        self.output_shape = (None, num_classes)
        self.probabilities = probabilities
        self.received_batch = None

    def predict(self, batch, verbose=0):
        assert verbose == 0
        self.received_batch = batch
        if self.probabilities is not None:
            return self.probabilities
        values = np.full((1, self.output_shape[-1]), 0.001, dtype=np.float32)
        values[0, 3] = 0.7
        values[0, 2] = 0.2
        values[0, 1] = 1.0 - values[0, 3] - values[0, 2] - (
            self.output_shape[-1] - 3
        ) * 0.001
        return values


def _character_image():
    image = Image.new("RGB", (72, 56), "white")
    ImageDraw.Draw(image).line((20, 12, 45, 44), fill="black", width=5)
    return image


@pytest.mark.parametrize(
    ("dataset_name", "class_names", "expected_label"),
    (
        ("mnist", MNIST_CLASS_NAMES, "3"),
        ("emnist-balanced", EMNIST_BALANCED_CLASS_NAMES, "3"),
    ),
)
def test_predict_character_returns_index_confidence_and_top_three(
    dataset_name, class_names, expected_label
):
    model = MockModel(len(class_names))

    prediction = predict_character(
        model, _character_image(), dataset_name=dataset_name
    )

    assert prediction.label == expected_label
    assert prediction.predicted_character == expected_label
    assert prediction.class_index == 3
    assert prediction.confidence == pytest.approx(0.7)
    assert len(prediction.top_predictions) == 3
    assert prediction.top_predictions[0] == (expected_label, pytest.approx(0.7))
    assert [label for label, _ in prediction.top_predictions] == [
        class_names[index] for index in (3, 2, 1)
    ]
    assert model.received_batch.shape == (1, *INPUT_SHAPE)
    assert model.received_batch.dtype == np.float32
    if dataset_name == "emnist-balanced":
        np.testing.assert_array_equal(
            model.received_batch[0],
            preprocess_emnist_image(_character_image()),
        )


def test_predict_character_accepts_uploaded_image_bytes():
    buffer = BytesIO()
    _character_image().save(buffer, format="PNG")
    model = MockModel(len(MNIST_CLASS_NAMES))

    prediction = predict_character(
        model, buffer.getvalue(), dataset_name="mnist"
    )

    assert prediction.class_index == 3
    assert model.received_batch.shape == (1, 28, 28, 1)


@pytest.mark.parametrize(
    "image",
    (
        None,
        object(),
        b"not an image",
        np.zeros((0, 28), dtype=np.uint8),
        np.zeros((28, 28, 2), dtype=np.uint8),
        np.full((28, 28), np.nan, dtype=np.float32),
    ),
)
def test_predict_character_rejects_invalid_images(image):
    model = MockModel(len(MNIST_CLASS_NAMES))

    with pytest.raises(ValueError):
        predict_character(model, image, dataset_name="mnist")


def test_predict_character_rejects_blank_images():
    model = MockModel(len(MNIST_CLASS_NAMES))
    blank_image = Image.new("L", (28, 28), "white")

    with pytest.raises(ValueError, match="character"):
        predict_character(model, blank_image, dataset_name="mnist")


def test_predict_character_rejects_dataset_model_mismatch():
    model = MockModel(len(EMNIST_BALANCED_CLASS_NAMES))

    with pytest.raises(ValueError, match="10 classes"):
        predict_character(model, _character_image(), dataset_name="mnist")


def test_predict_character_rejects_invalid_probabilities():
    probabilities = np.full((1, len(MNIST_CLASS_NAMES)), 0.1, dtype=np.float32)
    probabilities[0, 0] = np.nan
    model = MockModel(len(MNIST_CLASS_NAMES), probabilities)

    with pytest.raises(ValueError, match="probabilities"):
        predict_character(model, _character_image(), dataset_name="mnist")


def test_load_model_reports_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError, match="mnist"):
        load_model(tmp_path / "missing.keras", dataset_name="mnist")


@pytest.mark.parametrize(
    ("dataset_name", "num_classes"),
    (("mnist", 10), ("emnist-balanced", 47)),
)
def test_load_model_accepts_dataset_compatible_checkpoint(
    monkeypatch, tmp_path, dataset_name, num_classes
):
    checkpoint = tmp_path / "checkpoint.keras"
    checkpoint.touch()
    expected_model = MockModel(num_classes)
    observed = {}

    def fake_load_model(path):
        observed["path"] = path
        return expected_model

    monkeypatch.setattr(tf.keras.models, "load_model", fake_load_model)

    assert load_model(checkpoint, dataset_name=dataset_name) is expected_model
    assert observed["path"] == checkpoint


def test_load_model_rejects_incompatible_checkpoint(monkeypatch, tmp_path):
    checkpoint = tmp_path / "checkpoint.keras"
    checkpoint.touch()
    monkeypatch.setattr(
        tf.keras.models,
        "load_model",
        lambda path: MockModel(len(EMNIST_BALANCED_CLASS_NAMES)),
    )

    with pytest.raises(ValueError, match="10 classes"):
        load_model(checkpoint, dataset_name="mnist")


def test_predict_character_rejects_unknown_dataset():
    with pytest.raises(ValueError, match="dataset_name"):
        predict_character(MockModel(10), _character_image(), dataset_name="unknown")
