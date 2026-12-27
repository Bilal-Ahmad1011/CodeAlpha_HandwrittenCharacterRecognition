"""Dataset-aware model loading and single-image character prediction."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Literal

import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

from src.config import (
    EMNIST_BALANCED_CLASS_NAMES,
    INPUT_SHAPE,
    MNIST_CLASS_NAMES,
    MNIST_MODEL_PATH,
    MODEL_PATH,
)
from src.preprocessing import preprocess_emnist_image, preprocess_image

DatasetName = Literal["mnist", "emnist-balanced"]
ImageInput = Image.Image | np.ndarray | bytes | bytearray | BinaryIO

DATASET_CLASS_NAMES = {
    "mnist": MNIST_CLASS_NAMES,
    "emnist-balanced": EMNIST_BALANCED_CLASS_NAMES,
}
DATASET_MODEL_PATHS = {
    "mnist": MNIST_MODEL_PATH,
    "emnist-balanced": MODEL_PATH,
}


@dataclass(frozen=True)
class Prediction:
    """Predicted character, class index, confidence, and ranked alternatives."""

    label: str
    class_index: int
    confidence: float
    top_predictions: list[tuple[str, float]]

    @property
    def predicted_character(self) -> str:
        """Return the predicted character using an explicit descriptive name."""
        return self.label


def _validate_model(model: tf.keras.Model, dataset_name: DatasetName) -> None:
    expected_shape = (None, *INPUT_SHAPE)
    if model.input_shape != expected_shape:
        raise ValueError(
            f"Checkpoint for {dataset_name} must accept input shape "
            f"{expected_shape}; received {model.input_shape}."
        )

    expected_classes = len(DATASET_CLASS_NAMES[dataset_name])
    output_shape = model.output_shape
    if (
        not isinstance(output_shape, tuple)
        or len(output_shape) != 2
        or output_shape[-1] != expected_classes
    ):
        raise ValueError(
            f"Checkpoint for {dataset_name} must output {expected_classes} classes; "
            f"received output shape {output_shape}."
        )


def load_model(
    model_path: Path | str | None = None,
    dataset_name: DatasetName = "emnist-balanced",
) -> tf.keras.Model:
    """Load a dataset checkpoint and reject models with incompatible I/O shapes."""
    if dataset_name not in DATASET_MODEL_PATHS:
        raise ValueError("dataset_name must be 'mnist' or 'emnist-balanced'.")
    checkpoint = Path(model_path or DATASET_MODEL_PATHS[dataset_name])
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"No trained {dataset_name} model found at {checkpoint}. "
            "Train it first with `python -m src.train`."
        )

    try:
        model = tf.keras.models.load_model(checkpoint)
    except (OSError, ValueError, TypeError) as error:
        raise ValueError(
            f"Could not load compatible model checkpoint {checkpoint}: {error}"
        ) from error
    _validate_model(model, dataset_name)
    return model


def _decode_image(image: ImageInput) -> Image.Image | np.ndarray:
    if isinstance(image, Image.Image):
        decoded: Image.Image | np.ndarray = image
    elif isinstance(image, np.ndarray):
        if (
            image.ndim not in (2, 3)
            or image.shape[0] < 1
            or image.shape[1] < 1
            or (image.ndim == 3 and image.shape[2] not in (1, 3, 4))
        ):
            raise ValueError("Image array must be non-empty grayscale, RGB, or RGBA.")
        if not (
            np.issubdtype(image.dtype, np.integer)
            or np.issubdtype(image.dtype, np.floating)
            or image.dtype == np.bool_
        ):
            raise ValueError("Image array must contain numeric pixel values.")
        if not np.all(np.isfinite(image)):
            raise ValueError("Image array contains non-finite pixel values.")
        decoded = image
    elif isinstance(image, (bytes, bytearray)):
        try:
            with Image.open(BytesIO(image)) as opened:
                decoded = opened.copy()
        except (UnidentifiedImageError, OSError, ValueError) as error:
            raise ValueError(f"Uploaded image could not be decoded: {error}") from error
    elif hasattr(image, "read"):
        try:
            if hasattr(image, "seek"):
                image.seek(0)
            with Image.open(image) as opened:
                decoded = opened.copy()
        except (UnidentifiedImageError, OSError, ValueError) as error:
            raise ValueError(f"Uploaded image could not be decoded: {error}") from error
    else:
        raise ValueError(
            "Image must be a PIL image, NumPy array, encoded image bytes, or binary file."
        )

    if isinstance(decoded, Image.Image) and (
        decoded.width < 1 or decoded.height < 1
    ):
        raise ValueError("Image must have non-zero width and height.")
    return decoded


def predict_character(
    model: tf.keras.Model,
    image: ImageInput,
    top_k: int = 3,
    dataset_name: DatasetName = "emnist-balanced",
) -> Prediction:
    """Preprocess one uploaded image and return its highest scoring classes."""
    if dataset_name not in DATASET_CLASS_NAMES:
        raise ValueError("dataset_name must be 'mnist' or 'emnist-balanced'.")
    class_names = DATASET_CLASS_NAMES[dataset_name]
    if not 1 <= top_k <= len(class_names):
        raise ValueError(f"top_k must be between 1 and {len(class_names)}.")

    model_shape = getattr(model, "output_shape", None)
    if model_shape is not None and (
        len(model_shape) != 2 or model_shape[-1] != len(class_names)
    ):
        raise ValueError(
            f"Model for {dataset_name} must output {len(class_names)} classes; "
            f"received output shape {model_shape}."
        )

    decoded = _decode_image(image)
    if dataset_name == "emnist-balanced":
        prepared = preprocess_emnist_image(decoded)
    else:
        prepared = preprocess_image(decoded)
    if prepared.shape != INPUT_SHAPE:
        raise ValueError(
            f"Preprocessing must return image shape {INPUT_SHAPE}; "
            f"received {prepared.shape}."
        )
    if not np.all(np.isfinite(prepared)) or not np.any(prepared):
        raise ValueError("No valid character was detected in the image.")

    batch = np.expand_dims(prepared, axis=0)
    probabilities = np.asarray(model.predict(batch, verbose=0))
    expected_shape = (1, len(class_names))
    if probabilities.shape != expected_shape:
        raise ValueError(
            f"Model predictions must have shape {expected_shape}; "
            f"received {probabilities.shape}."
        )
    probabilities = probabilities[0]
    if (
        not np.all(np.isfinite(probabilities))
        or np.any(probabilities < 0.0)
        or np.any(probabilities > 1.0)
        or not np.isclose(float(probabilities.sum()), 1.0, atol=1e-3)
    ):
        raise ValueError("Model returned invalid class probabilities.")

    indices = np.argsort(probabilities)[::-1][:top_k]
    ranked = [
        (class_names[int(index)], float(probabilities[index])) for index in indices
    ]
    return Prediction(
        label=ranked[0][0],
        class_index=int(indices[0]),
        confidence=ranked[0][1],
        top_predictions=ranked,
    )
