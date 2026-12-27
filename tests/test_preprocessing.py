import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

from src.preprocessing import (
    preprocess_emnist_image,
    preprocess_emnist_tensor,
    preprocess_image,
)


def test_preprocess_image_centers_dark_character_on_black_canvas():
    image = Image.new("RGB", (80, 60), "white")
    ImageDraw.Draw(image).line((20, 10, 55, 50), fill="black", width=5)

    result = preprocess_image(image)

    assert result.shape == (28, 28, 1)
    assert result.dtype == np.float32
    assert result.min() >= 0.0
    assert result.max() <= 1.0
    assert np.count_nonzero(result) > 0


def test_preprocess_image_returns_empty_tensor_for_blank_canvas():
    image = Image.new("RGB", (64, 64), "white")

    result = preprocess_image(image)

    assert result.shape == (28, 28, 1)
    assert not np.any(result)


def test_emnist_preprocessing_matches_tensor_pipeline_and_normalizes_polarity():
    image = Image.new("L", (80, 50), "white")
    draw = ImageDraw.Draw(image)
    draw.line((20, 8, 20, 42), fill="black", width=5)
    draw.line((20, 10, 42, 10), fill="black", width=5)
    draw.line((20, 25, 40, 25), fill="black", width=5)
    draw.line((20, 40, 42, 40), fill="black", width=5)
    pixels = np.asarray(image)

    processed = preprocess_emnist_image(image)
    tensor_processed = preprocess_emnist_tensor(tf.convert_to_tensor(pixels)).numpy()
    inverted = preprocess_emnist_image(255 - pixels)

    np.testing.assert_array_equal(processed, tensor_processed)
    np.testing.assert_allclose(processed, inverted, atol=1e-6)
    assert processed.shape == (28, 28, 1)
    assert processed.dtype == np.float32
    assert 0.0 <= float(processed.min()) <= float(processed.max()) <= 1.0

    foreground = np.argwhere(processed[..., 0] > 0.05)
    top, left = foreground.min(axis=0)
    bottom, right = foreground.max(axis=0) + 1
    assert bottom - top <= 20
    assert right - left <= 20
    assert abs((top + bottom - 1) / 2 - 13.5) <= 0.5
    assert abs((left + right - 1) / 2 - 13.5) <= 0.5


def test_emnist_preprocessing_returns_black_canvas_for_blank_input():
    result = preprocess_emnist_image(np.full((32, 48), 255, dtype=np.uint8))

    assert result.shape == (28, 28, 1)
    assert result.dtype == np.float32
    assert not np.any(result)
