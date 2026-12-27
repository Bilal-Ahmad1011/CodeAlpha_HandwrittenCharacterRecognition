"""Image preprocessing shared by uploads, drawings, and inference."""

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

from src.config import INPUT_SHAPE

CANVAS_SIZE = INPUT_SHAPE[0]
GLYPH_SIZE = 20


def _to_grayscale(image: Image.Image | np.ndarray) -> Image.Image:
    if isinstance(image, np.ndarray):
        array = image
        if array.ndim == 3 and array.shape[-1] == 1:
            array = array[..., 0]
        if array.ndim not in (2, 3):
            raise ValueError("Image input must be grayscale, RGB, or RGBA.")
        if np.issubdtype(array.dtype, np.floating):
            scale = 255.0 if array.size and float(np.nanmax(array)) <= 1.0 else 1.0
            array = np.nan_to_num(array, nan=0.0, posinf=255.0, neginf=0.0)
            array = np.clip(array * scale, 0, 255).astype(np.uint8)
        else:
            array = np.clip(array, 0, 255).astype(np.uint8)
        image = Image.fromarray(array)
    elif not isinstance(image, Image.Image):
        raise TypeError("Image input must be a PIL image or NumPy array.")

    if image.mode == "RGBA":
        background = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(background, image)
    return ImageOps.grayscale(image)


def preprocess_image(image: Image.Image | np.ndarray) -> np.ndarray:
    """Center a character on a black 28x28 canvas and normalize it to [0, 1]."""
    grayscale = _to_grayscale(image)
    pixels = np.asarray(grayscale)

    border = np.concatenate(
        (pixels[0, :], pixels[-1, :], pixels[:, 0], pixels[:, -1])
    )
    if float(np.median(border)) < 127.0:
        grayscale = ImageOps.invert(grayscale)

    ink = ImageOps.invert(grayscale)
    ink_pixels = np.asarray(ink)
    bounds = np.argwhere(ink_pixels > 20)
    canvas = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
    if bounds.size:
        top, left = bounds.min(axis=0)
        bottom, right = bounds.max(axis=0) + 1
        cropped = ink.crop((int(left), int(top), int(right), int(bottom)))
        width, height = cropped.size
        scale = min(GLYPH_SIZE / width, GLYPH_SIZE / height)
        resized = cropped.resize(
            (
                max(1, round(width * scale)),
                max(1, round(height * scale)),
            ),
            Image.Resampling.LANCZOS,
        )
        x_offset = (CANVAS_SIZE - resized.width) // 2
        y_offset = (CANVAS_SIZE - resized.height) // 2
        canvas.paste(resized, (x_offset, y_offset))

    result = np.asarray(canvas, dtype=np.float32) / 255.0
    return result[..., np.newaxis]


def preprocess_emnist_tensor(image: tf.Tensor) -> tf.Tensor:
    """Canonicalize one upright grayscale/RGB image using TensorFlow ops."""
    image = tf.convert_to_tensor(image)
    if image.shape.rank == 2:
        image = image[..., tf.newaxis]
    if image.shape.rank != 3 or image.shape[-1] not in (1, 3, 4):
        raise ValueError("Image must have 1, 3, or 4 channels.")

    pixels = tf.cast(image, tf.float32)
    if image.dtype.is_floating:
        pixels = tf.cond(
            tf.reduce_max(pixels) <= 1.0,
            lambda: pixels * 255.0,
            lambda: pixels,
        )
    pixels = tf.clip_by_value(pixels, 0.0, 255.0)

    if image.shape[-1] == 4:
        alpha = pixels[..., 3:4] / 255.0
        pixels = pixels[..., :3] * alpha + 255.0 * (1.0 - alpha)
    if image.shape[-1] in (3, 4):
        grayscale = tf.image.rgb_to_grayscale(pixels)[..., 0]
    else:
        grayscale = pixels[..., 0]

    border = tf.concat(
        (grayscale[0, :], grayscale[-1, :], grayscale[:, 0], grayscale[:, -1]),
        axis=0,
    )
    sorted_border = tf.sort(border)
    middle = tf.size(sorted_border) // 2
    median = tf.cond(
        tf.equal(tf.size(sorted_border) % 2, 0),
        lambda: (sorted_border[middle - 1] + sorted_border[middle]) / 2.0,
        lambda: sorted_border[middle],
    )
    grayscale = tf.where(median < 127.0, 255.0 - grayscale, grayscale)
    ink = 255.0 - grayscale
    foreground = tf.where(ink > 20.0)

    def center_glyph() -> tf.Tensor:
        top = tf.reduce_min(foreground[:, 0])
        left = tf.reduce_min(foreground[:, 1])
        bottom = tf.reduce_max(foreground[:, 0]) + 1
        right = tf.reduce_max(foreground[:, 1]) + 1
        cropped = ink[top:bottom, left:right]
        height = tf.shape(cropped)[0]
        width = tf.shape(cropped)[1]
        scale = tf.minimum(
            tf.cast(GLYPH_SIZE, tf.float32) / tf.cast(height, tf.float32),
            tf.cast(GLYPH_SIZE, tf.float32) / tf.cast(width, tf.float32),
        )
        resized_height = tf.maximum(
            1, tf.cast(tf.round(tf.cast(height, tf.float32) * scale), tf.int32)
        )
        resized_width = tf.maximum(
            1, tf.cast(tf.round(tf.cast(width, tf.float32) * scale), tf.int32)
        )
        resized = tf.image.resize(
            cropped[..., tf.newaxis],
            (resized_height, resized_width),
            method="lanczos3",
            antialias=True,
        )
        resized = tf.clip_by_value(resized[..., 0], 0.0, 255.0)
        top_padding = (CANVAS_SIZE - resized_height) // 2
        left_padding = (CANVAS_SIZE - resized_width) // 2
        centered = tf.pad(
            resized,
            (
                (top_padding, CANVAS_SIZE - resized_height - top_padding),
                (left_padding, CANVAS_SIZE - resized_width - left_padding),
            ),
        )
        return centered[..., tf.newaxis] / 255.0

    result = tf.cond(
        tf.shape(foreground)[0] > 0,
        center_glyph,
        lambda: tf.zeros(INPUT_SHAPE, dtype=tf.float32),
    )
    return tf.ensure_shape(result, INPUT_SHAPE)


def preprocess_emnist_image(image: Image.Image | np.ndarray) -> np.ndarray:
    """Preprocess an upright user image with the same transform as EMNIST data."""
    if isinstance(image, Image.Image):
        if image.mode != "L":
            mode = "RGBA" if image.mode == "RGBA" else "RGB"
            image = image.convert(mode)
        image = np.asarray(image)
    elif not isinstance(image, np.ndarray):
        raise TypeError("Image input must be a PIL image or NumPy array.")

    return preprocess_emnist_tensor(tf.convert_to_tensor(image)).numpy()
