from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

from src.config import (
    EMNIST_BALANCED_CLASS_NAMES,
    EMNIST_CONFIG,
    MNIST_CLASS_NAMES,
    MNIST_CONFIG,
)
from src.data import datasets
from src.preprocessing import (
    preprocess_emnist_image,
    preprocess_image,
)


@pytest.mark.parametrize(
    ("normalizer", "label"),
    ((datasets._normalize_mnist, 9), (datasets._normalize_emnist, 46)),
)
def test_normalizers_produce_cnn_images_and_shared_preprocessing_input(
    normalizer, label
):
    source = np.zeros((28, 28, 1), dtype=np.uint8)
    source[5:20, 12, 0] = 255

    image, normalized_label = normalizer(
        tf.convert_to_tensor(source), tf.convert_to_tensor(label)
    )
    output = (
        preprocess_emnist_image(image.numpy())
        if normalizer is datasets._normalize_emnist
        else preprocess_image(image.numpy())
    )

    assert tuple(image.shape) == (28, 28, 1)
    assert image.dtype == tf.float32
    assert float(tf.reduce_min(image)) >= 0.0
    assert float(tf.reduce_max(image)) <= 1.0
    assert normalized_label.dtype == tf.int32
    assert int(normalized_label) == label
    assert output.shape == (28, 28, 1)
    assert output.dtype == np.float32


def test_emnist_normalizer_transposes_image_axes():
    source = np.zeros((28, 28, 1), dtype=np.uint8)
    source[3:22, 8, 0] = 255
    source[3, 8:18, 0] = 255
    source[12, 8:18, 0] = 255
    source[21, 8:18, 0] = 255
    source_tensor = tf.convert_to_tensor(source)

    image, label = datasets._normalize_emnist(source_tensor, tf.constant(11))
    expected = preprocess_emnist_image(
        tf.transpose(source_tensor, perm=(1, 0, 2)).numpy()
    )
    untransposed = preprocess_emnist_image(source)

    np.testing.assert_array_equal(image.numpy(), expected)
    assert not np.array_equal(image.numpy(), untransposed)
    assert int(label) == 11


def test_emnist_label_mapping_keeps_all_47_classes():
    assert len(EMNIST_BALANCED_CLASS_NAMES) == 47
    assert EMNIST_BALANCED_CLASS_NAMES[8] == "8"
    assert EMNIST_BALANCED_CLASS_NAMES[11] == "B"


@pytest.mark.parametrize(
    ("config", "loader", "expected_classes"),
    (
        (MNIST_CONFIG, datasets.load_mnist, MNIST_CLASS_NAMES),
        (EMNIST_CONFIG, datasets.load_emnist, EMNIST_BALANCED_CLASS_NAMES),
    ),
)
def test_loaders_use_tfds_splits_and_return_mapped_batches(
    monkeypatch, config, loader, expected_classes
):
    observed = {}
    configured = replace(
        config,
        batch_size=2,
        shuffle_buffer=4,
        validation_fraction=0.25,
        seed=7,
    )

    def fake_tfds_load(name, **kwargs):
        observed["name"] = name
        observed.update(kwargs)
        examples = [
            tf.data.Dataset.from_tensor_slices(
                (
                    np.zeros((count, 28, 28, 1), dtype=np.uint8),
                    np.asarray(labels, dtype=np.int64),
                )
            )
            for count, labels in ((2, [0, 1]), (1, [2]), (1, [3]))
        ]
        metadata = SimpleNamespace(
            features={"label": SimpleNamespace(num_classes=len(expected_classes))}
        )
        return examples, metadata

    monkeypatch.setattr(datasets.tfds, "load", fake_tfds_load)

    splits = loader(configured)
    images, labels = next(iter(splits.train))

    assert observed["name"] == config.tfds_name
    assert observed["split"] == ["train[:75%]", "train[75%:]", "test"]
    assert observed["with_info"] is True
    assert observed["read_config"].shuffle_seed == 7
    assert observed["read_config"].try_autocache is False
    assert splits.class_names == expected_classes
    assert tuple(images.shape) == (2, 28, 28, 1)
    assert images.dtype == tf.float32
    assert labels.dtype == tf.int32
    assert int(tf.reduce_min(labels)) >= 0
    assert int(tf.reduce_max(labels)) < len(expected_classes)
    for split in (splits.validation, splits.test):
        split_images, split_labels = next(iter(split))
        assert tuple(split_images.shape) == (1, 28, 28, 1)
        assert split_images.dtype == tf.float32
        assert float(tf.reduce_min(split_images)) >= 0.0
        assert float(tf.reduce_max(split_images)) <= 1.0
        assert split_labels.dtype == tf.int32
        assert int(tf.reduce_min(split_labels)) >= 0
        assert int(tf.reduce_max(split_labels)) < len(expected_classes)


def test_load_mnist_test_requests_only_official_test_split(monkeypatch):
    observed = {}
    examples = tf.data.Dataset.from_tensor_slices(
        (
            np.zeros((2, 28, 28, 1), dtype=np.uint8),
            np.asarray([0, 9], dtype=np.int64),
        )
    )
    metadata = SimpleNamespace(
        features={"label": SimpleNamespace(num_classes=len(MNIST_CLASS_NAMES))}
    )

    def fake_tfds_load(name, **kwargs):
        observed["name"] = name
        observed.update(kwargs)
        return examples, metadata

    monkeypatch.setattr(datasets.tfds, "load", fake_tfds_load)

    test_data = datasets.load_mnist_test(replace(MNIST_CONFIG, batch_size=2))
    images, labels = next(iter(test_data))

    assert observed["name"] == MNIST_CONFIG.tfds_name
    assert observed["split"] == "test"
    assert observed["shuffle_files"] is False
    assert tuple(images.shape) == (2, 28, 28, 1)
    assert images.dtype == tf.float32
    assert labels.dtype == tf.int32
    assert labels.numpy().tolist() == [0, 9]


def test_shared_preprocessing_accepts_grayscale_image():
    pixels = np.zeros((28, 28), dtype=np.uint8)
    pixels[6:22, 14] = 255

    result = preprocess_image(Image.fromarray(pixels))

    assert result.shape == (28, 28, 1)
    assert result.dtype == np.float32
    assert result.min() >= 0.0
    assert result.max() <= 1.0
