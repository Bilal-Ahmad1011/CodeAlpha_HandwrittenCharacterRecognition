"""Stream MNIST and EMNIST Balanced from the TensorFlow Datasets cache."""

from dataclasses import dataclass
from typing import Callable

import tensorflow as tf
import tensorflow_datasets as tfds

from src.config import (
    DATA_DIR,
    DatasetConfig,
    EMNIST_CONFIG,
    MNIST_CONFIG,
)
from src.preprocessing import preprocess_emnist_tensor


@dataclass(frozen=True)
class DatasetSplits:
    """Batched training, validation, and test datasets."""

    train: tf.data.Dataset
    validation: tf.data.Dataset
    test: tf.data.Dataset
    class_names: tuple[str, ...]


def _finish_dataset(dataset: tf.data.Dataset, config: DatasetConfig, training: bool):
    if training:
        dataset = dataset.shuffle(
            config.shuffle_buffer,
            seed=config.seed,
            reshuffle_each_iteration=True,
        )
    options = tf.data.Options()
    options.experimental_deterministic = True
    return dataset.with_options(options).batch(config.batch_size).prefetch(1)


def _normalize_mnist(
    image: tf.Tensor, label: tf.Tensor
) -> tuple[tf.Tensor, tf.Tensor]:
    image = tf.cast(image, tf.float32)
    if image.shape.rank == 2:
        image = tf.expand_dims(image, axis=-1)
    image = tf.ensure_shape(image, (28, 28, 1)) / 255.0
    return image, tf.cast(label, tf.int32)


def _normalize_emnist(
    image: tf.Tensor, label: tf.Tensor
) -> tuple[tf.Tensor, tf.Tensor]:
    # TFDS documents EMNIST images as transposed relative to human orientation.
    image = tf.transpose(image, perm=(1, 0, 2))
    image = preprocess_emnist_tensor(image)
    return image, tf.cast(label, tf.int32)


def _check_config(config: DatasetConfig) -> int:
    if not 0.0 < config.validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")
    if config.batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if config.shuffle_buffer < 1:
        raise ValueError("shuffle_buffer must be at least 1.")
    if not config.tfds_name:
        raise ValueError(f"A TensorFlow Datasets name is required for {config.name}.")
    if not config.class_names:
        raise ValueError(f"Class names are required for {config.name}.")

    train_percent = round((1.0 - config.validation_fraction) * 100)
    if not 1 <= train_percent <= 99:
        raise ValueError(
            "validation_fraction must produce non-empty train and validation splits."
        )
    return train_percent


def load_dataset(
    config: DatasetConfig,
    normalizer: Callable[[tf.Tensor, tf.Tensor], tuple[tf.Tensor, tf.Tensor]],
) -> DatasetSplits:
    """Load train, validation, and official test splits through TFDS."""
    train_percent = _check_config(config)
    tf.keras.utils.set_random_seed(config.seed)
    split_names = [
        f"train[:{train_percent}%]",
        f"train[{train_percent}%:]",
        "test",
    ]
    raw_splits, info = tfds.load(
        config.tfds_name,
        split=split_names,
        as_supervised=True,
        data_dir=str(DATA_DIR),
        shuffle_files=True,
        read_config=tfds.ReadConfig(
            shuffle_seed=config.seed,
            shuffle_reshuffle_each_iteration=True,
            try_autocache=False,
        ),
        with_info=True,
    )

    actual_classes = info.features["label"].num_classes
    if actual_classes != len(config.class_names):
        raise ValueError(
            f"{config.name} provides {actual_classes} classes, but its configured "
            f"label map has {len(config.class_names)}."
        )

    def prepare(dataset: tf.data.Dataset, training: bool) -> tf.data.Dataset:
        dataset = dataset.map(normalizer, num_parallel_calls=1)
        return _finish_dataset(dataset, config, training)

    train, validation, test = raw_splits
    return DatasetSplits(
        train=prepare(train, training=True),
        validation=prepare(validation, training=False),
        test=prepare(test, training=False),
        class_names=config.class_names,
    )


def load_test_dataset(
    config: DatasetConfig,
    normalizer: Callable[[tf.Tensor, tf.Tensor], tuple[tf.Tensor, tf.Tensor]],
) -> tf.data.Dataset:
    """Load only the official test split, avoiding train/validation pipelines."""
    _check_config(config)
    tf.keras.utils.set_random_seed(config.seed)
    dataset, info = tfds.load(
        config.tfds_name,
        split="test",
        as_supervised=True,
        data_dir=str(DATA_DIR),
        shuffle_files=False,
        read_config=tfds.ReadConfig(try_autocache=False),
        with_info=True,
    )

    actual_classes = info.features["label"].num_classes
    if actual_classes != len(config.class_names):
        raise ValueError(
            f"{config.name} provides {actual_classes} classes, but its configured "
            f"label map has {len(config.class_names)}."
        )

    dataset = dataset.map(normalizer, num_parallel_calls=1)
    options = tf.data.Options()
    options.experimental_deterministic = True
    return dataset.with_options(options).batch(config.batch_size).prefetch(1)


def load_mnist(config: DatasetConfig = MNIST_CONFIG) -> DatasetSplits:
    """Load MNIST's 10 digit classes with a deterministic validation split."""
    return load_dataset(config, _normalize_mnist)


def load_emnist(config: DatasetConfig = EMNIST_CONFIG) -> DatasetSplits:
    """Load EMNIST Balanced's 47 classes and normalize image orientation."""
    return load_dataset(config, _normalize_emnist)


def load_mnist_test(config: DatasetConfig = MNIST_CONFIG) -> tf.data.Dataset:
    """Load MNIST's official test split only."""
    return load_test_dataset(config, _normalize_mnist)


def load_emnist_test(config: DatasetConfig = EMNIST_CONFIG) -> tf.data.Dataset:
    """Load EMNIST Balanced's official test split only."""
    return load_test_dataset(config, _normalize_emnist)


def combine_datasets(
    datasets: list[tf.data.Dataset],
    batch_size: int,
    shuffle_buffer: int,
    training: bool,
) -> tf.data.Dataset:
    """Combine already-batched source datasets and rebatch them consistently."""
    if not datasets:
        raise ValueError("At least one dataset is required.")

    combined = datasets[0].unbatch()
    for dataset in datasets[1:]:
        combined = combined.concatenate(dataset.unbatch())
    if training:
        combined = combined.shuffle(shuffle_buffer, reshuffle_each_iteration=True)
    return combined.batch(batch_size).prefetch(1)
