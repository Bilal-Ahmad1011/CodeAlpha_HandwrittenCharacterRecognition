"""Shared project paths and dataset configuration."""

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
MODEL_PATH = MODELS_DIR / "character_cnn.keras"
MNIST_MODEL_PATH = MODELS_DIR / "mnist_cnn.keras"
INPUT_SHAPE = (28, 28, 1)

# EMNIST Balanced labels follow emnist-balanced-mapping.txt in the dataset
# archive: digits, uppercase letters, then 11 distinguishable lowercase.
MNIST_CLASS_NAMES = tuple("0123456789")
EMNIST_BALANCED_CLASS_NAMES = tuple(
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"
)
MNIST_NUM_CLASSES = len(MNIST_CLASS_NAMES)
EMNIST_BALANCED_NUM_CLASSES = len(EMNIST_BALANCED_CLASS_NAMES)
CLASS_NAMES = EMNIST_BALANCED_CLASS_NAMES
NUM_CLASSES = EMNIST_BALANCED_NUM_CLASSES


@dataclass(frozen=True)
class DatasetConfig:
    """Resource and split settings for an image dataset."""

    name: str
    batch_size: int = 128
    shuffle_buffer: int = 8192
    validation_fraction: float = 0.1
    seed: int = 42
    tfds_name: str | None = None
    class_names: tuple[str, ...] = ()


MNIST_CONFIG = DatasetConfig(
    name="mnist",
    tfds_name="mnist",
    class_names=MNIST_CLASS_NAMES,
)
EMNIST_CONFIG = DatasetConfig(
    name="emnist-balanced",
    tfds_name="emnist/balanced",
    class_names=EMNIST_BALANCED_CLASS_NAMES,
)
