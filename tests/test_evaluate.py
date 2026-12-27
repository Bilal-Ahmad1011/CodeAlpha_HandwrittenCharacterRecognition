import json
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

from src import evaluate
from src.config import (
    EMNIST_BALANCED_CLASS_NAMES,
    EMNIST_CONFIG,
    MNIST_CLASS_NAMES,
    MNIST_CONFIG,
)


def _synthetic_test_dataset():
    images = np.zeros((4, 28, 28, 1), dtype=np.float32)
    labels = np.asarray([0, 1, 1, 2], dtype=np.int32)
    return tf.data.Dataset.from_tensor_slices((images, labels)).batch(2)


class MockModel:
    def __init__(self, num_classes):
        self.output_shape = (None, num_classes)
        self._batch_index = 0

    def evaluate(self, dataset, verbose=0, return_dict=False):
        assert return_dict is True
        assert verbose == 0
        return {"loss": 0.4, "accuracy": 0.75}

    def __call__(self, images, training=False):
        assert training is False
        predictions = ([0, 2], [1, 2])[self._batch_index]
        self._batch_index += 1
        return np.eye(self.output_shape[-1], dtype=np.float32)[predictions]


@pytest.mark.parametrize(
    ("dataset_name", "config", "class_names", "expected_checkpoint"),
    (
        ("mnist", MNIST_CONFIG, MNIST_CLASS_NAMES, "mnist_cnn.keras"),
        (
            "emnist-balanced",
            EMNIST_CONFIG,
            EMNIST_BALANCED_CLASS_NAMES,
            "character_cnn.keras",
        ),
    ),
)
def test_evaluate_checkpoint_writes_metrics_and_matrix(
    monkeypatch,
    tmp_path,
    dataset_name,
    config,
    class_names,
    expected_checkpoint,
):
    observed = {}
    model = MockModel(len(class_names))
    dataset = _synthetic_test_dataset()
    custom_checkpoint = tmp_path / "custom_checkpoint.keras"

    def fake_load_model(path, dataset_name):
        observed["checkpoint"] = Path(path)
        observed["dataset_name"] = dataset_name
        return model

    def fake_load_test(received_config):
        observed["config"] = received_config
        return dataset

    monkeypatch.setattr(evaluate, "load_model", fake_load_model)
    monkeypatch.setitem(evaluate.TEST_DATASET_LOADERS, dataset_name, fake_load_test)
    monkeypatch.setattr(
        evaluate,
        "MODEL_PATHS",
        {
            "mnist": tmp_path / "mnist_cnn.keras",
            "emnist-balanced": tmp_path / "character_cnn.keras",
        },
    )

    results_dir = tmp_path / "results"
    report = evaluate.evaluate_checkpoint(
        dataset_name=dataset_name,
        checkpoint_path=custom_checkpoint,
        batch_size=2,
        results_dir=results_dir,
    )

    assert observed["checkpoint"] == custom_checkpoint
    assert observed["dataset_name"] == dataset_name
    assert observed["config"] == config.__class__(
        name=config.name,
        batch_size=2,
        shuffle_buffer=config.shuffle_buffer,
        validation_fraction=config.validation_fraction,
        seed=config.seed,
        tfds_name=config.tfds_name,
        class_names=config.class_names,
    )
    assert report["test_loss"] == pytest.approx(0.4)
    assert report["test_accuracy"] == pytest.approx(0.75)
    assert report["accuracy"] == pytest.approx(0.75)
    assert "precision" in report
    assert "recall" in report
    assert "f1_score" in report
    assert len(report["classification_report"]) >= len(class_names)
    assert len(report["confusion_matrix"]) == len(class_names)
    assert len(report["confusion_matrix"][0]) == len(class_names)
    assert report["num_examples"] == 4

    name = dataset_name.replace("-", "_")
    report_path = results_dir / f"{name}_evaluation.json"
    matrix_path = results_dir / f"{name}_confusion_matrix.png"
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved_report["dataset"] == dataset_name
    assert saved_report["checkpoint"] == str(custom_checkpoint)
    assert matrix_path.is_file()
    with Image.open(matrix_path) as matrix_image:
        assert matrix_image.format == "PNG"
        assert matrix_image.width > 0
        assert matrix_image.height > 0


def test_evaluate_model_rejects_empty_dataset():
    model = MockModel(len(MNIST_CLASS_NAMES))
    empty_dataset = tf.data.Dataset.from_tensor_slices(
        (np.zeros((0, 28, 28, 1), dtype=np.float32), np.zeros((0,), dtype=np.int32))
    ).batch(2)

    with pytest.raises(ValueError, match="no examples"):
        evaluate.evaluate_model(model, empty_dataset, MNIST_CLASS_NAMES)


def test_evaluate_checkpoint_rejects_invalid_dataset():
    with pytest.raises(ValueError, match="dataset_name"):
        evaluate.evaluate_checkpoint("unknown")


def test_evaluate_checkpoint_rejects_wrong_checkpoint_class_count(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        evaluate,
        "load_model",
        lambda path, dataset_name: MockModel(len(EMNIST_BALANCED_CLASS_NAMES)),
    )

    with pytest.raises(ValueError, match="must output 10 classes"):
        evaluate.evaluate_checkpoint("mnist", checkpoint_path=tmp_path / "model.keras")


def test_evaluate_checkpoint_reports_missing_checkpoint_without_loading_data(
    monkeypatch, tmp_path
):
    def missing_checkpoint(path, dataset_name):
        raise FileNotFoundError(f"Missing checkpoint: {path}")

    monkeypatch.setattr(evaluate, "load_model", missing_checkpoint)
    loader_called = False

    def unexpected_loader(config):
        nonlocal loader_called
        loader_called = True
        raise AssertionError("A missing model must be detected before loading data.")

    monkeypatch.setitem(evaluate.TEST_DATASET_LOADERS, "mnist", unexpected_loader)

    with pytest.raises(FileNotFoundError, match="Missing checkpoint"):
        evaluate.evaluate_checkpoint(
            "mnist", checkpoint_path=tmp_path / "missing.keras"
        )
    assert not loader_called


def test_cli_accepts_dataset_and_checkpoint_options(monkeypatch, tmp_path):
    observed = {}

    def fake_evaluation(**kwargs):
        observed.update(kwargs)
        return {}

    monkeypatch.setattr(evaluate, "evaluate_checkpoint", fake_evaluation)
    checkpoint = tmp_path / "model.keras"
    results_dir = tmp_path / "results"
    evaluate.main(
        [
            "--dataset",
            "mnist",
            "--checkpoint",
            str(checkpoint),
            "--batch-size",
            "16",
            "--results-dir",
            str(results_dir),
        ]
    )

    assert observed == {
        "dataset_name": "mnist",
        "checkpoint_path": checkpoint,
        "batch_size": 16,
        "results_dir": results_dir,
    }


def test_cli_gracefully_rejects_invalid_dataset(capsys):
    with pytest.raises(SystemExit) as error:
        evaluate.main(["--dataset", "invalid"])

    assert error.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
