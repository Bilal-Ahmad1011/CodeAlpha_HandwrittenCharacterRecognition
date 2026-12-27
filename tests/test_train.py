import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import tensorflow as tf

from src.config import (
    EMNIST_BALANCED_CLASS_NAMES,
    EMNIST_CONFIG,
    MNIST_CLASS_NAMES,
    MNIST_CONFIG,
)
from src.data.datasets import DatasetSplits
from src import train


@pytest.mark.parametrize(
    ("dataset_name", "config", "loader_name", "class_names", "expected_model_name"),
    (
        ("mnist", MNIST_CONFIG, "load_mnist", MNIST_CLASS_NAMES, "mnist_cnn.keras"),
        (
            "emnist-balanced",
            EMNIST_CONFIG,
            "load_emnist",
            EMNIST_BALANCED_CLASS_NAMES,
            "character_cnn.keras",
        ),
    ),
)
def test_train_model_wires_selected_dataset_callbacks_and_history(
    monkeypatch,
    tmp_path,
    dataset_name,
    config,
    loader_name,
    class_names,
    expected_model_name,
):
    observed = {}
    marker = object()
    splits = DatasetSplits(marker, marker, marker, class_names)

    def fake_loader(received_config):
        observed["config"] = received_config
        return splits

    class FakeModel:
        def fit(self, train_data, **kwargs):
            observed["train_data"] = train_data
            observed["fit_kwargs"] = kwargs
            return SimpleNamespace(
                history={
                    "loss": [1.0, 0.5],
                    "accuracy": [0.6, 0.8],
                    "val_loss": [0.9, 0.4],
                    "val_accuracy": [0.7, 0.85],
                },
                epoch=[0, 1],
            )

    model = FakeModel()

    def fake_build(**kwargs):
        observed["build_kwargs"] = kwargs
        return model

    monkeypatch.setattr(train, loader_name, fake_loader)
    monkeypatch.setattr(train, "build_cnn", fake_build)
    monkeypatch.setattr(train, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(train, "MODEL_PATH", tmp_path / "character_cnn.keras")

    result = train.train_model(
        dataset_name=dataset_name,
        epochs=3,
        batch_size=16,
        patience=1,
    )

    assert result is model
    assert observed["config"] == replace(config, batch_size=16)
    assert observed["build_kwargs"] == {"num_classes": len(class_names)}
    assert observed["train_data"] is marker
    fit_kwargs = observed["fit_kwargs"]
    assert fit_kwargs["validation_data"] is marker
    assert fit_kwargs["epochs"] == 3
    assert fit_kwargs["verbose"] == 1
    checkpoint, early_stopping = fit_kwargs["callbacks"]
    assert checkpoint.filepath.endswith(expected_model_name)
    assert checkpoint.save_best_only is True
    assert checkpoint.monitor == "val_accuracy"
    assert early_stopping.patience == 1
    assert early_stopping.restore_best_weights is True

    history_path = train._history_path(dataset_name)
    report = json.loads(history_path.read_text(encoding="utf-8"))
    assert report["dataset"] == dataset_name
    assert report["epochs_completed"] == 2
    assert report["history"]["accuracy"] == [0.6, 0.8]
    assert report["history"]["val_loss"] == [0.9, 0.4]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    (
        ({"dataset_name": "unknown"}, "dataset_name"),
        ({"epochs": 0}, "epochs"),
        ({"batch_size": 0}, "batch_size"),
        ({"patience": -1}, "patience"),
    ),
)
def test_train_model_rejects_invalid_options(kwargs, message):
    with pytest.raises(ValueError, match=message):
        train.train_model(**kwargs)


def test_cli_passes_selected_dataset_and_training_options(monkeypatch):
    observed = {}

    def fake_train_model(**kwargs):
        observed.update(kwargs)

    monkeypatch.setattr(train, "train_model", fake_train_model)

    train.main(
        [
            "--dataset",
            "mnist",
            "--epochs",
            "4",
            "--batch-size",
            "32",
            "--patience",
            "1",
        ]
    )

    assert observed == {
        "dataset_name": "mnist",
        "epochs": 4,
        "batch_size": 32,
        "patience": 1,
    }
