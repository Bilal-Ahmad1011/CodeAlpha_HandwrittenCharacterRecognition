"""Train the character CNN on MNIST or EMNIST Balanced."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import tensorflow as tf

from src.config import (
    EMNIST_CONFIG,
    MODEL_PATH,
    MODELS_DIR,
    MNIST_CONFIG,
)
from src.data.datasets import DatasetSplits, load_emnist, load_mnist
from src.models.cnn import build_cnn

DATASET_CONFIGS = {
    "mnist": MNIST_CONFIG,
    "emnist-balanced": EMNIST_CONFIG,
}


def _model_path(dataset_name: str) -> Path:
    if dataset_name == "mnist":
        return MODELS_DIR / "mnist_cnn.keras"
    return MODEL_PATH


def _history_path(dataset_name: str) -> Path:
    history_name = dataset_name.replace("-", "_")
    return MODELS_DIR / f"{history_name}_history.json"


def _save_training_history(
    history: Any, dataset_name: str, output_path: Path
) -> None:
    metrics = history.history
    required_metrics = ("loss", "accuracy", "val_loss", "val_accuracy")
    missing_metrics = [name for name in required_metrics if name not in metrics]
    if missing_metrics:
        raise ValueError(
            "Training history is missing required metrics: "
            + ", ".join(missing_metrics)
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": dataset_name,
        "epochs_completed": len(history.epoch),
        "epoch": [int(epoch) for epoch in history.epoch],
        "history": {
            name: [float(value) for value in values]
            for name, values in metrics.items()
        },
    }
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def train_model(
    dataset_name: str = "emnist-balanced",
    epochs: int = 8,
    batch_size: int = 128,
    patience: int = 2,
) -> tf.keras.Model:
    """Train one dataset model, checkpoint its best validation score, and save history."""
    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(
            "dataset_name must be 'mnist' or 'emnist-balanced'."
        )
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if patience < 0:
        raise ValueError("patience cannot be negative.")

    dataset_config = replace(DATASET_CONFIGS[dataset_name], batch_size=batch_size)
    dataset_loader = load_mnist if dataset_name == "mnist" else load_emnist
    model_path = _model_path(dataset_name)
    history_path = _history_path(dataset_name)

    print(
        f"Loading {dataset_config.name} data "
        f"(batch size {batch_size}, seed {dataset_config.seed})..."
    )
    try:
        splits: DatasetSplits = dataset_loader(dataset_config)
        model = build_cnn(num_classes=len(splits.class_names))

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=model_path,
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                mode="max",
                patience=patience,
                restore_best_weights=True,
                verbose=1,
            ),
        ]
        print(
            f"Training {dataset_config.name} for up to {epochs} epochs "
            "with validation and early stopping..."
        )
        history = model.fit(
            splits.train,
            validation_data=splits.validation,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1,
        )
        _save_training_history(history, dataset_name, history_path)
    except (OSError, ValueError, tf.errors.OpError) as error:
        raise RuntimeError(
            f"Training {dataset_config.name} failed: {error}"
        ) from error

    print(f"Best model checkpoint: {model_path}")
    print(f"Training history: {history_path}")
    return model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=tuple(DATASET_CONFIGS),
        default="emnist-balanced",
        help="Dataset/model to train (default: emnist-balanced).",
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--patience",
        type=int,
        default=2,
        help="Early-stopping epochs without validation accuracy improvement.",
    )
    arguments = parser.parse_args(argv)
    train_model(
        dataset_name=arguments.dataset,
        epochs=arguments.epochs,
        batch_size=arguments.batch_size,
        patience=arguments.patience,
    )


if __name__ == "__main__":
    main()
