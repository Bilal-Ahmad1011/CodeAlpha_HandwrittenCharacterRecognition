"""Evaluate saved character CNNs and write metric and confusion-matrix reports."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.config import (
    EMNIST_CONFIG,
    MNIST_CONFIG,
    MNIST_MODEL_PATH,
    MODEL_PATH,
    RESULTS_DIR,
    DatasetConfig,
)
from src.data.datasets import load_emnist_test, load_mnist_test
from src.models.inference import load_model

DATASET_CONFIGS = {
    "mnist": MNIST_CONFIG,
    "emnist-balanced": EMNIST_CONFIG,
}
TEST_DATASET_LOADERS = {
    "mnist": load_mnist_test,
    "emnist-balanced": load_emnist_test,
}
MODEL_PATHS = {
    "mnist": MNIST_MODEL_PATH,
    "emnist-balanced": MODEL_PATH,
}


def evaluate_model(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    class_names: tuple[str, ...],
) -> dict[str, Any]:
    """Evaluate test loss and classification metrics without retaining logits."""
    if len(class_names) < 2:
        raise ValueError("At least two class names are required.")

    test_metrics = model.evaluate(dataset, verbose=0, return_dict=True)
    if "loss" not in test_metrics or "accuracy" not in test_metrics:
        raise ValueError("The model must report loss and accuracy during evaluation.")

    true_batches = []
    predicted_batches = []
    for images, labels in dataset:
        outputs = np.asarray(model(images, training=False))
        batch_labels = np.asarray(labels).reshape(-1)
        if outputs.ndim != 2 or outputs.shape != (
            batch_labels.size,
            len(class_names),
        ):
            raise ValueError(
                f"Model predictions must have shape "
                f"(batch_size, {len(class_names)}); received {outputs.shape}."
            )
        if np.any(batch_labels < 0) or np.any(batch_labels >= len(class_names)):
            raise ValueError("Test labels fall outside the configured class range.")
        true_batches.append(batch_labels.astype(np.int64, copy=False))
        predicted_batches.append(np.argmax(outputs, axis=1))

    if not true_batches:
        raise ValueError("The test dataset contains no examples.")

    true_labels = np.concatenate(true_batches)
    predicted_labels = np.concatenate(predicted_batches)
    label_indices = list(range(len(class_names)))
    precision, recall, f1_score, _ = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=label_indices,
        average="macro",
        zero_division=0,
    )
    report = classification_report(
        true_labels,
        predicted_labels,
        labels=label_indices,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        true_labels, predicted_labels, labels=label_indices
    )
    accuracy = float(test_metrics["accuracy"])
    return {
        "test_loss": float(test_metrics["loss"]),
        "test_accuracy": accuracy,
        "accuracy": accuracy,
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1_score),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "num_examples": int(true_labels.size),
    }


def save_evaluation_report(report: dict[str, Any], output_path: Path) -> None:
    """Write an evaluation report as readable JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def save_confusion_matrix_image(
    matrix: list[list[int]],
    class_names: tuple[str, ...],
    output_path: Path,
) -> None:
    """Render a labeled confusion-matrix heatmap using Pillow."""
    values = np.asarray(matrix)
    class_count = len(class_names)
    if values.shape != (class_count, class_count):
        raise ValueError("Confusion matrix shape must match the class-name count.")

    cell_size = 36 if class_count <= 12 else 18
    left_margin, top_margin, bottom_margin = 72, 42, 78
    image_width = left_margin + class_count * cell_size + 16
    image_height = top_margin + class_count * cell_size + bottom_margin
    image = Image.new("RGB", (image_width, image_height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    maximum = max(1, int(values.max()))

    draw.text(
        (left_margin, 14),
        "Confusion Matrix - true rows, predicted columns",
        fill="black",
        font=font,
    )
    for row in range(class_count):
        y0 = top_margin + row * cell_size
        draw.text(
            (left_margin - 18, y0 + (cell_size - 10) // 2),
            class_names[row],
            fill="black",
            font=font,
        )
        for column in range(class_count):
            x0 = left_margin + column * cell_size
            ratio = float(values[row, column]) / maximum
            shade = int(255 - 175 * ratio)
            fill = (shade, int(shade + 12 * ratio), 255)
            draw.rectangle(
                (x0, y0, x0 + cell_size - 1, y0 + cell_size - 1),
                fill=fill,
                outline=(220, 220, 220),
            )
            if class_count <= 12:
                count = str(int(values[row, column]))
                bounds = draw.textbbox((0, 0), count, font=font)
                text_width = bounds[2] - bounds[0]
                text_height = bounds[3] - bounds[1]
                draw.text(
                    (
                        x0 + (cell_size - text_width) // 2,
                        y0 + (cell_size - text_height) // 2 - bounds[1],
                    ),
                    count,
                    fill="black",
                    font=font,
                )

    label_y = top_margin + class_count * cell_size + 6
    for column, class_name in enumerate(class_names):
        bounds = draw.textbbox((0, 0), class_name, font=font)
        text_width = bounds[2] - bounds[0]
        x = left_margin + column * cell_size + (cell_size - text_width) // 2
        draw.text((x, label_y), class_name, fill="black", font=font)
    draw.text((left_margin, image_height - 18), "Predicted class", fill="black", font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def evaluate_checkpoint(
    dataset_name: str,
    checkpoint_path: Path | None = None,
    batch_size: int = 128,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Load a checkpoint, evaluate its dataset's official test split, and save outputs."""
    if dataset_name not in DATASET_CONFIGS:
        raise ValueError("dataset_name must be 'mnist' or 'emnist-balanced'.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    config: DatasetConfig = DATASET_CONFIGS[dataset_name]
    checkpoint = Path(checkpoint_path or MODEL_PATHS[dataset_name])
    model = load_model(checkpoint, dataset_name=dataset_name)
    expected_classes = len(config.class_names)
    output_shape = model.output_shape
    if not output_shape or output_shape[-1] != expected_classes:
        raise ValueError(
            f"Checkpoint for {dataset_name} must output {expected_classes} classes; "
            f"received output shape {output_shape}."
        )

    test_dataset = TEST_DATASET_LOADERS[dataset_name](
        replace(config, batch_size=batch_size)
    )
    report = evaluate_model(model, test_dataset, config.class_names)

    name = dataset_name.replace("-", "_")
    report_path = results_dir / f"{name}_evaluation.json"
    matrix_path = results_dir / f"{name}_confusion_matrix.png"
    report.update(
        {
            "dataset": dataset_name,
            "checkpoint": str(checkpoint),
            "class_names": list(config.class_names),
            "confusion_matrix_image": str(matrix_path),
        }
    )
    save_evaluation_report(report, report_path)
    save_confusion_matrix_image(
        report["confusion_matrix"], config.class_names, matrix_path
    )
    print(f"{config.name} test loss: {report['test_loss']:.4f}")
    print(f"{config.name} test accuracy: {report['test_accuracy']:.4f}")
    print(f"Precision (macro): {report['precision']:.4f}")
    print(f"Recall (macro): {report['recall']:.4f}")
    print(f"F1-score (macro): {report['f1_score']:.4f}")
    print(f"Evaluation report: {report_path}")
    print(f"Confusion matrix: {matrix_path}")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=tuple(DATASET_CONFIGS),
        default="emnist-balanced",
        help="Dataset corresponding to the checkpoint (default: emnist-balanced).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Model checkpoint path; defaults to the project's dataset checkpoint.",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory for JSON metrics and confusion-matrix image.",
    )
    arguments = parser.parse_args(argv)
    try:
        evaluate_checkpoint(
            dataset_name=arguments.dataset,
            checkpoint_path=arguments.checkpoint,
            batch_size=arguments.batch_size,
            results_dir=arguments.results_dir,
        )
    except (OSError, ValueError, RuntimeError, tf.errors.OpError) as error:
        parser.exit(2, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
