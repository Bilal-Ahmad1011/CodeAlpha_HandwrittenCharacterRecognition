# Handwritten Character Recognition

A Streamlit application that recognizes a single handwritten digit or character using compact TensorFlow/Keras CNNs trained on MNIST (10 classes) and EMNIST Balanced (47 classes).

## Features

- Choose digit recognition (MNIST) or character recognition (EMNIST Balanced).
- Draw a character or upload PNG/JPG/JPEG; view the prediction and top confidence scores.
- Train and evaluate compact CNNs for digit and character recognition.
- Modular data, preprocessing, model, training, evaluation, and inference code.

## Technologies

Python 3.10–3.12, TensorFlow/Keras, TensorFlow Datasets, Streamlit, Pillow, NumPy, and scikit-learn.

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Execution

TensorFlow Datasets loads `mnist` and `emnist/balanced`, downloads them on first
load, and stores the files under `data/tensorflow_datasets/`.

Train the model:

```powershell
python -m src.train --dataset mnist --epochs 8 --batch-size 128
python -m src.train --dataset emnist-balanced --epochs 8 --batch-size 128
```

Evaluate a trained model on its official test split:

```powershell
python -m src.evaluate --dataset mnist
python -m src.evaluate --dataset emnist-balanced
```

Start the application:

```powershell
streamlit run app.py
```

Select a dataset in the sidebar, upload an image or draw one character, then
choose **Recognize character**. The app does not train models automatically.

## Application Screenshot

![Handwritten Character Recognition home page](screenshots/handwritten-character-recognition-emnist.png)
