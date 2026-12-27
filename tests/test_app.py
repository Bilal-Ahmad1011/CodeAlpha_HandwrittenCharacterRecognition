from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.models.inference import DATASET_MODEL_PATHS

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def _use_missing_checkpoints(monkeypatch, tmp_path):
    for dataset_name in DATASET_MODEL_PATHS:
        monkeypatch.setitem(
            DATASET_MODEL_PATHS,
            dataset_name,
            tmp_path / f"{dataset_name}.keras",
        )


def test_app_shows_dataset_selection_and_missing_model_without_training(
    monkeypatch, tmp_path
):
    _use_missing_checkpoints(monkeypatch, tmp_path)
    app = AppTest.from_file(str(APP_PATH)).run()

    assert any(
        "Handwritten Character Recognition" in element.value for element in app.markdown
    )
    assert app.selectbox[0].label == "Recognition model"
    assert app.file_uploader[0].label == "Upload a handwritten character image"
    assert any("will not train automatically" in element.value for element in app.info)
    assert not app.exception


def test_app_dataset_picker_supports_both_models(monkeypatch, tmp_path):
    _use_missing_checkpoints(monkeypatch, tmp_path)
    app = AppTest.from_file(str(APP_PATH)).run()
    app.selectbox[0].select("MNIST — digits 0–9").run()

    assert "MNIST — digits 0–9" in app.selectbox[0].options
    assert not app.exception
