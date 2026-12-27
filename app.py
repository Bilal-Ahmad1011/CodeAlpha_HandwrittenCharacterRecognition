"""Streamlit interface for handwritten digit and character recognition."""

from html import escape
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError
from streamlit_drawable_canvas import st_canvas

from src.models.inference import (
    DATASET_MODEL_PATHS,
    load_model,
    predict_character,
)

DATASET_OPTIONS = {
    "MNIST — digits 0–9": "mnist",
    "EMNIST Balanced — 47 classes": "emnist-balanced",
}
DATASET_DESCRIPTIONS = {
    "mnist": (
        "10 classes: handwritten digits from 0 to 9. Use this model when your "
        "image contains a single digit."
    ),
    "emnist-balanced": (
        "47 balanced classes: digits, uppercase letters, and the lowercase "
        "letters represented separately in EMNIST Balanced."
    ),
}

st.set_page_config(
    page_title="Handwritten Character Recognition",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #f4f7fb; }
    .block-container { max-width: 1180px; padding-top: 2rem; }
    [data-testid="stSidebar"] { background: #101a33; }
    [data-testid="stSidebar"] * { color: #eef3ff; }
    .hero {
        padding: 1.7rem 2rem;
        margin-bottom: 1.5rem;
        border-radius: 20px;
        color: white;
        background: linear-gradient(120deg, #172554, #4f46e5 70%, #7c3aed);
        box-shadow: 0 12px 32px rgba(49, 46, 129, .18);
    }
    .hero h1 { margin: 0 0 .45rem; color: white; font-size: 2.1rem; }
    .hero p { margin: 0; color: #e0e7ff; font-size: 1rem; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: white;
        border-color: #e4e9f2;
        border-radius: 16px;
        box-shadow: 0 5px 20px rgba(24, 39, 75, .05);
    }
    .prediction-card {
        background: linear-gradient(145deg, #eef2ff, #f5f3ff);
        border: 1px solid #dfe3ff;
        border-radius: 18px;
        text-align: center;
        padding: 1.4rem;
        margin: .6rem 0 1.2rem;
    }
    .prediction-label { font-size: 3.5rem; line-height: 1.1; font-weight: 750; color: #312e81; }
    .prediction-caption { color: #596579; margin-top: .35rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading recognition model...")
def get_model(dataset_name: str, model_path: str, modified_time_ns: int):
    """Cache each dataset model and refresh the cache when its checkpoint changes."""
    del modified_time_ns
    return load_model(Path(model_path), dataset_name=dataset_name)


def main() -> None:
    with st.sidebar:
        st.markdown("## ✍️ Character AI")
        st.markdown("Choose a model")
        dataset_label = st.selectbox(
            "Recognition model",
            tuple(DATASET_OPTIONS),
            label_visibility="collapsed",
        )
        dataset_name = DATASET_OPTIONS[dataset_label]
        st.markdown("### About the datasets")
        st.markdown(f"**MNIST**  \n{DATASET_DESCRIPTIONS['mnist']}")
        st.markdown(f"**EMNIST Balanced**  \n{DATASET_DESCRIPTIONS['emnist-balanced']}")
        st.divider()
        st.markdown("### How it works")
        st.markdown(
            "Your image is converted to grayscale, centered and resized to "
            "28 × 28 pixels. A trained CNN scores each class; the app displays "
            "the most likely result and its confidence."
        )
        st.caption("Images are processed locally by the selected model.")

    st.markdown(
        """
        <div class="hero">
          <h1>Handwritten Character Recognition</h1>
          <p>Turn a handwritten digit or character into a prediction in seconds.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    checkpoint = DATASET_MODEL_PATHS[dataset_name]
    checkpoint_available = checkpoint.is_file()
    if not checkpoint_available:
        training_command = (
            f"python -m src.train --dataset {dataset_name} --epochs 8 "
            "--batch-size 128"
        )
        st.info(
            f"No trained checkpoint was found for **{dataset_label}**. "
            f"Train it explicitly from the project folder with "
            f"`{training_command}`. The app will not train automatically."
        )

    input_column, prediction_column = st.columns([1.1, 0.9], gap="large")
    selected_image = None
    image_is_invalid = False
    with input_column:
        with st.container(border=True):
            st.subheader("1. Add your character")
            input_method = st.radio(
                "Input method",
                ("Upload image", "Draw character"),
                horizontal=True,
                label_visibility="collapsed",
            )

            if input_method == "Upload image":
                uploaded_file = st.file_uploader(
                    "Upload a handwritten character image",
                    type=("png", "jpg", "jpeg"),
                    help="Use a clear image containing one centered character.",
                )
                if uploaded_file is not None:
                    try:
                        with Image.open(uploaded_file) as opened_image:
                            preview_image = opened_image.convert("RGB")
                        st.image(
                            preview_image,
                            caption="Uploaded image",
                            use_container_width=True,
                        )
                        selected_image = uploaded_file.getvalue()
                    except (UnidentifiedImageError, OSError, ValueError) as error:
                        image_is_invalid = True
                        st.error(
                            "That image could not be opened. Try a valid PNG or "
                            f"JPEG. ({error})"
                        )
            else:
                canvas = st_canvas(
                    fill_color="rgba(255, 255, 255, 0)",
                    stroke_width=18,
                    stroke_color="#111827",
                    background_color="#FFFFFF",
                    height=280,
                    width=280,
                    drawing_mode="freedraw",
                    key="character_canvas",
                )
                if canvas.image_data is not None:
                    selected_image = canvas.image_data
                    st.caption("Draw one character in the canvas above.")

        predict_clicked = st.button(
            "Recognize character",
            type="primary",
            use_container_width=True,
            disabled=(
                selected_image is None
                or not checkpoint_available
                or image_is_invalid
            ),
        )

    with prediction_column:
        with st.container(border=True):
            st.subheader("2. Your prediction")
            if predict_clicked and selected_image is not None:
                try:
                    model = get_model(
                        dataset_name,
                        str(checkpoint),
                        checkpoint.stat().st_mtime_ns,
                    )
                    prediction = predict_character(
                        model,
                        selected_image,
                        dataset_name=dataset_name,
                    )
                except FileNotFoundError as error:
                    st.warning(f"Model checkpoint not available: {error}")
                except ValueError as error:
                    st.warning(str(error))
                except (OSError, RuntimeError) as error:
                    st.error(f"Could not run prediction: {error}")
                else:
                    st.markdown(
                        f"""
                        <div class="prediction-card">
                          <div class="prediction-caption">Predicted character</div>
                          <div class="prediction-label">{escape(prediction.predicted_character)}</div>
                          <div class="prediction-caption">
                            {prediction.confidence:.1%} confidence
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.markdown("**Top 3 predictions**")
                    for rank, (label, probability) in enumerate(
                        prediction.top_predictions, start=1
                    ):
                        st.progress(
                            probability,
                            text=f"{rank}. {label}  ·  {probability:.1%}",
                        )
            else:
                st.markdown(
                    "<p class='prediction-caption'>Your prediction and confidence "
                    "scores will appear here after you add an image.</p>",
                    unsafe_allow_html=True,
                )

    st.caption(
        "For best results, use a single dark character on a plain, light background."
    )


if __name__ == "__main__":
    main()
