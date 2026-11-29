from pathlib import Path
import json

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "trained_model" / "plant_disease_prediction_model.h5"
CLASS_INDICES_PATH = BASE_DIR / "class_indices.json"
IMAGE_SIZE = (224, 224)

st.set_page_config(page_title="Plant Disease Classifier", page_icon="🌿")
st.title("🌿 Plant Disease Classifier")
st.write("Upload a plant leaf image to predict its disease category.")


@st.cache_resource
def load_model(model_path: str):
    return tf.keras.models.load_model(model_path)


def load_class_indices(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        raw_mapping = json.load(file)
    # JSON object keys are strings; normalize them to integer class indices.
    return {int(index): name for index, name in raw_mapping.items()}


def preprocess_image(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize(IMAGE_SIZE)
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(image_array, axis=0)


missing_files = [path for path in (MODEL_PATH, CLASS_INDICES_PATH) if not path.is_file()]
if missing_files:
    st.error("The application is missing required model files:")
    for path in missing_files:
        st.code(str(path.relative_to(BASE_DIR)))
    st.info(
        "Run the training notebook to generate the model and class_indices.json. "
        "See the README for the required locations."
    )
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
    class_indices = load_class_indices(CLASS_INDICES_PATH)
except Exception as error:
    st.error(f"Could not load the model files: {error}")
    st.stop()

uploaded_image = st.file_uploader(
    "Choose a leaf image", type=["jpg", "jpeg", "png"]
)

if uploaded_image is not None:
    try:
        image = Image.open(uploaded_image).convert("RGB")
        st.image(image, caption="Uploaded leaf image", width=300)

        if st.button("Classify", type="primary"):
            input_array = preprocess_image(image)
            predictions = model.predict(input_array, verbose=0)
            predicted_index = int(np.argmax(predictions, axis=1)[0])
            predicted_name = class_indices.get(predicted_index)

            if predicted_name is None:
                st.error(f"No class name found for model output index {predicted_index}.")
            else:
                st.success(f"Prediction: {predicted_name.replace('___', ' — ').replace('_', ' ')}")
    except (UnidentifiedImageError, OSError):
        st.error("The uploaded file could not be read as an image. Please try another image.")
