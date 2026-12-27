"""Streamlit interface for the EcoType forest-cover classifier.

Run from the project folder after training: streamlit run app.py
"""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from feature_engineering import RAW_NUMERIC_COLUMNS, CATEGORICAL_COLUMNS

st.set_page_config(page_title="EcoType | Forest Cover Predictor", page_icon="🌲", layout="wide")

ARTIFACT_PATH = Path(__file__).resolve().parent / "forest_cover_model.pkl"

@st.cache_resource
def load_artifact(path: str):
    return joblib.load(path)

st.title("🌲 EcoType: Forest Cover Type Prediction")
st.write(
    "Enter terrain, distance, hillshade, wilderness-area, and soil information. "
    "The saved machine-learning pipeline will estimate the most likely forest cover type."
)

if not ARTIFACT_PATH.exists():
    st.error("Model artifact not found. Run the Colab notebook through the final save/download cell, then place forest_cover_model.pkl beside app.py.")
    st.stop()

artifact = load_artifact(str(ARTIFACT_PATH))
model = artifact["model"]
label_encoder = artifact["label_encoder"]
metadata = artifact.get("metadata", {})

def pick_meta(key, default):
    return metadata.get(key, default)

numeric_defaults = pick_meta("numeric_defaults", {})
numeric_min = pick_meta("numeric_min", {})
numeric_max = pick_meta("numeric_max", {})
wilderness_values = pick_meta("wilderness_values", [1, 2, 3, 4])
soil_values = pick_meta("soil_values", list(range(1, 41)))

st.subheader("1. Terrain and distance features")
left, right = st.columns(2)
input_values = {}
for i, column in enumerate(RAW_NUMERIC_COLUMNS):
    container = left if i % 2 == 0 else right
    default = float(numeric_defaults.get(column, 0))
    low = float(numeric_min.get(column, min(default, 0)))
    high = float(numeric_max.get(column, max(default, 1000)))
    # Keep bounds valid for datasets where a column has a single observed value.
    if low >= high:
        low, high = low - 1.0, high + 1.0
    input_values[column] = container.number_input(
        column.replace("_", " "), min_value=low, max_value=high,
        value=min(max(default, low), high), step=1.0, format="%.0f",
        help="Use the same units and definitions as the project dataset.",
    )

st.subheader("2. Wilderness and soil categories")
cat_left, cat_right = st.columns(2)
input_values["Wilderness_Area"] = cat_left.selectbox(
    "Wilderness Area", options=[int(v) for v in wilderness_values], index=0,
    help="Choose the dataset's numeric wilderness-area category."
)
input_values["Soil_Type"] = cat_right.selectbox(
    "Soil Type", options=[int(v) for v in soil_values], index=0,
    help="Choose the dataset's numeric soil-type category."
)

if st.button("Predict forest cover type", type="primary", use_container_width=True):
    row = pd.DataFrame([input_values])
    predicted_code = int(model.predict(row)[0])
    # Inverse-transform the encoded model target to its original label.
    predicted_label = label_encoder.inverse_transform([predicted_code])[0]
    st.success(f"Predicted forest cover type: **{predicted_label}**")
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(row)[0]
        probability_frame = pd.DataFrame({
            "Forest cover type": label_encoder.inverse_transform(model.classes_.astype(int)),
            "Estimated probability": probabilities,
        }).sort_values("Estimated probability", ascending=False)
        st.subheader("Estimated class probabilities")
        st.dataframe(probability_frame.style.format({"Estimated probability": "{:.1%}"}), use_container_width=True, hide_index=True)
        st.bar_chart(probability_frame.set_index("Forest cover type")["Estimated probability"])
    st.caption("Predictions depend on the dataset and training setup; validate with domain expertise before real-world forestry decisions.")

with st.expander("About this model"):
    st.write("The classifier uses the original 12 input fields plus derived hydrology-distance and hillshade features. Distance skewness is reduced with log transforms; categorical fields are one-hot encoded inside the saved pipeline.")
    if metadata.get("selected_model"):
        st.write(f"Selected model: **{metadata['selected_model']}**")
    if metadata.get("test_accuracy") is not None:
        st.write(f"Held-out test accuracy: **{metadata['test_accuracy']:.3f}**")
    if metadata.get("test_macro_f1") is not None:
        st.write(f"Held-out macro-F1: **{metadata['test_macro_f1']:.3f}**")
