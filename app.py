"""Animals-10 – Streamlit inference app.

Usage
-----
    streamlit run app.py

Requirements
------------
    pip install streamlit tensorflow pillow
"""

import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Animals-10 Classifier",
    page_icon="Animal",
    layout="centered",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { max-width: 720px; margin: auto; }
    .result-card {
        background: #f8f9fa;
        border-left: 4px solid #4C72B0;
        padding: .6rem 1rem;
        border-radius: 0 .4rem .4rem 0;
        margin-bottom: .4rem;
    }
</style>
""", unsafe_allow_html=True)

IMG_SIZE = (224, 224)
MODEL_PATH  = Path("best_model.keras")
INDICES_PATH = Path("class_indices.json")

# ── Load resources (cached) ───────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model …")
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_classes():
    idx_to_class = {v: k for k, v in json.loads(INDICES_PATH.read_text()).items()}
    return [idx_to_class[i] for i in range(len(idx_to_class))]

# ── UI ────────────────────────────────────────────────────────────────────────
st.title(" Animals-10 Classifier")
st.markdown(
    "Upload a photo of an animal and the model will predict which of the "
    "10 classes it belongs to."
)

if not MODEL_PATH.exists():
    st.error(
        f"`{MODEL_PATH}` not found. Run the notebook to completion first."
    )
    st.stop()

model   = load_model()
classes = load_classes()

uploaded = st.file_uploader(
    "Choose an image …",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="collapsed",
)

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, use_container_width=True)

    # Preprocess
    arr = np.array(img.resize(IMG_SIZE), dtype=np.float32)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr[np.newaxis])

    with st.spinner("Classifying …"):
        preds = model.predict(arr, verbose=0)[0]

    top5_idx  = np.argsort(preds)[::-1][:5]

    st.subheader("Top-5 predictions")
    for rank, idx in enumerate(top5_idx):
        label = classes[idx].replace("_", " ").title()
        prob  = preds[idx]
        bar_w = int(prob * 100)
        icon  = "🥇" if rank == 0 else "  "
        st.markdown(
            f"<div class='result-card'>"
            f"{icon} <b>{label}</b> &nbsp; {prob*100:.1f}%"
            f"<div style='height:6px;background:#4C72B0;width:{bar_w}%;border-radius:3px;margin-top:4px;'></div>"
            f"</div>",
            unsafe_allow_html=True,
        )

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Animals-10 Transfer Learning · TensorFlow / Keras")