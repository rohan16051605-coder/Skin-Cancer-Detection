import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = "skin_cancer_cnn.keras"   # put the trained model next to this file
IMG_SIZE = (224, 224)

st.set_page_config(page_title="Skin Cancer Detection", page_icon="🔬", layout="centered")


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


def predict(model, img: Image.Image) -> float:
    """Returns the probability that the lesion is malignant (0 to 1)."""
    img = img.convert("RGB").resize(IMG_SIZE)
    x = np.asarray(img, dtype="float32") / 255.0
    x = np.expand_dims(x, axis=0)
    return float(model.predict(x, verbose=0)[0][0])


# ---------- Page ----------
st.title("🔬 Skin Cancer Detection")
st.write(
    "Upload a close-up image of a skin lesion. A convolutional neural network "
    "trained on ~12,000 dermoscopic images classifies it as **Benign** or **Malignant** (melanoma)."
)

with st.sidebar:
    st.header("About")
    st.write(
        "End-semester project by **Rohan Ramesh** and **Suman Singh**.\n\n"
        "- Model: CNN (4 conv blocks, BatchNorm, GAP) built in TensorFlow/Keras\n"
        "- Input: 224×224 RGB image\n"
        "- Data: Kaggle melanoma cancer dataset (train/test split, 15% validation)"
    )
    threshold = st.slider("Decision threshold", 0.10, 0.90, 0.50, 0.05,
                          help="Probability above which an image is labelled Malignant. "
                               "Lower values catch more malignant cases but raise more false alarms.")

try:
    model = load_model()
except Exception as e:
    st.error(f"Couldn't load the model from `{MODEL_PATH}`. Train it with the notebook "
             f"and place the file next to app.py.\n\nDetails: {e}")
    st.stop()

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    img = Image.open(uploaded)
    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(img, caption="Uploaded image", use_container_width=True)
    with col2:
        with st.spinner("Analysing..."):
            p = predict(model, img)
        label = "Malignant" if p > threshold else "Benign"
        conf = p if label == "Malignant" else 1 - p

        if label == "Malignant":
            st.error(f"### Prediction: {label}")
        else:
            st.success(f"### Prediction: {label}")
        st.metric("Confidence", f"{conf:.1%}")
        st.progress(p, text=f"Malignant probability: {p:.1%}")

st.divider()
st.caption(
    "⚠️ This is a student machine-learning project for demonstration only. "
    "It is **not** a medical device and must not be used for diagnosis. "
    "If you're worried about a mole or skin spot, please see a dermatologist."
)
