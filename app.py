"""Interactive Streamlit interface for the trained Fashion-MNIST model."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st
from matplotlib import colormaps

from fashion_cnn import CLASS_NAMES
from fashion_cnn.data import preprocess_image

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "fashion_cnn.keras"

st.set_page_config(page_title="FashionVision | CNN Classifier",
                   page_icon="👕", layout="wide")
st.markdown("""
<style>
.block-container{max-width:1240px;padding-top:2.2rem;padding-bottom:3rem}
.hero{padding:2.1rem 2.3rem;border:1px solid #40385d;border-radius:22px;
background:linear-gradient(125deg,#25214a 0%,#181830 72%);margin-bottom:1.3rem}
.hero h1{font-size:2.65rem;letter-spacing:-.045em;line-height:1.12;
margin:0 0 .6rem;color:#fff}
.hero p{color:#c3bddc;max-width:700px;font-size:1.06rem;margin:0}
.eyebrow{font-size:.71rem;font-weight:700;letter-spacing:.16em;color:#bdb1ff;
margin-bottom:.65rem}
[data-testid="stMetric"]{background:#1b192e;border:1px solid #3c3555;
padding:1rem;border-radius:14px}
.stProgress>div>div>div>div{background:#a89cff}
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:16px}
</style>
<div class="hero"><div class="eyebrow">FASHIONVISION · IMAGE CLASSIFICATION</div>
<h1>Recognize fashion.<br>Understand the prediction.</h1>
<p>A residual convolutional neural network for 10 Fashion-MNIST categories,
with class probabilities, visual explanations and held-out evaluation.</p></div>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model(path, modified):
    import tensorflow as tf
    return tf.keras.models.load_model(path, compile=False)


@st.cache_data(show_spinner="Loading Fashion-MNIST…")
def get_examples():
    from tensorflow.keras.datasets import fashion_mnist
    (_, _), (images, labels) = fashion_mnist.load_data()
    return images, labels


def show_image_array(arr, width=240):
    pixels = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    img = Image.fromarray(pixels).resize((280, 280), Image.Resampling.NEAREST)
    st.image(img, width=width)


with st.sidebar:
    st.subheader("FashionVision")
    page = st.radio("Workspace", ["Predict", "Evaluation", "About the model"])
    st.divider()
    st.caption("MODEL STATUS")
    if MODEL_PATH.is_file():
        st.success("Trained checkpoint available")
    else:
        st.warning("Awaiting a trained checkpoint")
    st.caption("Input: 28 × 28 grayscale · 10 classes")
    st.caption("Fashion-MNIST · TensorFlow / Keras")

if page == "Predict":
    st.subheader("Explore a prediction")
    left, right = st.columns([1, 1.1], gap="large")
    batch = None
    truth = None
    with left:
        with st.container(border=True):
            source = st.radio("Image source", ["Upload an image", "Fashion-MNIST test example"],
                              horizontal=True)
            if source == "Upload an image":
                uploaded = st.file_uploader("Choose a single fashion item",
                                             type=["png", "jpg", "jpeg", "webp"])
                inversion = st.selectbox("Background correction", ["Auto", "Invert", "Keep"])
                if uploaded is not None:
                    try:
                        img = Image.open(uploaded)
                        if img.width * img.height > 20_000_000:
                            raise ValueError("Please upload an image below 20 megapixels.")
                        batch = preprocess_image(img, {"Auto":"auto", "Invert":"yes",
                                                       "Keep":"no"}[inversion])
                        st.caption("Preprocessed model input")
                        show_image_array(batch[0, :, :, 0])
                    except (ValueError, OSError, UnidentifiedImageError,
                            Image.DecompressionBombError) as exc:
                        st.error(f"Could not prepare this image: {exc}")
                st.caption("Use one centered item and a plain, contrasting background. "
                           "Ordinary photos may not resemble the training data.")
            else:
                try:
                    images, labels = get_examples()
                    category = st.selectbox("True test category", CLASS_NAMES)
                    indices = np.flatnonzero(labels == CLASS_NAMES.index(category))
                    example_idx = st.number_input("Example number", min_value=0,
                                                 max_value=int(len(indices) - 1), value=0)
                    idx = indices[int(example_idx)]
                    batch = images[idx][None, ..., None].astype(np.float32) / 255
                    truth = CLASS_NAMES[int(labels[idx])]
                    show_image_array(batch[0, :, :, 0])
                    st.caption(f"Ground-truth label: {truth}")
                except Exception as exc:
                    st.error(f"Dataset unavailable: {exc}")
        run = st.button("Classify image", type="primary", use_container_width=True,
                        disabled=(batch is None or not MODEL_PATH.is_file()))
    if not MODEL_PATH.is_file():
        with right:
            with st.container(border=True):
                st.subheader("Prediction is not available yet")
                st.write("Train the packaged CNN to create its model checkpoint. "
                         "No placeholder prediction or accuracy is shown.")
                st.code("python train.py", language="bash")
                st.caption("The saved checkpoint must be in artifacts/fashion_cnn.keras.")
    elif run and batch is not None:
        try:
            model = get_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
            with st.spinner("Running CNN inference…"):
                probs = model.predict(batch, verbose=0)[0]
            order = np.argsort(probs)[::-1]
            best = int(order[0])
            with right:
                with st.container(border=True):
                    st.caption("PREDICTED CATEGORY")
                    st.title(CLASS_NAMES[best])
                    st.metric("Model confidence", f"{probs[best]:.1%}")
                    if truth is not None:
                        if truth == CLASS_NAMES[best]:
                            st.success("Matches the test label")
                        else:
                            st.warning(f"Does not match the test label: {truth}")
                    st.markdown("**Top 3 predictions**")
                    for index in order[:3]:
                        st.write(f"{CLASS_NAMES[index]} · {probs[index]:.1%}")
                        st.progress(float(np.clip(probs[index], 0, 1)))
                    if probs[best] < 0.65:
                        st.caption("Low model confidence: inspect the input and alternative classes.")
                with st.expander("All 10 class probabilities"):
                    st.dataframe(pd.DataFrame({
                        "Category": [CLASS_NAMES[i] for i in order],
                        "Probability": [f"{probs[i]:.2%}" for i in order]
                    }), hide_index=True, use_container_width=True)
            from fashion_cnn.model import gradcam
            st.subheader("What influenced the classification?")
            heat = gradcam(model, batch, best)
            heat_image = Image.fromarray(np.uint8(np.clip(heat, 0, 1) * 255))
            resized = np.asarray(heat_image.resize((28, 28), Image.Resampling.BILINEAR)) / 255.0
            colored = colormaps["magma"](resized)[..., :3]
            gray = np.repeat(batch[0], 3, axis=-1)
            overlay = np.clip(0.57 * gray + 0.43 * colored, 0, 1)
            c1, c2, c3 = st.columns([1, 1, 1])
            with c1:
                st.caption("Original model input")
                show_image_array(batch[0, :, :, 0], 200)
            with c2:
                st.caption("Grad-CAM activation")
                st.image(Image.fromarray(np.uint8(colored*255)).resize((200, 200)), width=200)
            with c3:
                st.caption("Activation overlay")
                st.image(Image.fromarray(np.uint8(overlay*255)).resize((200, 200)), width=200)
            st.caption("Grad-CAM highlights spatial features associated with the selected "
                       "class, not causal evidence or exact object segmentation. "
                       "Softmax confidence is not a calibrated guarantee.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
    else:
        with right:
            with st.container(border=True):
                st.subheader("Ready to classify")
                st.write("Select an example or upload an image, then choose Classify image.")

elif page == "Evaluation":
    st.subheader("Test-set evaluation")
    metrics_path = ARTIFACTS / "metrics.json"
    if not metrics_path.is_file():
        st.info("No evaluation has been generated. Train with python train.py to generate "
                "real metrics, class reports, and diagnostic charts.")
    else:
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics.get("subset_run"):
                st.warning("Debug run: these metrics use a subset configuration and are "
                           "not final benchmark results.")
            c1, c2, c3, c4 = st.columns(4)
            for col, title, key in [
                (c1,"Test accuracy","test_accuracy"), (c2,"Top-3 accuracy","test_top3_accuracy"),
                (c3,"Macro F1","macro_f1"), (c4,"Calibration error","expected_calibration_error")
            ]:
                col.metric(title, f"{metrics[key]:.2%}")
            st.caption(f"Evaluated on {metrics['test_samples']:,} held-out test images.")
            for title, files in [
                ("Learning curves", ["training_curves.png"]),
                ("Classification diagnostics", ["confusion_matrix.png","per_class_f1.png"]),
                ("Calibration and error analysis", ["calibration.png","errors.png"]),
            ]:
                present = [f for f in files if (ARTIFACTS / f).is_file()]
                if present:
                    st.subheader(title)
                    cols = st.columns(len(present))
                    for col, filename in zip(cols, present):
                        col.image(str(ARTIFACTS / filename), use_container_width=True)
            report_path = ARTIFACTS / "classification_report.csv"
            if report_path.is_file():
                st.subheader("Precision, recall and F1 by category")
                st.dataframe(pd.read_csv(report_path).round(3), hide_index=True,
                             use_container_width=True)
                st.download_button("Download classification report", report_path.read_bytes(),
                                   file_name="classification_report.csv", mime="text/csv")
        except (KeyError, ValueError, OSError) as exc:
            st.error(f"Could not open training artifacts: {exc}")
else:
    st.subheader("Model architecture")
    st.markdown("""
    **Input:** 28 × 28 × 1 normalized pixels.

    | Stage | Purpose |
    | --- | --- |
    | Training-only augmentation | Small translations, rotations, flips and zoom |
    | 32-channel convolution stem | Local edges and texture |
    | Residual block (32 channels) | Early spatial feature learning |
    | Residual block (64 channels) | More complex shape features |
    | Residual block (128 channels) | Higher-level garment features |
    | Global average pooling + dense/dropout | Compact representation and regularization |
    | 10-class softmax | Probability distribution over classes |

    The project uses a stratified 90/10 split of the official 60,000-image
    training set. The official 10,000-image test set is held out. The checkpoint
    with the best validation accuracy is retained for test evaluation.
    """)
    st.subheader("Fashion-MNIST labels")
    st.write(" · ".join(CLASS_NAMES))
    st.subheader("Limitations")
    st.write("This model is trained on small, clean grayscale clothing images. "
             "Complex backgrounds, multiple garments, and unfamiliar items may cause "
             "confidently incorrect predictions. Grad-CAM is an approximate explanation.")
