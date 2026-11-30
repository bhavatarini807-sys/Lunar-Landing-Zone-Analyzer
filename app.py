import os
import streamlit as st
import numpy as np
import tensorflow as tf
import cv2
from PIL import Image

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------
st.set_page_config(
    page_title="AI Lunar Landing Zone Safety Analyzer",
    page_icon="🌕",
    layout="wide"
)

st.title("🌕 AI Lunar Landing Zone Safety Analyzer")

st.write(
    "Upload a lunar surface image to analyze "
    "the landing zone using MobileNetV2."
)

# -------------------------------
# LOAD TRAINED MODEL
# -------------------------------
MODEL_PATH = "lunar_mobilenet_model.keras"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None

    return tf.keras.models.load_model(MODEL_PATH)

try:
    model = load_model()

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

if model is None:
    st.error(
        "Model file not found! Place "
        "lunar_mobilenet_model.keras "
        "in the same folder as app.py."
    )
    st.stop()

st.success("MobileNetV2 model loaded successfully!")

# -------------------------------
# IMAGE UPLOAD
# -------------------------------
uploaded_file = st.file_uploader(
    "Upload Lunar Image",
    type=[
        "jpg", "jpeg", "png",
        "webp", "bmp", "tif", "tiff"
    ]
)

if uploaded_file is not None:

    try:
        # -------------------------------
        # READ IMAGE
        # -------------------------------
        image = Image.open(uploaded_file).convert("RGB")
        img_array = np.array(image)

        # -------------------------------
        # IMAGE PREPROCESSING
        # Same as MobileNetV2 training
        # -------------------------------
        resized_img = cv2.resize(
            img_array,
            (224, 224)
        )

        img_input = resized_img.astype("float32") / 255.0

        img_input = np.expand_dims(
            img_input,
            axis=0
        )

        # -------------------------------
        # MODEL PREDICTION
        # -------------------------------
        with st.spinner("Analyzing lunar surface..."):

            prediction = model.predict(
                img_input,
                verbose=0
            )

            score = float(prediction[0][0])

        # -------------------------------
        # CLASSIFICATION
        # 0 = SAFE
        # 1 = HAZARDOUS
        # -------------------------------
        if score >= 0.5:

            landing_zone = "HAZARDOUS"

            recommendation = (
                "NOT RECOMMENDED FOR LANDING"
            )

        else:

            landing_zone = "SAFE"

            recommendation = (
                "POTENTIALLY SUITABLE - "
                "FURTHER CHECKS NEEDED"
            )

        # -------------------------------
        # ANALYSIS RESULTS
        # -------------------------------
        st.subheader("Analysis Results")

        if landing_zone == "SAFE":
            st.success("Landing Zone: SAFE")

        else:
            st.error("Landing Zone: HAZARDOUS")

        st.write(f"**Prediction Score:** {score:.4f}")
        st.write("**Decision Threshold:** 0.50")
        st.write(f"**Recommendation:** {recommendation}")

        # -------------------------------
        # TERRAIN HEATMAP
        # Visualization only
        # -------------------------------
        gray = cv2.cvtColor(
            img_array,
            cv2.COLOR_RGB2GRAY
        )

        gray = cv2.resize(
            gray,
            (224, 224)
        )

        hazard_map = 255 - gray

        hazard_map = cv2.GaussianBlur(
            hazard_map,
            (21, 21),
            0
        )

        heatmap = cv2.normalize(
            hazard_map,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype("uint8")

        heatmap_color = cv2.applyColorMap(
            heatmap,
            cv2.COLORMAP_JET
        )

        heatmap_color = cv2.cvtColor(
            heatmap_color,
            cv2.COLOR_BGR2RGB
        )

        original_small = cv2.resize(
            img_array,
            (224, 224)
        )

        overlay = cv2.addWeighted(
            original_small,
            0.55,
            heatmap_color,
            0.45,
            0
        )

        # -------------------------------
        # DISPLAY IMAGES
        # -------------------------------
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Input Image")

            st.image(
                img_array,
                caption="Original Lunar Image",
                width=220
            )

        with col2:
            st.subheader("Terrain Heatmap")

            st.image(
                heatmap_color,
                caption="Heatmap Visualization",
                width=220
            )

        with col3:
            st.subheader("Overlay Output")

            st.image(
                overlay,
                caption="Image + Heatmap",
                width=220
            )

        st.caption(
            "Note: This heatmap is a grayscale-based "
            "visualization. It is not a direct measurement "
            "of landing risk or a CNN Grad-CAM explanation."
        )

    except Exception as e:
        st.error(f"Image processing error: {e}")
