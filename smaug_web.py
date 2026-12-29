
import streamlit as st
import sys
import torch
from PIL import Image
from pathlib import Path

torch.set_num_threads(4)

MODEL_PATH = "models/pretrained/smaug"

sys.path.insert(0, MODEL_PATH)
from smaug_image_detect import SmaugImageDetect

st.set_page_config(page_title="Smaug Image Detector", page_icon="🔍")

st.title("🔍 Smaug AI Image Detector")
st.write("Drop an image below to check whether it is AI-generated or real.")

@st.cache_resource
def load_detector():
    return SmaugImageDetect.from_pretrained(MODEL_PATH)

uploaded_file = st.file_uploader(
    "Drop an image here",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption=uploaded_file.name, use_container_width=True)

    if st.button("Detect Image"):
        with st.spinner("Analyzing image with Smaug..."):
            detector = load_detector()
            score = detector(image, crops=3, batch_size=1)

        st.divider()

        st.metric("AI-generated probability", f"{score * 100:.2f}%")
        st.metric("Real probability", f"{(1-score) * 100:.2f}%")

        if score >= 0.5:
            st.error("AI-GENERATED")
        else:
            st.success("REAL")

        st.caption("Model: Smaug AI Image Detector | 3 crops | Threshold: 50%")
