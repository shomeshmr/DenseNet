import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from huggingface_hub import hf_hub_download
from PIL import Image

# -----------------------------
# Hugging Face Model Download & Load
# -----------------------------
MODEL_REPO = "shomeshwarren/brain_tumor"  # Change if different
MODEL_FILENAME = "brain_tumor_densenet_original_working_prototype.h5"

@st.cache_resource
def load_model():
    try:
        # Download model from Hugging Face Hub
        model_path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILENAME)
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        st.error(f"❌ Failed to load model from Hugging Face: {e}")
        return None

model = load_model()

# -----------------------------
# Config
# -----------------------------
st.set_page_config(
    page_title="Brain Tumor Classification using DenseNet121",
    page_icon="🧠",
    layout="centered"
)

CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

# -----------------------------
# Preprocessing Function
# -----------------------------
def preprocess(img):
    img = img.resize((224, 224))  # resize to match model input
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🧠 Brain Tumor Classification using DenseNet121")
st.write("Upload an MRI image to classify the tumor type.")

uploaded_file = st.file_uploader("📤 Upload MRI Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded MRI", use_container_width=True)

    if st.button("🔮 Predict"):
        if model is None:
            st.error("⚠️ Model not loaded. Please check Hugging Face model repo.")
        else:
            with st.spinner("🔎 Analyzing MRI..."):
                # Preprocess & Predict
                processed_img = preprocess(img)
                preds = model.predict(processed_img)
                predicted_class = CLASS_NAMES[np.argmax(preds)]
                confidence = np.max(preds) * 100

            # Show Prediction
            st.markdown(
                f"<h3 style='text-align:center;'>✅ Predicted Tumor: <b>{predicted_class}</b> ({confidence:.2f}%)</h3>",
                unsafe_allow_html=True
            )

else:
    st.info("👆 Please upload an MRI image to start prediction.")

# -----------------------------
# Footer
# -----------------------------
st.markdown(
    "<p style='text-align: center; color: gray; font-size: 0.8rem;'>Built with ❤️ using Streamlit, Hugging Face & DenseNet121</p>",
    unsafe_allow_html=True
)
