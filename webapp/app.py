import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json, os

# Get the absolute path to the project root (parent of webapp directory)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "best_model.h5")
CLASS_INDICES_PATH = os.path.join(PROJECT_ROOT, "models", "class_indices.json")

# Load model
@st.cache_resource
def load_model():
    try:
        # Debug: Print the paths being used
        st.write(f"Looking for model at: {MODEL_PATH}")
        st.write(f"Looking for class indices at: {CLASS_INDICES_PATH}")
        
        # Check if files exist
        if not os.path.exists(MODEL_PATH):
            st.error(f"Model file not found at: {MODEL_PATH}")
            return None
            
        if not os.path.exists(CLASS_INDICES_PATH):
            st.error(f"Class indices file not found at: {CLASS_INDICES_PATH}")
            return None
            
        return tf.keras.models.load_model(MODEL_PATH)
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

# Load class labels dynamically
def load_class_labels():
    try:
        with open(CLASS_INDICES_PATH) as f:
            class_indices = json.load(f)
        return {v: k for k, v in class_indices.items()}  # reverse mapping
    except Exception as e:
        st.error(f"Error loading class labels: {str(e)}")
        return {}

# Initialize model and labels
model = load_model()
class_labels = load_class_labels()

st.title("🌱 Groundnut Leaf Disease Detection")
st.write("Upload a groundnut leaf image and let AI predict the disease.")

uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).resize((224,224))
    st.image(image, caption="Uploaded Leaf", use_container_width=True)

    if model is not None and class_labels:
        img_array = np.expand_dims(np.array(image) / 255.0, axis=0)
        prediction = model.predict(img_array)

        pred_idx = np.argmax(prediction)
        pred_class = class_labels.get(pred_idx, "Unknown")
        confidence = float(np.max(prediction) * 100)

        st.success(f"✅ Predicted Class: **{pred_class}** ({confidence:.2f}%)")
    else:
        st.error("❌ Model not loaded. Please check the error messages above.")
