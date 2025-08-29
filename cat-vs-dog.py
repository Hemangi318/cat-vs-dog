import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# Load your trained model
model = tf.keras.models.load_model(r"C:\Users\Dell\OneDrive\Desktop\New Folder\app\cat_dog.h5")

# Get input size from the model itself
_, img_height, img_width, _ = model.input_shape

st.title("🐱 Cat vs 🐶 Dog Classifier")
st.write("Upload an image and the model will predict whether it's a cat or a dog.")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Open uploaded image
    pil_img = Image.open(uploaded_file)

    # Show uploaded image
    st.image(pil_img, caption="Uploaded Image", use_container_width=True)

    # ✅ Resize image to model’s required size
    pil_img = pil_img.resize((img_width, img_height))

    # Convert to numpy array
    img_array = image.img_to_array(pil_img)

    # Expand dimensions → (1, H, W, 3)
    img_array = np.expand_dims(img_array, axis=0)

    # Normalize if needed
    img_array = img_array / 255.0

    # Predict
    prediction = model.predict(img_array)

    # Show result
    if prediction[0][0] > 0.5:
        st.success("🐶 It's a Dog!")
    else:
        st.success("🐱 It's a Cat!")
