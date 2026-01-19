import streamlit as st
import os
import requests
import numpy as np
from PIL import Image
from visualize import draw_boxes

# If we are in Docker, use the env variable. 
# If we are running locally for dev, fallback to localhost.
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:9012")

st.title("Drone Detection")

uploaded = st.file_uploader("Upload image", type=["jpg", "png", "jpeg"])

if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="Original")

    response = requests.post(
        f"{BACKEND_URL}/detect/fromfile",
        files={"img": (
        uploaded.name,
        uploaded.getvalue(),
        uploaded.type
    )}
    )

    boxes = np.array(response.json()["pred_boxes"], dtype=float)

    if len(boxes) == 0:
        st.info("No drone detected.")
    else:
        img_out = draw_boxes(img.copy(), boxes)
        st.image(img_out, caption="Detections")