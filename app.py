# helmet_detection_streamlit.py

import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import tempfile

# -------------------------
# Step 1: Load YOLO model
# -------------------------
MODEL_PATH = "C:\\Users\\santh\\Downloads\\helmet.pt"  # Your YOLO model
model = YOLO(MODEL_PATH)
st.sidebar.success("✅ Model loaded successfully!")

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="Helmet Detection App", page_icon="🪖", layout="wide")
st.title("🪖 Helmet Detection System")
st.markdown("""
Detect helmets and no helmets in **images** or **videos**.
Upload your file and let the AI do the work.
""")

# -------------------------
# Tabs for Image & Video
# -------------------------
tab1, tab2 = st.tabs(["Image Detection", "Video Detection"])

with tab1:
    uploaded_image = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"], key="image")
    if uploaded_image is not None:
        image = Image.open(uploaded_image).convert("RGB")
        img_array = np.array(image)
        img_cv2 = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

        results_list = model(img_cv2)
        results = results_list[0]

        helmet_count = 0
        no_helmet_count = 0

        for box, cls in zip(results.boxes.xyxy, results.boxes.cls):
            x1, y1, x2, y2 = map(int, box)
            label = "Helmet" if int(cls) == 0 else "No Helmet"
            color = (0, 255, 0) if label == "Helmet" else (0, 0, 255)

            if label == "Helmet":
                helmet_count += 1
            else:
                no_helmet_count += 1

            cv2.rectangle(img_cv2, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img_cv2, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)

        col1, col2 = st.columns([3, 1])
        with col1:
            st.image(img_rgb, caption="Detected Image", use_column_width=True)
        with col2:
            st.metric("✅ Helmet Count", helmet_count)
            st.metric("❌ No Helmet Count", no_helmet_count)

with tab2:
    uploaded_video = st.file_uploader("Upload a video...", type=["mp4", "avi"], key="video")
    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())

        cap = cv2.VideoCapture(tfile.name)
        stframe = st.empty()  # Placeholder for video frames

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results_list = model(frame)
            results = results_list[0]

            helmet_count = 0
            no_helmet_count = 0

            for box, cls in zip(results.boxes.xyxy, results.boxes.cls):
                x1, y1, x2, y2 = map(int, box)
                label = "Helmet" if int(cls) == 0 else "No Helmet"
                color = (0, 255, 0) if label == "Helmet" else (0, 0, 255)

                if label == "Helmet":
                    helmet_count += 1
                else:
                    no_helmet_count += 1

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            cv2.putText(frame, f"Helmet: {helmet_count}  No Helmet: {no_helmet_count}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            stframe.image(frame_rgb, channels="RGB", use_column_width=True)

        cap.release()
