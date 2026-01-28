import tempfile
from pathlib import Path
import torch
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO


st.set_page_config(page_title="Pothole Detection Demo", layout="wide")

st.title("🕳️ Pothole Detection Demo (YOLO)")
st.caption("Upload an image or video. The app runs detection using your trained best.pt model.")

# -------------------------
# Sidebar controls
# -------------------------
st.sidebar.header("Settings")
st.sidebar.subheader("Runtime")
st.sidebar.write("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    st.sidebar.write("GPU:", torch.cuda.get_device_name(0))

default_model_path = "best.pt"  # put best.pt in same folder as app.py
model_path = st.sidebar.text_input("Model path", value=default_model_path)

conf = st.sidebar.slider("Confidence", 0.01, 1.0, 0.25, 0.01)
iou = st.sidebar.slider("IoU", 0.01, 1.0, 0.45, 0.01)

use_half = st.sidebar.checkbox("Use FP16 (faster on GPU)", value=True)
device_choice = st.sidebar.selectbox("Device", ["auto", "cpu", "cuda:0"], index=0)

def get_device_arg(choice: str):
    if choice == "auto":
        return None
    if choice == "cpu":
        return "cpu"
    return "cuda:0"

max_frames = st.sidebar.number_input("Max video frames (0 = no limit)", min_value=0, value=0, step=50)

st.sidebar.divider()
st.sidebar.write("Tip: For faster video, lower resolution or set Max video frames.")

# -------------------------
# Load model (cached)
# -------------------------
@st.cache_resource
def load_model(path: str):
    return YOLO(path)

try:
    model = load_model(model_path)
except Exception as e:
    st.error(f"Could not load model from '{model_path}'. Put best.pt next to app.py or set correct path.\n\nError: {e}")
    st.stop()

# -------------------------
# Tabs: Image / Video
# -------------------------
tab_img, tab_vid = st.tabs(["📷 Image", "🎞️ Video"])

# ===== IMAGE TAB =====
with tab_img:
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

    if uploaded is not None:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, caption="Input image", use_container_width=True)

        if st.button("Run detection on image", type="primary"):
            with st.spinner("Running inference..."):
                # Ultralytics accepts numpy RGB
                img_np = np.array(img)

                results = model.track(
                    source=frame_bgr,
                    conf=conf,
                    iou=iou,
                    persist=True,  # keeps IDs across frames
                    device=get_device_arg(device_choice),
                    half=(use_half and torch.cuda.is_available() and device_choice != "cpu"),
                    verbose=False,
                )

                # result.plot() returns BGR ndarray
                annotated_bgr = results[0].plot()
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("✅ Output")
                st.image(annotated_rgb, use_container_width=True)

            with col2:
                st.subheader("📦 Detections")
                boxes = results[0].boxes
                if boxes is None or len(boxes) == 0:
                    st.info("No potholes detected.")
                else:
                    # show simple table
                    data = []
                    for b in boxes:
                        cls = int(b.cls[0].item())
                        confv = float(b.conf[0].item())
                        xyxy = b.xyxy[0].tolist()
                        name = results[0].names.get(cls, str(cls))
                        data.append({"class": name, "conf": round(confv, 4), "x1y1x2y2": [round(x, 1) for x in xyxy]})
                    st.json(data)

# ===== VIDEO TAB =====
with tab_vid:
    uploaded_v = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv"])

    if uploaded_v is not None:
        st.video(uploaded_v)

        if st.button("Run detection on video", type="primary"):
            with st.spinner("Processing video... (this can take time)"):
                # Save uploaded video to a temp file
                with tempfile.TemporaryDirectory() as td:
                    td = Path(td)
                    in_path = td / "input.mp4"
                    out_path = td / "output.mp4"

                    in_path.write_bytes(uploaded_v.read())

                    cap = cv2.VideoCapture(str(in_path))
                    if not cap.isOpened():
                        st.error("Could not open the uploaded video.")
                        st.stop()

                    fps = cap.get(cv2.CAP_PROP_FPS) or 25
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                    # MP4 writer (works well for Streamlit playback)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

                    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
                    progress = st.progress(0)
                    status = st.empty()

                    frame_idx = 0
                    processed = 0

                    while True:
                        ok, frame_bgr = cap.read()
                        if not ok:
                            break

                        frame_idx += 1
                        if max_frames and processed >= max_frames:
                            break

                        # Run detection on this frame
                        results = model.track(
                            source=frame_bgr,
                            conf=conf,
                            iou=iou,
                            persist=True,  # keeps IDs across frames
                            device=get_device_arg(device_choice),
                            half=(use_half and torch.cuda.is_available() and device_choice != "cpu"),
                            verbose=False,
                        )

                        # Annotate frame
                        annotated_bgr = results[0].plot()
                        writer.write(annotated_bgr)

                        processed += 1

                        if total > 0:
                            progress.progress(min(processed / total, 1.0))
                            status.write(f"Frames processed: {processed}/{total}")
                        else:
                            # unknown total
                            status.write(f"Frames processed: {processed}")

                    cap.release()
                    writer.release()

                    st.success("Done!")

                    st.info(
                        "The processed video is ready. "
                        "Please download it to view the detection results."
                    )

                    st.download_button(
                        label="⬇️ Download processed video",
                        data=out_path.read_bytes(),
                        file_name="pothole_output.mp4",
                        mime="video/mp4",
                    )




