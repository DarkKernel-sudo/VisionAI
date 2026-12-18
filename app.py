"""VisionAI - Streamlit dashboard.  Run:  streamlit run app.py"""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from visionai.detector import Detector
from visionai.utils import FPSMeter, draw_detections, save_detections

OUTPUT_DIR = Path("outputs")
COCO_NAMES = None  # filled once a model loads

st.set_page_config(page_title="VisionAI", page_icon="👁️", layout="wide")
st.title("👁️ VisionAI – Real-Time Object Detection")
st.caption("YOLOv8 · OpenCV · PyTorch · ONNX · TensorRT")


@st.cache_resource(show_spinner="Loading model…")
def load_detector(model_path: str, imgsz: int, device: str) -> Detector:
    return Detector(model_path, imgsz=imgsz, device=None if device == "auto" else device)


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Settings")
    preset = st.selectbox("Model", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "Custom path…"])
    model_path = st.text_input("Custom weights (.pt/.onnx/.engine)", "yolov8n.onnx") if preset == "Custom path…" else preset
    device = st.selectbox("Device", ["auto", "cpu", "0"], help="'0' = first CUDA GPU")
    imgsz = st.select_slider("Image size", [320, 480, 640, 800, 1024], value=640)
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider("NMS IoU threshold", 0.1, 0.9, 0.45, 0.05)
    save_on = st.checkbox("Save results to outputs/", value=False)

detector = load_detector(model_path, imgsz, device)
detector.conf, detector.iou = conf, iou

with st.sidebar:
    chosen = st.multiselect("Filter classes (empty = all 80)", sorted(detector.names.values()))
    detector.classes = [k for k, v in detector.names.items() if v in chosen] or None


def show_counts(box, counts: dict[str, int]) -> None:
    if counts:
        df = pd.DataFrame({"object": list(counts), "count": list(counts.values())}).set_index("object")
        box.bar_chart(df)
        box.dataframe(df, use_container_width=True)
    else:
        box.info("No objects detected.")


tab_cam, tab_img, tab_vid = st.tabs(["📷 Webcam", "🖼️ Image", "🎞️ Video"])

# ---------------- Webcam ----------------
with tab_cam:
    st.write("Runs on the machine hosting the app (local use). Toggle to start/stop.")
    run = st.toggle("Start webcam")
    cam_index = st.number_input("Camera index", 0, 10, 0)
    left, right = st.columns([3, 1])
    frame_box = left.empty()
    m_fps, m_inf, m_obj = right.empty(), right.empty(), right.empty()
    counts_box = right.container()
    if run:
        cap = cv2.VideoCapture(int(cam_index))
        meter = FPSMeter()
        if not cap.isOpened():
            st.error("Could not open webcam.")
        while run and cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            result = detector.predict(frame)
            annotated = draw_detections(frame, result)
            frame_box.image(annotated, channels="BGR", use_container_width=True)
            m_fps.metric("FPS", f"{meter.tick():.1f}")
            m_inf.metric("Inference", f"{result.inference_ms:.1f} ms")
            m_obj.metric("Objects", result.total)
        cap.release()

# ---------------- Image ----------------
with tab_img:
    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"], key="img")
    if up:
        frame = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
        result = detector.predict(frame)
        annotated = draw_detections(frame, result)
        c1, c2 = st.columns([3, 1])
        c1.image(annotated, channels="BGR", use_container_width=True)
        c2.metric("Objects", result.total)
        c2.metric("Inference", f"{result.inference_ms:.1f} ms")
        show_counts(c2, result.counts)
        ok, buf = cv2.imencode(".jpg", annotated)
        c2.download_button("⬇️ Download annotated image", buf.tobytes(), "detected.jpg", "image/jpeg")
        if save_on:
            paths = save_detections(OUTPUT_DIR, annotated, result, up.name)
            st.success(f"Saved to {paths['image'].parent}/")

# ---------------- Video ----------------
with tab_vid:
    vup = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"], key="vid")
    skip = st.slider("Process every Nth frame (speed)", 1, 5, 1)
    if vup and st.button("▶️ Run detection"):
        tmp = Path(tempfile.mkdtemp())
        src_path = tmp / vup.name
        src_path.write_bytes(vup.read())
        out_path = tmp / "detected.mp4"

        cap = cv2.VideoCapture(str(src_path))
        w, h = int(cap.get(3)), int(cap.get(4))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in / skip, (w, h))

        progress, preview = st.progress(0.0), st.empty()
        meter, totals, inf_times, i = FPSMeter(), {}, [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            if i % skip:
                continue
            result = detector.predict(frame)
            annotated = draw_detections(frame, result)
            writer.write(annotated)
            inf_times.append(result.inference_ms)
            for k, v in result.counts.items():
                totals[k] = max(totals.get(k, 0), v)  # peak simultaneous count per class
            preview.image(annotated, channels="BGR", use_container_width=True)
            meter.tick()
            progress.progress(min(i / total_frames, 1.0))
        cap.release()
        writer.release()
        progress.progress(1.0)

        a, b, c = st.columns(3)
        a.metric("Avg FPS", f"{meter.tick():.1f}")
        b.metric("Avg inference", f"{np.mean(inf_times):.1f} ms" if inf_times else "–")
        c.metric("Frames processed", len(inf_times))
        st.subheader("Peak simultaneous objects per class")
        show_counts(st, dict(sorted(totals.items(), key=lambda x: -x[1])))
        st.download_button("⬇️ Download annotated video", out_path.read_bytes(), "detected.mp4", "video/mp4")
        if save_on:
            OUTPUT_DIR.mkdir(exist_ok=True)
            (OUTPUT_DIR / f"{Path(vup.name).stem}_detected.mp4").write_bytes(out_path.read_bytes())
            st.success("Saved to outputs/")
