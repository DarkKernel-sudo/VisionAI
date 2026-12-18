"""Real-time detection from webcam or a video/image file in an OpenCV window.

Examples:
    python cli.py                          # default webcam
    python cli.py --source video.mp4 --save
    python cli.py --model yolov8n.onnx --conf 0.4
Keys: q = quit, s = save current frame
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from visionai.detector import Detector
from visionai.utils import FPSMeter, draw_detections, draw_hud, save_detections


def main() -> None:
    p = argparse.ArgumentParser(description="VisionAI real-time detection")
    p.add_argument("--source", default="0", help="webcam index, video path or image path")
    p.add_argument("--model", default="yolov8n.pt", help=".pt / .onnx / .engine weights")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None, help="e.g. 'cpu', '0' (CUDA)")
    p.add_argument("--save", action="store_true", help="write annotated video to outputs/")
    p.add_argument("--out-dir", default="outputs")
    a = p.parse_args()

    det = Detector(a.model, a.conf, a.iou, a.imgsz, a.device)
    src = int(a.source) if a.source.isdigit() else a.source
    out_dir = Path(a.out_dir)

    # Single image
    if isinstance(src, str) and Path(src).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        frame = cv2.imread(src)
        result = det.predict(frame)
        annotated = draw_detections(frame, result)
        paths = save_detections(out_dir, annotated, result, src)
        print(f"{result.total} objects in {result.inference_ms:.1f} ms -> {result.counts}")
        print("Saved:", {k: str(v) for k, v in paths.items()})
        return

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {a.source}")

    writer = None
    meter = FPSMeter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = det.predict(frame)
        annotated = draw_hud(draw_detections(frame, result), meter.tick(), result.inference_ms, result.total)

        if a.save:
            if writer is None:
                out_dir.mkdir(parents=True, exist_ok=True)
                h, w = annotated.shape[:2]
                writer = cv2.VideoWriter(str(out_dir / "detection_output.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
            writer.write(annotated)

        cv2.imshow("VisionAI", annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            print("Saved:", save_detections(out_dir, annotated, result, "webcam")["image"])

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
