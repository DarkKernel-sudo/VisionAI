"""Export YOLOv8 weights to ONNX or TensorRT for portable / GPU-accelerated inference."""
from __future__ import annotations

import argparse


def export_model(weights: str = "yolov8n.pt", fmt: str = "onnx", imgsz: int = 640, half: bool = False) -> str:
    from ultralytics import YOLO

    if fmt not in {"onnx", "engine"}:
        raise ValueError("fmt must be 'onnx' or 'engine'")
    return str(YOLO(weights).export(format=fmt, imgsz=imgsz, half=half))


def main() -> None:
    p = argparse.ArgumentParser(description="Export YOLOv8 weights to ONNX / TensorRT")
    p.add_argument("--weights", default="yolov8n.pt")
    p.add_argument("--format", choices=["onnx", "engine"], default="onnx",
                   help="'engine' = TensorRT (needs an NVIDIA GPU + TensorRT installed)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--half", action="store_true", help="FP16 (recommended for TensorRT)")
    a = p.parse_args()
    print("Exported:", export_model(a.weights, a.format, a.imgsz, a.half))


if __name__ == "__main__":
    main()
