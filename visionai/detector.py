"""YOLOv8 detector wrapper. Works with .pt (PyTorch), .onnx and .engine (TensorRT) weights."""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Detection:
    label: str
    class_id: int
    confidence: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels


@dataclass
class FrameResult:
    detections: list[Detection] = field(default_factory=list)
    inference_ms: float = 0.0

    @property
    def counts(self) -> dict[str, int]:
        return dict(Counter(d.label for d in self.detections).most_common())

    @property
    def total(self) -> int:
        return len(self.detections)


class Detector:
    """Thin wrapper around ultralytics.YOLO with timing, filtering and counting."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        device: str | None = None,
        classes: list[int] | None = None,
    ) -> None:
        from ultralytics import YOLO  # lazy import keeps utils/tests lightweight

        self.model_path = model_path
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self.classes = classes
        # task="detect" is required when loading exported .onnx/.engine files
        self.model = YOLO(model_path, task="detect")
        self.names: dict[int, str] = self.model.names

    def predict(self, frame_bgr: np.ndarray) -> FrameResult:
        start = time.perf_counter()
        results = self.model.predict(
            frame_bgr,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            classes=self.classes,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        detections: list[Detection] = []
        boxes = results[0].boxes
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), c, k in zip(xyxy, confs, cls_ids):
                detections.append(
                    Detection(self.names[int(k)], int(k), float(c), (int(x1), int(y1), int(x2), int(y2)))
                )
        return FrameResult(detections, elapsed_ms)
