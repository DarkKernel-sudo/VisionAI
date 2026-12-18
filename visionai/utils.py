"""Drawing, FPS measurement and result-saving helpers."""
from __future__ import annotations

import colorsys
import csv
import json
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .detector import FrameResult

FONT = cv2.FONT_HERSHEY_SIMPLEX


def class_color(class_id: int) -> tuple[int, int, int]:
    """Stable, visually distinct BGR colour per class id (golden-ratio hue spacing)."""
    hue = (class_id * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.75, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def draw_detections(frame: np.ndarray, result: FrameResult, show_conf: bool = True, thickness: int = 2) -> np.ndarray:
    """Return a copy of `frame` with boxes, names and confidence percentages drawn."""
    out = frame.copy()
    for d in result.detections:
        x1, y1, x2, y2 = d.box
        color = class_color(d.class_id)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        text = f"{d.label} {d.confidence * 100:.0f}%" if show_conf else d.label
        (tw, th), base = cv2.getTextSize(text, FONT, 0.5, 1)
        top = max(y1 - th - base - 4, 0)
        cv2.rectangle(out, (x1, top), (x1 + tw + 6, top + th + base + 4), color, -1)
        cv2.putText(out, text, (x1 + 3, top + th + 2), FONT, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def draw_hud(frame: np.ndarray, fps: float, inference_ms: float, total: int) -> np.ndarray:
    """Overlay FPS, inference time and object count in the top-left corner."""
    lines = [f"FPS: {fps:5.1f}", f"Inference: {inference_ms:5.1f} ms", f"Objects: {total}"]
    cv2.rectangle(frame, (8, 8), (200, 12 + 22 * len(lines)), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (14, 28 + 22 * i), FONT, 0.55, (0, 255, 120), 1, cv2.LINE_AA)
    return frame


class FPSMeter:
    """Rolling-window FPS counter."""

    def __init__(self, window: int = 30) -> None:
        self._stamps: deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        self._stamps.append(time.perf_counter())
        if len(self._stamps) < 2:
            return 0.0
        span = self._stamps[-1] - self._stamps[0]
        return (len(self._stamps) - 1) / span if span > 0 else 0.0


def save_detections(output_dir: str | Path, annotated: np.ndarray, result: FrameResult, source: str = "frame") -> dict[str, Path]:
    """Save annotated image + JSON + CSV for one frame. Returns the written paths."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(source).stem}_{datetime.now():%Y%m%d_%H%M%S_%f}"

    image_path = out / f"{stem}.jpg"
    cv2.imwrite(str(image_path), annotated)

    rows = [
        {"label": d.label, "class_id": d.class_id, "confidence": round(d.confidence, 4),
         "x1": d.box[0], "y1": d.box[1], "x2": d.box[2], "y2": d.box[3]}
        for d in result.detections
    ]

    json_path = out / f"{stem}.json"
    json_path.write_text(json.dumps({
        "source": source,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "inference_ms": round(result.inference_ms, 2),
        "total_objects": result.total,
        "counts": result.counts,
        "detections": rows,
    }, indent=2))

    csv_path = out / f"{stem}.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "class_id", "confidence", "x1", "y1", "x2", "y2"])
        writer.writeheader()
        writer.writerows(rows)

    return {"image": image_path, "json": json_path, "csv": csv_path}
