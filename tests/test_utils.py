import json
import time

import numpy as np

from visionai.detector import Detection, FrameResult
from visionai.utils import FPSMeter, class_color, draw_detections, save_detections


def make_result():
    return FrameResult(
        [Detection("person", 0, 0.91, (10, 10, 80, 120)),
         Detection("person", 0, 0.77, (100, 20, 160, 130)),
         Detection("dog", 16, 0.65, (30, 90, 90, 140))],
        inference_ms=12.5,
    )


def test_counts():
    r = make_result()
    assert r.total == 3
    assert r.counts == {"person": 2, "dog": 1}


def test_colors_stable_and_distinct():
    assert class_color(5) == class_color(5)
    assert class_color(0) != class_color(1)


def test_draw_does_not_mutate_input():
    frame = np.zeros((200, 200, 3), np.uint8)
    out = draw_detections(frame, make_result())
    assert frame.sum() == 0 and out.sum() > 0


def test_save_detections(tmp_path):
    frame = np.zeros((200, 200, 3), np.uint8)
    paths = save_detections(tmp_path, frame, make_result(), "test.jpg")
    assert all(p.exists() for p in paths.values())
    data = json.loads(paths["json"].read_text())
    assert data["total_objects"] == 3 and data["counts"]["person"] == 2


def test_fps_meter():
    m = FPSMeter()
    for _ in range(5):
        m.tick()
        time.sleep(0.02)
    assert 20 < m.tick() < 80
