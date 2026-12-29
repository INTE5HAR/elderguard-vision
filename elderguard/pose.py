"""The 17 COCO joints of a person, and finding them with RTMPose on ONNX Runtime."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

BONES = (
    (5, 7), (7, 9), (6, 8), (8, 10),  # arms
    (5, 6), (5, 11), (6, 12), (11, 12),  # torso
    (11, 13), (13, 15), (12, 14), (14, 16),  # legs
    (0, 5), (0, 6),  # neck
)  # fmt: skip

MIN_SCORE = 0.3
# rtmlib drops detections under 0.7. People lying down or half hidden score lower than
# that, and they are the ones who matter here.
MIN_BOX_SCORE = 0.4


@dataclass(frozen=True, slots=True)
class Person:
    keypoints: np.ndarray  # (17, 2) pixels
    scores: np.ndarray  # (17,) 0 to 1
    box: np.ndarray  # x1, y1, x2, y2 pixels

    def scaled(self, by: float) -> Person:
        """For a copy of the picture that is this much larger or smaller."""
        return Person(self.keypoints * by, self.scores, self.box * by)


def draw_skeleton(
    canvas: np.ndarray, person: Person, color: tuple[int, int, int], thickness: int
) -> None:
    """Draw in place. Colours are BGR."""
    points = [(round(float(x)), round(float(y))) for x, y in person.keypoints]
    seen = person.scores >= MIN_SCORE
    for a, b in BONES:
        if seen[a] and seen[b]:
            cv2.line(canvas, points[a], points[b], color, thickness, cv2.LINE_AA)
    for i, p in enumerate(points):
        if seen[i]:
            radius = thickness * 3 if i == NOSE else thickness + 1
            cv2.circle(canvas, p, radius, color, -1, cv2.LINE_AA)


def _calm_session(path: str):
    """By default idle threads spin: 7 cores of an M5, and slower than this. This uses 2."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def _name(url: str, size: tuple[int, int]) -> str:
    """For example "yolox_tiny 416x416", from the name of the downloaded file."""
    return f"{re.split('_8xb|_simcc', Path(url).name)[0]} {size[0]}x{size[1]}"


class PoseEstimator:
    """Runs on the CPU. CoreML fails on this detector, and the CPU is fast enough."""

    def __init__(self, mode: Literal["lightweight", "balanced"] = "lightweight") -> None:
        # Imported here so the tests and the demo never load or download a model.
        from rtmlib import YOLOX, Body, RTMPose

        m = Body.MODE[mode]
        self._detect = YOLOX(
            m["det"], model_input_size=m["det_input_size"], score_thr=MIN_BOX_SCORE
        )
        self._pose = RTMPose(m["pose"], model_input_size=m["pose_input_size"])
        for tool in (self._detect, self._pose):
            tool.session = _calm_session(tool.onnx_model)
        # For the technical view
        self.find_model = _name(m["det"], m["det_input_size"])
        self.joints_model = _name(m["pose"], m["pose_input_size"])
        self.find_ms = self.joints_ms = 0.0

    def __call__(self, image: np.ndarray) -> list[Person]:
        began = time.perf_counter()
        boxes = np.asarray(self._detect(image), dtype=float).reshape(-1, 4)
        found = time.perf_counter()
        self.find_ms, self.joints_ms = (found - began) * 1000, 0.0
        if len(boxes) == 0:
            # Must not reach RTMPose: given no boxes it treats the whole picture as a person.
            return []
        keypoints, scores = self._pose(image, bboxes=boxes)
        self.joints_ms = (time.perf_counter() - found) * 1000
        return [
            Person(k.astype(float), np.clip(s, 0, 1).astype(float), b)
            for k, s, b in zip(keypoints, scores, boxes, strict=True)
        ]
