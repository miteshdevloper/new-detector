"""Frame-quality gate: drop frames that are too small, blurry, or badly posed.

Pose is estimated from the 5 SCRFD keypoints - a fast, dependency-free
heuristic that is good enough to *gate* frames. For production-grade angles
swap in 6DRepNet / WHENet; the gate interface stays the same.
"""
from __future__ import annotations

import cv2
import numpy as np


def _head_pose(kps: np.ndarray) -> tuple[float, float, float]:
    """Approximate (pitch, yaw, roll) in degrees from 5 landmarks."""
    le, re, nose, lm, rm = kps  # insightface order: left eye, right eye, nose, left mouth, right mouth
    eye_mid = (le + re) / 2.0
    eye_dist = np.linalg.norm(re - le) + 1e-6

    roll = np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0]))
    yaw = np.degrees(np.arctan2(nose[0] - eye_mid[0], eye_dist))

    mouth_mid = (lm + rm) / 2.0
    face_h = np.linalg.norm(mouth_mid - eye_mid) + 1e-6
    ratio = (nose[1] - eye_mid[1]) / face_h      # ~0.5 for a frontal face
    pitch = np.degrees(np.arctan2(ratio - 0.5, 0.5))
    return float(pitch), float(yaw), float(roll)


def face_quality(face, frame: np.ndarray, cfg: dict) -> tuple[bool, list[str], tuple[float, float, float]]:
    x1, y1, x2, y2 = face.bbox.astype(int)
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    reasons: list[str] = []

    if min(w, h) < cfg["min_face_px"]:
        reasons.append("small")
    if float(face.det_score) < cfg["min_det_score"]:
        reasons.append("low_det")

    crop = frame[max(0, y1):y2, max(0, x1):x2]
    if crop.size:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if cv2.Laplacian(gray, cv2.CV_64F).var() < cfg["min_blur_var"]:
            reasons.append("blur")
    else:
        reasons.append("offscreen")

    pitch, yaw, roll = _head_pose(np.asarray(face.kps))
    if abs(yaw) > cfg["max_yaw"]:
        reasons.append("yaw")
    if abs(pitch) > cfg["max_pitch"]:
        reasons.append("pitch")
    if abs(roll) > cfg["max_roll"]:
        reasons.append("roll")

    return (not reasons), reasons, (pitch, yaw, roll)
