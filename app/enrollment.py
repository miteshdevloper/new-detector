"""Enrol employees from image files or a live webcam."""
from __future__ import annotations

import sys

import cv2
import numpy as np

from . import db, quality
from .recognize import Recognizer


def _best_face(faces):
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def enrol_from_images(conn, rec: Recognizer, cfg: dict, name: str,
                      role: str | None, department: str | None,
                      images: list[str]) -> tuple[int, int]:
    emp_id = db.upsert_employee(conn, name, role, department)
    saved = 0
    for path in images:
        img = cv2.imread(str(path))
        if img is None:
            print(f"  ! cannot read {path}")
            continue
        faces = rec.detect(img)
        if not faces:
            print(f"  ! no face in {path}")
            continue
        face = _best_face(faces)
        ok, reasons, _ = quality.face_quality(face, img, cfg["quality"])
        if not ok:
            print(f"  ! poor quality {path}: {reasons}")
            continue
        db.add_embedding(conn, emp_id, rec.embed(face), str(path))
        saved += 1
        print(f"  + enrolled {path}")
    return emp_id, saved


def enrol_from_camera(conn, rec: Recognizer, cfg: dict, name: str,
                      role: str | None, department: str | None,
                      shots: int = 5) -> tuple[int, int]:
    emp_id = db.upsert_employee(conn, name, role, department)
    cam_cfg = cfg["camera"]
    src = cam_cfg["source"]
    if isinstance(src, str) and src.isdigit():
        src = int(src)
    cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if sys.platform.startswith("win") and isinstance(src, int) \
        else cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg["height"])
    if not cap.isOpened():
        raise RuntimeError(f"cannot open camera {src}")

    print(f"\nEnrolling '{name}': turn your head slightly, vary angle/lighting.")
    print("SPACE = capture, Q = finish.\n")
    saved = 0
    try:
        while saved < shots:
            ok, frame = cap.read()
            if not ok:
                break
            faces = rec.detect(frame)
            view = frame.copy()
            hint = "no face"
            if faces:
                face = _best_face(faces)
                good, reasons, _ = quality.face_quality(face, frame, cfg["quality"])
                x1, y1, x2, y2 = face.bbox.astype(int)
                color = (0, 200, 0) if good else (0, 165, 255)
                cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
                hint = "READY - press SPACE" if good else f"adjust: {','.join(reasons)}"
            cv2.putText(view, f"{saved}/{shots}  {hint}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("enrol", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and faces:
                good, reasons, _ = quality.face_quality(_best_face(faces), frame, cfg["quality"])
                if good:
                    db.add_embedding(conn, emp_id, rec.embed(_best_face(faces)), "webcam")
                    saved += 1
                    print(f"  + shot {saved}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return emp_id, saved
