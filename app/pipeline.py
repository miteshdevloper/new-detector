"""Live loop: detect -> track -> quality-gate -> recognise -> log presence."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from . import db, quality
from .recognize import Recognizer


# ------------------------------------------------------------------ helpers
def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _centroid(box) -> tuple[float, float]:
    return (float(box[0] + box[2]) / 2.0, float(box[1] + box[3]) / 2.0)


def _body_contains_face(body, face_box) -> bool:
    bx, by, bw, bh = body
    cx = (float(face_box[0]) + float(face_box[2])) / 2.0
    cy = (float(face_box[1]) + float(face_box[3])) / 2.0
    return bx <= cx <= bx + bw and by <= cy <= by + bh


def _cached_body_identity(body_identity, face_box, now):
    for key, cached in body_identity.items():
        if _body_contains_face(key, face_box) and now - cached["last_seen"] <= 5.0:
            return cached["employee"], cached["score"]
    return None


def _zone_for(cx: float, cy: float, frame_shape, zones: list[dict]) -> str | None:
    h, w = frame_shape[:2]
    nx, ny = cx / w, cy / h
    for z in zones or []:
        poly = np.array(z["polygon"], dtype=np.float32) * np.array([w, h], dtype=np.float32)
        if cv2.pointPolygonTest(poly, (cx, cy), False) >= 0:
            return z["name"]
    return zones[0]["name"] if zones else None


def _make_tracker(cfg: dict) -> sv.ByteTrack:
    t = cfg["tracking"]
    try:  # newer supervision
        return sv.ByteTrack(track_activation_threshold=t["track_thresh"],
                            lost_track_buffer=t["track_buffer"],
                            minimum_matching_threshold=t["match_thresh"])
    except TypeError:  # older API
        return sv.ByteTrack(track_thresh=t["track_thresh"],
                            track_buffer=t["track_buffer"],
                            match_thresh=t["match_thresh"])


def _open_camera(cfg: dict) -> cv2.VideoCapture:
    c = cfg["camera"]
    src = c["source"]
    if src == "converter_rtsp":
        url_file = r"D:\converter\camera_url.txt"
        try:
            lines = Path(url_file).read_text(encoding="utf-8").splitlines()
            src = next(
                line.strip() for line in lines
                if line.strip() and not line.lstrip().startswith("#")
            )
            print("[camera] using converter RTSP source")
        except (OSError, StopIteration) as exc:
            raise RuntimeError(f"cannot read converter RTSP source: {url_file}") from exc
    if isinstance(src, str) and src.isdigit():
        src = int(src)
    if sys.platform.startswith("win") and isinstance(src, int):
        cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
    else:
        # FFMPEG is preferable for RTSP on Windows and the tiny buffer keeps
        # inference from displaying old frames after the detector stalls.
        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, c["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c["height"])
    cap.set(cv2.CAP_PROP_FPS, c.get("fps", 30))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open camera source {src!r}")
    return cap


def _detect_bodies(model, frame: np.ndarray, cfg: dict, device: str):
    """Return full-body person rectangles from a YOLO detector."""
    bc = cfg.get("body_detection", {})
    result = model.predict(
        frame,
        classes=[0],  # COCO person
        conf=float(bc.get("confidence", 0.30)),
        imgsz=int(bc.get("image_size", 640)),
        device=device,
        verbose=False,
    )
    min_w = int(bc.get("min_width", 60))
    min_h = int(bc.get("min_height", 120))
    boxes = []
    if result and result[0].boxes is not None:
        for xyxy in result[0].boxes.xyxy.detach().cpu().numpy():
            x1, y1, x2, y2 = [int(v) for v in xyxy]
            if x2 - x1 >= min_w and y2 - y1 >= min_h:
                boxes.append((x1, y1, x2 - x1, y2 - y1))
    return boxes


class TrackState:
    __slots__ = ("first_seen", "last_seen", "embeddings", "employee", "score",
                 "event_id", "zone", "pos", "last_box", "last_good")

    def __init__(self, now: float):
        self.first_seen = now
        self.last_seen = now
        self.embeddings: list[np.ndarray] = []
        self.employee = None
        self.score = 0.0
        self.event_id = None
        self.zone = None
        self.pos = None
        self.last_box = None
        self.last_good = now


# -------------------------------------------------------------------- loop
def run(cfg: dict, display: bool = True) -> None:
    db.init_db(cfg["storage"]["db_path"])
    conn = db.connect(cfg["storage"]["db_path"])
    gallery = db.Gallery(conn)

    rec = Recognizer(cfg["recognition"]["model"], tuple(cfg["recognition"]["det_size"]))
    tracker = _make_tracker(cfg)
    cap = _open_camera(cfg)
    body_cfg = cfg.get("body_detection", {})
    body_enabled = bool(body_cfg.get("enabled", False))
    show_body = bool(cfg.get("display", {}).get("show_body", body_enabled))
    body_model = None
    body_device = "cpu"
    if body_enabled:
        from ultralytics import YOLO
        import torch
        body_model = YOLO(body_cfg.get("model", "yolo11n.pt"))
        body_device = "0" if torch.cuda.is_available() else "cpu"
        print(f"[body-detector] model={body_cfg.get('model', 'yolo11n.pt')} device={body_device}")
    body_boxes = []
    body_frame = 0
    # Last clear face identity associated with a body box. This lets a bowed
    # or briefly blurred face inherit identity from its person's body track.
    body_identity = {}

    rc = cfg["recognition"]
    qc = cfg["quality"]
    cam_id = cfg["camera"]["camera_id"]
    zones = cfg.get("zones", [])
    lost_after = cfg["tracking"]["lost_after_seconds"]

    print(f"[face-attendance] camera={cam_id} device={rec.device} "
           f"gallery={len(gallery.rows)} employees  (press q to quit)")
    if not gallery.rows:
        print("  ! gallery empty -> run enroll.py first")

    tracks: dict[int, TrackState] = {}
    fps, t_prev = 0.0, time.time()

    try:
        if display:
            window = "face-attendance"
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(
                window,
                int(cfg.get("display", {}).get("width", 1280)),
                int(cfg.get("display", {}).get("height", 720)),
            )
        while True:
            ok, frame = cap.read()
            if not ok:
                print("  ! camera read failed")
                break
            now = time.time()
            body_frame += 1
            if body_enabled and body_frame % max(1, int(body_cfg.get("every_n_frames", 1))) == 0:
                body_boxes = _detect_bodies(body_model, frame, cfg, body_device)
                active_keys = {tuple(b) for b in body_boxes}
                body_identity = {
                    k: v for k, v in body_identity.items()
                    if k in active_keys or now - v["last_seen"] <= 5.0
                }

            faces = rec.detect(frame)
            if faces:
                det = sv.Detections(
                    xyxy=np.array([f.bbox for f in faces], dtype=np.float32),
                    confidence=np.array([f.det_score for f in faces], dtype=np.float32),
                )
            else:
                det = sv.Detections(xyxy=np.zeros((0, 4), np.float32),
                                    confidence=np.zeros((0,), np.float32))
            det = tracker.update_with_detections(det)

            seen: set[int] = set()
            for i in range(len(det)):
                tid = det.tracker_id[i]
                if tid is None:
                    continue
                tid = int(tid)
                box = det.xyxy[i]
                seen.add(tid)

                st = tracks.get(tid)
                if st is None:
                    st = tracks[tid] = TrackState(now)
                st.last_seen = now
                st.last_box = box.copy()

                # attach the insightface face that overlaps this track box most;
                # require a minimum IoU so a stale track can't grab a neighbour's face
                if faces:
                    ious = [_iou(faces[j].bbox, box) for j in range(len(faces))]
                    bi = int(np.argmax(ious))
                    face = faces[bi] if ious[bi] >= 0.15 else None
                else:
                    face = None

                good = False
                if face is not None and st.employee is None:
                    cached = _cached_body_identity(body_identity, face.bbox, now)
                    if cached is not None:
                        st.employee, st.score = cached
                if face is not None and st.employee is None:
                    good, reasons, _ = quality.face_quality(face, frame, qc)
                    if good:
                        st.embeddings.append(rec.embed(face))
                        st.last_good = now
                        max_embeddings = int(rc.get("max_embeddings_per_track", 12))
                        if len(st.embeddings) > max_embeddings:
                            st.embeddings = st.embeddings[-max_embeddings:]
                        if len(st.embeddings) >= rc["min_good_frames"]:
                            vec = np.median(np.stack(st.embeddings), axis=0)
                            vec /= (np.linalg.norm(vec) + 1e-9)
                            emp, score, _ = gallery.match(vec, rc["sim_threshold"], rc["margin"])
                            if emp is not None:
                                st.employee, st.score = emp, score
                                for body in body_boxes:
                                    if _body_contains_face(body, face.bbox):
                                        body_identity[tuple(body)] = {
                                            "employee": emp,
                                            "score": score,
                                            "last_seen": now,
                                        }
                                        break
                                cx, cy = _centroid(box)
                                st.zone = _zone_for(cx, cy, frame.shape, zones)
                                st.pos = (cx / frame.shape[1], cy / frame.shape[0])
                                st.event_id = db.open_event(
                                    conn, emp["id"], cam_id, st.zone,
                                    st.first_seen, score, *st.pos,
                                )
                                print(f"  [OK] {emp['name']} ({emp.get('role') or '-'}) "
                                      f"score={score:.2f} zone={st.zone}")

                # A body-cached identity may have been recovered while the
                # face was detected but failed the pose/blur quality gate.
                if st.employee is not None and st.event_id is None:
                    cx, cy = _centroid(box)
                    st.zone = _zone_for(cx, cy, frame.shape, zones)
                    st.pos = (cx / frame.shape[1], cy / frame.shape[0])
                    st.event_id = db.open_event(
                        conn, st.employee["id"], cam_id, st.zone,
                        st.first_seen, st.score, *st.pos,
                    )

                if display:
                    _draw(frame, box, tid, st, good)

            # close tracks we have not seen for `lost_after` seconds
            for tid, st in list(tracks.items()):
                if tid in seen:
                    continue
                if now - st.last_seen > lost_after:
                    if st.event_id is not None:
                        db.close_event(conn, st.event_id, st.last_seen)
                        dur = st.last_seen - st.first_seen
                        name = (st.employee or {}).get("name", "?")
                        print(f"  [LEFT] {name} left  ({dur:.1f}s)")
                    del tracks[tid]

            if display:
                if show_body:
                    for bx, by, bw, bh in body_boxes:
                        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh),
                                      (255, 120, 0), 2)
                        cv2.putText(frame, "body", (bx, max(18, by - 5)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                    (255, 120, 0), 1, cv2.LINE_AA)
                elapsed = max(time.time() - t_prev, 1e-6)
                t_prev = time.time()
                inst = 1.0 / elapsed
                fps = inst if fps == 0.0 else 0.9 * fps + 0.1 * inst
                cv2.putText(frame, f"{fps:5.1f} fps  people:{len(tracks)}  db:{len(gallery.rows)}",
                            (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (200, 200, 200), 1, cv2.LINE_AA)
                cv2.imshow("face-attendance", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("b"):
                    show_body = not show_body
                    print(f"  body overlay: {'ON' if show_body else 'OFF'}")
                if key == ord("q"):
                    break

    except KeyboardInterrupt:
        print("\n  interrupted")
    finally:
        for st in tracks.values():
            if st.event_id is not None:
                db.close_event(conn, st.event_id, st.last_seen)
        cap.release()
        cv2.destroyAllWindows()
        conn.close()


def _draw(frame, box, tid: int, st: TrackState, good: bool) -> None:
    x1, y1, x2, y2 = [int(v) for v in box]
    if st.employee:
        label = f"{st.employee['name']} ({st.employee.get('role') or '-'}) {st.score:.2f}"
        color = (0, 200, 0)
    else:
        label = f"track {tid}" + (" | ok" if good else "")
        color = (0, 165, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
    cv2.putText(frame, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 0, 0), 1, cv2.LINE_AA)
