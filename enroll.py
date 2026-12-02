"""Enrol an employee, or list who is enrolled.

Examples
--------
# From image files (best: 4-6 photos, varied angle/lighting)
python enroll.py --name "Ayesha Khan" --role "Engineer" --dept "R&D" \
    --images a1.jpg a2.jpg a3.jpg a4.jpg

# From the webcam (SPACE to capture each shot)
python enroll.py --name "Ayesha Khan" --role "Engineer" --dept "R&D" --camera --shots 5

# List enrolled employees
python enroll.py --list
"""
from __future__ import annotations

import argparse

from app import db
from app.config import load_config
from app.enrollment import enrol_from_camera, enrol_from_images
from app.recognize import Recognizer


def main() -> None:
    ap = argparse.ArgumentParser(description="Enrol employees for face attendance")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--name")
    ap.add_argument("--role", default=None)
    ap.add_argument("--dept", default=None)
    ap.add_argument("--images", nargs="+", default=None)
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    db.init_db(cfg["storage"]["db_path"])
    conn = db.connect(cfg["storage"]["db_path"])

    if args.list:
        rows = conn.execute(
            "SELECT e.id, e.name, e.role, e.department, COUNT(m.id) AS n "
            "FROM employees e LEFT JOIN embeddings m ON m.employee_id = e.id "
            "GROUP BY e.id ORDER BY e.name"
        ).fetchall()
        if not rows:
            print("no employees enrolled yet")
        for r in rows:
            print(f"  [{r['id']:>3}] {r['name']:<24} {r['role'] or '-':<16} "
                  f"{r['department'] or '-':<12} embeddings={r['n']}")
        return

    if not args.name:
        ap.error("--name is required (or use --list)")

    rec = Recognizer(cfg["recognition"]["model"], tuple(cfg["recognition"]["det_size"]))
    print(f"loading model on {rec.device} ...")

    if args.camera:
        emp_id, n = enrol_from_camera(conn, rec, cfg, args.name, args.role, args.dept, args.shots)
    elif args.images:
        emp_id, n = enrol_from_images(conn, rec, cfg, args.name, args.role, args.dept, args.images)
    else:
        ap.error("provide --images ... or --camera")

    print(f"\nDone: '{args.name}' (id={emp_id}) with {n} embedding(s).")
    if n == 0:
        print("!! zero usable photos - re-shoot with a clear, frontal face.")
    conn.close()


if __name__ == "__main__":
    main()
