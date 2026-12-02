"""SQLite storage: employees, embeddings, and presence events."""
from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS employees (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,
    role        TEXT,
    department  TEXT,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id INTEGER NOT NULL REFERENCES employees(id) ON DELETE CASCADE,
    vector      BLOB NOT NULL,
    source      TEXT,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id INTEGER NOT NULL REFERENCES employees(id),
    camera_id   TEXT NOT NULL,
    zone        TEXT,
    enter_ts    TEXT NOT NULL,
    enter_epoch REAL,
    exit_ts     TEXT,
    exit_epoch  REAL,
    duration_s  REAL,
    confidence  REAL,
    x           REAL,
    y           REAL
);
CREATE INDEX IF NOT EXISTS idx_events_emp  ON events(employee_id, enter_ts);
CREATE INDEX IF NOT EXISTS idx_events_open ON events(employee_id, camera_id, exit_ts);
"""


def iso(ts: float | None = None) -> str:
    ts = dt.datetime.now().timestamp() if ts is None else ts
    return dt.datetime.fromtimestamp(ts).isoformat(timespec="seconds")


def connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str | Path) -> None:
    conn = connect(db_path)
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()


# ---------------------------------------------------------------- employees
def upsert_employee(conn, name: str, role: str | None, department: str | None) -> int:
    row = conn.execute("SELECT id FROM employees WHERE name = ?", (name,)).fetchone()
    if row:
        conn.execute(
            "UPDATE employees SET role = COALESCE(?, role), department = COALESCE(?, department) WHERE id = ?",
            (role, department, row["id"]),
        )
        conn.commit()
        return int(row["id"])
    cur = conn.execute(
        "INSERT INTO employees (name, role, department, created_at) VALUES (?, ?, ?, ?)",
        (name, role, department, iso()),
    )
    conn.commit()
    return int(cur.lastrowid)


def add_embedding(conn, employee_id: int, vector: np.ndarray, source: str | None) -> None:
    v = np.asarray(vector, dtype=np.float32)
    v = v / (np.linalg.norm(v) + 1e-9)
    conn.execute(
        "INSERT INTO embeddings (employee_id, vector, source, created_at) VALUES (?, ?, ?, ?)",
        (employee_id, v.tobytes(), source, iso()),
    )
    conn.commit()


# ------------------------------------------------------------------ gallery
class Gallery:
    """Averaged, L2-normalised embedding per employee, for 1:N matching."""

    def __init__(self, conn: sqlite3.Connection):
        self.rows: list[dict] = []
        self.matrix = np.zeros((0, 512), dtype=np.float32)
        self.reload(conn)

    def reload(self, conn: sqlite3.Connection) -> None:
        emps = {r["id"]: dict(r) for r in conn.execute("SELECT * FROM employees")}
        buckets: dict[int, list[np.ndarray]] = {}
        for r in conn.execute("SELECT employee_id, vector FROM embeddings"):
            if r["employee_id"] not in emps:
                continue
            vec = np.frombuffer(r["vector"], dtype=np.float32)
            buckets.setdefault(r["employee_id"], []).append(vec)

        rows, mats = [], []
        for emp_id, vecs in buckets.items():
            mean = np.mean(np.stack(vecs), axis=0)
            mean = mean / (np.linalg.norm(mean) + 1e-9)
            rows.append(emps[emp_id])
            mats.append(mean)

        self.rows = rows
        self.matrix = np.stack(mats).astype(np.float32) if mats else np.zeros((0, 512), np.float32)

    def match(self, vec: np.ndarray, threshold: float, margin: float):
        """Return (employee_row | None, best_score, best_minus_second)."""
        if len(self.matrix) == 0:
            return None, 0.0, 0.0
        sims = self.matrix @ np.asarray(vec, dtype=np.float32)
        order = np.argsort(sims)[::-1]
        best = int(order[0])
        score = float(sims[best])
        second = float(sims[order[1]]) if len(order) > 1 else -1.0
        if score >= threshold and (score - second) >= margin:
            return self.rows[best], score, score - second
        return None, score, score - second


# ------------------------------------------------------------------- events
def find_open_event(conn, employee_id: int, camera_id: str):
    return conn.execute(
        "SELECT id FROM events WHERE employee_id = ? AND camera_id = ? AND exit_ts IS NULL "
        "ORDER BY id DESC LIMIT 1",
        (employee_id, camera_id),
    ).fetchone()


def open_event(conn, employee_id: int, camera_id: str, zone: str | None,
               ts: float, confidence: float, x: float, y: float) -> int:
    existing = find_open_event(conn, employee_id, camera_id)
    if existing:
        # Same person already "present" on this camera (e.g. re-detected track).
        return int(existing["id"])
    cur = conn.execute(
        "INSERT INTO events (employee_id, camera_id, zone, enter_ts, enter_epoch, confidence, x, y) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (employee_id, camera_id, zone, iso(ts), ts, confidence, x, y),
    )
    conn.commit()
    return int(cur.lastrowid)


def close_event(conn, event_id: int, ts: float) -> None:
    row = conn.execute(
        "SELECT enter_ts, enter_epoch FROM events WHERE id = ?", (event_id,)
    ).fetchone()
    if not row:
        return
    if row["enter_epoch"] is not None:
        enter = float(row["enter_epoch"])
    else:
        enter_dt = dt.datetime.fromisoformat(row["enter_ts"])
        try:
            enter = enter_dt.timestamp()
        except (OSError, OverflowError, ValueError):
            # Windows cannot .timestamp() naive pre-1970 datetimes; treat as UTC.
            enter = enter_dt.replace(tzinfo=dt.timezone.utc).timestamp()
    conn.execute(
        "UPDATE events SET exit_ts = ?, exit_epoch = ?, duration_s = ? WHERE id = ?",
        (iso(ts), ts, max(0.0, ts - enter), event_id),
    )
    conn.commit()
