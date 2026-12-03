"""Serve the local futuristic dashboard preview.

Run:
    D:\face-attendance\.venv\Scripts\python.exe ui_server.py
Then open http://127.0.0.1:8766
"""
from __future__ import annotations

import http.server
import json
import sqlite3
import socketserver
from pathlib import Path
from urllib.parse import urlparse


ROOT = Path(__file__).parent / "web"
DB = Path(__file__).parent / "attendance.db"


def _json(payload):
    return json.dumps(payload).encode("utf-8")


def dashboard_data():
    if not DB.exists():
        return {"employees": [], "events": []}
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    employees = [dict(r) for r in conn.execute(
        "SELECT id,name,role,department,created_at FROM employees ORDER BY name"
    )]
    events = [dict(r) for r in conn.execute(
        """SELECT ev.id, e.name, e.role, e.department, ev.camera_id, ev.zone,
                  ev.enter_ts, ev.exit_ts, ev.duration_s, ev.confidence
           FROM events ev JOIN employees e ON e.id=ev.employee_id
           ORDER BY ev.id DESC LIMIT 100"""
    )]
    conn.close()
    return {"employees": employees, "events": events}


class DashboardHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/dashboard":
            body = _json(dashboard_data())
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path in ("/", "/index.html"):
            self.path = "/index.html"
        return super().do_GET()

    def log_message(self, fmt, *args):
        print("[ui] " + fmt % args)


if __name__ == "__main__":
    with socketserver.ThreadingTCPServer(("127.0.0.1", 8767), DashboardHandler) as server:
        print("Dashboard: http://127.0.0.1:8767")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
