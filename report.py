"""Daily attendance report from the events table.

    python report.py                 # today
    python report.py --date 2026-12-02
"""
from __future__ import annotations

import argparse
import datetime as dt

from app import db
from app.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser(description="Daily attendance summary")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--date", default=dt.date.today().isoformat())
    args = ap.parse_args()

    cfg = load_config(args.config)
    conn = db.connect(cfg["storage"]["db_path"])

    rows = conn.execute(
        """
        SELECT e.name, e.role, e.department,
               COUNT(*) AS visits,
               MIN(ev.enter_ts) AS first_seen,
               MAX(COALESCE(ev.exit_ts, ev.enter_ts)) AS last_seen,
               SUM(COALESCE(ev.duration_s,
                   strftime('%s','now') - COALESCE(ev.enter_epoch,
                                                   strftime('%s', ev.enter_ts)))) AS total_s,
               GROUP_CONCAT(DISTINCT ev.zone) AS zones
        FROM events ev JOIN employees e ON e.id = ev.employee_id
        WHERE date(ev.enter_ts) = ?
        GROUP BY e.id
        ORDER BY total_s DESC
        """,
        (args.date,),
    ).fetchall()

    print(f"\nAttendance for {args.date}")
    print("-" * 92)
    if not rows:
        print("  (no events)")
    else:
        print(f"{'name':<22}{'role':<14}{'first':<10}{'last':<10}{'total':>10}  zones")
        for r in rows:
            total = int(r["total_s"] or 0)
            dur = f"{total // 3600}h{(total % 3600) // 60:02d}m"
            first = (r["first_seen"] or "")[11:19]
            last = (r["last_seen"] or "")[11:19]
            print(f"{r['name']:<22}{(r['role'] or '-'):<14}{first:<10}{last:<10}{dur:>10}  {r['zones'] or '-'}")
    print("-" * 92)
    print(f"employees present: {len(rows)}\n")
    conn.close()


if __name__ == "__main__":
    main()
