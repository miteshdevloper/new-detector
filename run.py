"""Run live face attendance.

    python run.py                 # with preview window
    python run.py --no-display    # headless (e.g. a fixed entrance box)
    python run.py --config other.yaml
"""
from __future__ import annotations

import argparse

from app.config import load_config
from app.pipeline import run


def main() -> None:
    ap = argparse.ArgumentParser(description="Live face attendance")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--no-display", action="store_true", help="run headless")
    args = ap.parse_args()

    cfg = load_config(args.config)
    run(cfg, display=not args.no_display)


if __name__ == "__main__":
    main()
