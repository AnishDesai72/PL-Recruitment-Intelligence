"""
scripts/load_backbone.py
=========================
CLI runner for Prompt 4 — load player backbone and squad membership.

Usage
-----
    python scripts/load_backbone.py

Requires WSL2 PostgreSQL running:
    wsl -u root -d Ubuntu -- service postgresql start
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# noqa: E402
from src.data.backbone import load_players_backbone  # noqa: E402
from src.db.connection import get_engine  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("load_backbone")


def main() -> None:
    engine = get_engine()
    raw_data_dir = project_root / "data" / "raw"
    logger.info("Starting Prompt 4 — Player Backbone & Squad Staging")
    summary = load_players_backbone(engine, raw_data_dir)
    print("\n=== SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k}: {v:,}")
    print("=== DONE ===\n")


if __name__ == "__main__":
    main()
