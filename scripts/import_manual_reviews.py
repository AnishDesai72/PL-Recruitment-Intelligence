"""
scripts/import_manual_reviews.py
================================
CLI runner for Prompt 5b — Import manual review decisions.

Usage
-----
    python scripts/import_manual_reviews.py [path_to_review_csv]
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data.review_importer import import_manual_reviews  # noqa: E402
from src.db.connection import get_engine  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("import_manual_reviews")


def main() -> None:
    engine = get_engine()
    csv_path = sys.argv[1] if len(sys.argv) > 1 else None
    summary = import_manual_reviews(engine, csv_path)

    print("\n=== MANUAL REVIEW IMPORT SUMMARY ===")
    print(f"  Total review rows evaluated: {summary.total_rows:,}")
    print(f"  Decisions imported (accepted): {summary.accepted_count:,}")
    print(f"  Decisions imported (rejected): {summary.rejected_count:,}")
    print(f"  Pending without decision     : {summary.skipped_empty_count:,}")
    print("=== DONE ===\n")


if __name__ == "__main__":
    main()
