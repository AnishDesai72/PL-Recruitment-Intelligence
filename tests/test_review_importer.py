"""
tests/test_review_importer.py
=============================
Tests for manual review queue import (Prompt 5b / Section 7.5).
"""

from __future__ import annotations

import csv
from pathlib import Path

from src.data.review_importer import import_manual_reviews
from src.db.connection import get_engine


def test_import_manual_reviews_dry_run(tmp_path: Path):
    engine = get_engine()
    csv_file = tmp_path / "review_queue_test.csv"
    fieldnames = [
        "source_player_id",
        "source_name_raw",
        "source_club_raw",
        "source_league_raw",
        "season",
        "age",
        "born",
        "match_rule",
        "appearances_check_passed",
        "candidate_1_id",
        "candidate_1_name",
        "candidate_1_score",
        "candidate_2_id",
        "candidate_2_name",
        "candidate_2_score",
        "candidate_3_id",
        "candidate_3_name",
        "candidate_3_score",
        "decision",
    ]

    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "source_player_id": "top5_nonexistent_1",
                "season": "2024-25",
                "decision": "",  # skipped
            }
        )
        writer.writerow(
            {
                "source_player_id": "top5_nonexistent_2",
                "season": "2024-25",
                "decision": "REJECT",  # rejected
            }
        )
        writer.writerow(
            {
                "source_player_id": "top5_nonexistent_3",
                "season": "2024-25",
                "decision": "12345",  # accepted
            }
        )

    summary = import_manual_reviews(engine, csv_file)
    assert summary.total_rows == 3
    assert summary.skipped_empty_count == 1
    assert summary.rejected_count == 1
    assert summary.accepted_count == 1
