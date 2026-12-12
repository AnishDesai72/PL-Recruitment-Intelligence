"""
src/data/review_importer.py
===========================
Imports human review decisions from manual review CSVs (Section 7.5).

Reads decision rows from `data/reference/manual_review/review_queue_<date>.csv`:
- If decision is 'REJECT': review_status = 'rejected', player_id = NULL
- If decision is an integer player_id: review_status = 'manual_accepted', player_id = int
Sets match_method = 'manual_review' and reviewed_at = now().
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)

_DEFAULT_REVIEW_DIR = (
    Path(__file__).resolve().parent.parent.parent / "data" / "reference" / "manual_review"
)


@dataclass(frozen=True)
class ImportDecisionsSummary:
    """Summary of imported review decisions."""

    total_rows: int
    accepted_count: int
    rejected_count: int
    skipped_empty_count: int


def import_manual_reviews(
    engine: Engine,
    csv_path: str | Path | None = None,
) -> ImportDecisionsSummary:
    """Import decisions from review queue CSV and update player_source_mapping.

    Parameters
    ----------
    engine:
        SQLAlchemy engine connected to recruitment database.
    csv_path:
        Path to manual review CSV. If None, the latest review_queue_*.csv is used.

    Returns
    -------
    ImportDecisionsSummary
        Counts of accepted, rejected, and skipped decisions.
    """
    if csv_path is None:
        files = sorted(_DEFAULT_REVIEW_DIR.glob("review_queue_*.csv"))
        if not files:
            logger.info(
                "No review queue files found in %s; nothing to import.", _DEFAULT_REVIEW_DIR
            )
            return ImportDecisionsSummary(0, 0, 0, 0)
        path = files[-1]
    else:
        path = Path(csv_path)

    if not path.exists():
        raise FileNotFoundError(f"Review CSV not found: {path}")

    logger.info("Importing manual review decisions from %s", path)

    total_rows = 0
    accepted_count = 0
    rejected_count = 0
    skipped_empty_count = 0

    updates: list[dict] = []

    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_rows += 1
            decision = row.get("decision", "").strip()
            sid = row.get("source_player_id", "").strip()
            season = row.get("season", "").strip()

            if not decision:
                skipped_empty_count += 1
                continue

            if decision.upper() == "REJECT":
                updates.append(
                    {
                        "sid": sid,
                        "season": season,
                        "pid": None,
                        "status": "rejected",
                    }
                )
                rejected_count += 1
            elif decision.isdigit():
                updates.append(
                    {
                        "sid": sid,
                        "season": season,
                        "pid": int(decision),
                        "status": "manual_accepted",
                    }
                )
                accepted_count += 1
            else:
                logger.warning(
                    "Invalid decision value '%s' for source_player_id=%s, season=%s; skipping.",
                    decision,
                    sid,
                    season,
                )
                skipped_empty_count += 1

    if updates:
        with engine.begin() as conn:
            for u in updates:
                conn.execute(
                    text("""
                        UPDATE recruitment.player_source_mapping
                        SET player_id = :pid,
                            review_status = :status,
                            match_method = 'manual_review',
                            match_rule = 'MANUAL',
                            reviewed_at = now()
                        WHERE source_system = 'top5_merged'
                          AND source_player_id = :sid
                          AND source_season = :season
                        """),
                    u,
                )

    logger.info(
        "Manual review import complete: %d total, %d accepted, %d rejected, %d skipped without decision.",
        total_rows,
        accepted_count,
        rejected_count,
        skipped_empty_count,
    )
    return ImportDecisionsSummary(
        total_rows=total_rows,
        accepted_count=accepted_count,
        rejected_count=rejected_count,
        skipped_empty_count=skipped_empty_count,
    )
