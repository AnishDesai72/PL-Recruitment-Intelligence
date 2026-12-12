"""
src/data/review_exporter.py
===========================
Exports the manual review queue for unaccepted or ambiguous matches (Section 7.5).

Outputs `data/reference/manual_review/review_queue_<date>.csv` with:
- source_player_id (row key)
- raw_name
- raw_club
- season
- age / born
- candidate_1_id, candidate_1_name, candidate_1_score
- candidate_2_id, candidate_2_name, candidate_2_score
- candidate_3_id, candidate_3_name, candidate_3_score
- match_rule
- appearances_check_passed
- decision (empty, for human input)
"""

from __future__ import annotations

import csv
import datetime
import logging
from pathlib import Path
from typing import Any

from src.data.matcher import MatchResult
from src.data.stats_loader import StatsPlayerRow

logger = logging.getLogger(__name__)

_DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent.parent / "data" / "reference" / "manual_review"
)


class ReviewQueueExporter:
    """Exports matches needing manual review to a standardized CSV format."""

    def __init__(self, output_dir: Path | str | None = None) -> None:
        self.output_dir = Path(output_dir) if output_dir else _DEFAULT_OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export(
        self,
        matches: list[MatchResult],
        stats_by_id: dict[Any, StatsPlayerRow],
        player_names_by_id: dict[int, str],
        appearances_outcomes: dict[Any, bool | None] | None = None,
        date_str: str | None = None,
    ) -> Path:
        """Export matches with review_status == 'needs_review' to CSV.

        Parameters
        ----------
        matches:
            List of MatchResult objects.
        stats_by_id:
            Map of source_player_id -> StatsPlayerRow.
        player_names_by_id:
            Map of db player_id -> full_name for candidate display.
        appearances_outcomes:
            Optional map of source_player_id -> check_passed (bool/None).
        date_str:
            Optional YYYY-MM-DD string. Defaults to today's date.

        Returns
        -------
        Path
            Path to the written review queue CSV file.
        """
        if date_str is None:
            date_str = datetime.date.today().isoformat()

        out_path = self.output_dir / f"review_queue_{date_str}.csv"
        needs_review_matches = [m for m in matches if m.review_status == "needs_review"]

        logger.info(
            "Exporting %d matches needing review to %s",
            len(needs_review_matches),
            out_path,
        )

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

        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            use_tuple_keys = any(isinstance(k, tuple) for k in stats_by_id)

            for m in needs_review_matches:
                key: Any = (m.source_player_id, m.season) if use_tuple_keys else m.source_player_id
                s_row = stats_by_id[key]
                app_check = (
                    appearances_outcomes.get(key, appearances_outcomes.get(m.source_player_id))
                    if appearances_outcomes
                    else None
                )

                row_dict: dict[str, Any] = {
                    "source_player_id": m.source_player_id,
                    "source_name_raw": m.source_name_raw,
                    "source_club_raw": m.source_club_raw,
                    "source_league_raw": m.source_league_raw,
                    "season": m.season,
                    "age": s_row.age if s_row.age is not None else "",
                    "born": s_row.born if s_row.born is not None else "",
                    "match_rule": m.match_rule,
                    "appearances_check_passed": (str(app_check) if app_check is not None else ""),
                    "candidate_1_id": "",
                    "candidate_1_name": "",
                    "candidate_1_score": "",
                    "candidate_2_id": "",
                    "candidate_2_name": "",
                    "candidate_2_score": "",
                    "candidate_3_id": "",
                    "candidate_3_name": "",
                    "candidate_3_score": "",
                    "decision": "",
                }

                for idx, cand in enumerate(m.candidates[:3]):
                    num = idx + 1
                    c_name = player_names_by_id.get(cand.player_id, "")
                    row_dict[f"candidate_{num}_id"] = cand.player_id
                    row_dict[f"candidate_{num}_name"] = c_name
                    row_dict[f"candidate_{num}_score"] = f"{cand.score:.3f}"

                writer.writerow(row_dict)

        logger.info("Review queue successfully written to %s", out_path)
        return out_path
