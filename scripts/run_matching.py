"""
scripts/run_matching.py
=======================
CLI runner for Prompt 5 — Identity Matching Engine & Validation Pipeline.

Usage
-----
    python scripts/run_matching.py

Orchestrates:
1. Loading stats rows from player_seasons.csv
2. Querying backbone players and season-time squad memberships from database
3. Running cascading identity matching rules (A–F)
4. Cross-checking accepted matches against Transfermarkt appearances
5. Persisting mappings and candidate rankings to Postgres (idempotent & protecting manual edits)
6. Exporting manual review queue CSV to data/reference/manual_review/
7. Printing detailed summary metrics
"""

from __future__ import annotations

import logging
import sys
from collections import defaultdict
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from sqlalchemy import text  # noqa: E402
from sqlalchemy.engine import Engine  # noqa: E402

from src.data.appearances_validator import AppearancesValidator  # noqa: E402
from src.data.matcher import IdentityMatcher, MatchResult  # noqa: E402
from src.data.review_exporter import ReviewQueueExporter  # noqa: E402
from src.data.stats_loader import StatsPlayerRow, load_stats_rows  # noqa: E402
from src.db.connection import get_engine  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_matching")

_BATCH_SIZE = 500


def run_identity_matching(engine: Engine) -> dict:
    """Execute the full identity matching and validation pipeline.

    Returns summary metrics dict.
    """
    logger.info("Step 1 — Load backbone players and squad memberships from DB")
    with engine.connect() as conn:
        players_db = (
            conn.execute(
                text(
                    "SELECT player_id, full_name, name_normalized, date_of_birth "
                    "FROM recruitment.players"
                )
            )
            .mappings()
            .all()
        )

        memberships_db = (
            conn.execute(
                text("SELECT player_id, club_id, season " "FROM recruitment.squad_membership")
            )
            .mappings()
            .all()
        )

        tm_mappings_db = conn.execute(
            text(
                "SELECT player_id, source_player_id "
                "FROM recruitment.player_source_mapping "
                "WHERE source_system = 'transfermarkt'"
            )
        ).fetchall()

        # Existing manual decisions that must never be overwritten
        protected_rows = conn.execute(
            text(
                "SELECT source_player_id, source_season "
                "FROM recruitment.player_source_mapping "
                "WHERE source_system = 'top5_merged' "
                "  AND (match_method = 'manual_review' OR review_status IN ('manual_accepted', 'rejected'))"
            )
        ).fetchall()

    protected_keys = {(row[0], row[1]) for row in protected_rows}
    logger.info(
        "Loaded %d players, %d memberships, %d TM mappings, %d protected manual mappings.",
        len(players_db),
        len(memberships_db),
        len(tm_mappings_db),
        len(protected_keys),
    )

    db_to_tm_map: dict[int, int] = {r[0]: int(r[1]) for r in tm_mappings_db}
    player_names_map: dict[int, str] = {p["player_id"]: p["full_name"] for p in players_db}

    logger.info("Step 2 — Load and standardise top-5 stats rows")
    stats_rows = load_stats_rows()
    stats_by_id: dict[tuple[str, str], StatsPlayerRow] = {
        (r.source_player_id, r.season): r for r in stats_rows
    }

    logger.info("Step 3 — Run IdentityMatcher cascade rules A–F")
    matcher = IdentityMatcher()
    matcher.index_backbone(list(players_db), list(memberships_db))
    match_results = matcher.match_all(stats_rows)

    logger.info("Step 4 — Cross-check matches against Transfermarkt appearances")
    validator = AppearancesValidator()
    validator.load_transfermarkt_appearances()
    appearances_outcomes, validation_report = validator.validate_all(
        match_results, stats_by_id, db_to_tm_map
    )

    logger.info("Step 5 — Persist mappings into database")
    _persist_mappings(engine, match_results, appearances_outcomes, protected_keys)

    logger.info("Step 6 — Export manual review queue")
    exporter = ReviewQueueExporter()
    queue_path = exporter.export(match_results, stats_by_id, player_names_map, appearances_outcomes)

    # Compute summary breakdown by league
    league_breakdown: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "auto_accepted": 0, "needs_review": 0}
    )
    rule_counts: dict[str, int] = defaultdict(int)

    for m in match_results:
        lg = m.source_league_raw or "Unknown"
        league_breakdown[lg]["total"] += 1
        league_breakdown[lg][m.review_status] += 1
        rule_counts[m.match_rule] += 1

    summary = {
        "total_stats_rows": len(match_results),
        "rule_counts": dict(rule_counts),
        "league_breakdown": dict(league_breakdown),
        "validation_report": validation_report,
        "review_queue_path": str(queue_path),
    }

    return summary


def _persist_mappings(
    engine: Engine,
    matches: list[MatchResult],
    appearances_outcomes: dict[tuple[str, str], bool | None],
    protected_keys: set[tuple[str, str]],
) -> None:
    """Upsert mapping records and candidate rankings to Postgres."""
    with engine.begin() as conn:
        for i in range(0, len(matches), _BATCH_SIZE):
            chunk = matches[i : i + _BATCH_SIZE]
            for m in chunk:
                # Do not overwrite protected manual decisions
                if (m.source_player_id, m.season) in protected_keys:
                    continue

                app_check = appearances_outcomes.get((m.source_player_id, m.season))
                score_val = (
                    round(float(m.match_confidence), 3) if m.match_confidence is not None else None
                )

                # Upsert into player_source_mapping
                res = conn.execute(
                    text("""
                        INSERT INTO recruitment.player_source_mapping
                            (player_id, source_system, source_player_id,
                             source_name_raw, source_name_norm, source_club_raw,
                             source_season, match_confidence, match_method,
                             match_rule, review_status, appearances_check_passed)
                        VALUES
                            (:pid, 'top5_merged', :sid,
                             :raw_name, :norm_name, :raw_club,
                             :season, :conf, :method,
                             :rule, :status, :app_check)
                        ON CONFLICT (source_system, source_player_id, COALESCE(source_season, ''))
                        DO UPDATE SET
                            player_id = EXCLUDED.player_id,
                            source_name_raw = EXCLUDED.source_name_raw,
                            source_name_norm = EXCLUDED.source_name_norm,
                            source_club_raw = EXCLUDED.source_club_raw,
                            match_confidence = EXCLUDED.match_confidence,
                            match_method = EXCLUDED.match_method,
                            match_rule = EXCLUDED.match_rule,
                            review_status = EXCLUDED.review_status,
                            appearances_check_passed = EXCLUDED.appearances_check_passed
                        RETURNING mapping_id
                        """),
                    {
                        "pid": m.player_id,
                        "sid": m.source_player_id,
                        "raw_name": m.source_name_raw,
                        "norm_name": m.source_name_norm,
                        "raw_club": m.source_club_raw,
                        "season": m.season,
                        "conf": score_val,
                        "method": m.match_method,
                        "rule": m.match_rule,
                        "status": m.review_status,
                        "app_check": app_check,
                    },
                ).scalar()

                mapping_id = res

                # Candidates
                if mapping_id and m.candidates:
                    # Clean existing candidates for this mapping
                    conn.execute(
                        text(
                            "DELETE FROM recruitment.player_mapping_candidates "
                            "WHERE mapping_id = :mid"
                        ),
                        {"mid": mapping_id},
                    )
                    for cand in m.candidates:
                        conn.execute(
                            text("""
                                INSERT INTO recruitment.player_mapping_candidates
                                    (mapping_id, player_id, candidate_score, candidate_rank)
                                VALUES
                                    (:mid, :pid, :score, :rank)
                                ON CONFLICT (mapping_id, player_id) DO NOTHING
                                """),
                            {
                                "mid": mapping_id,
                                "pid": cand.player_id,
                                "score": round(cand.score, 3),
                                "rank": cand.rank,
                            },
                        )


def main() -> None:
    engine = get_engine()
    logger.info("Starting Prompt 5 — Identity Matching Engine Pipeline")
    summary = run_identity_matching(engine)

    print("\n=======================================================")
    print("      IDENTITY MATCHING & VALIDATION SUMMARY REPORT   ")
    print("=======================================================")
    print(f"Total stats rows processed: {summary['total_stats_rows']:,}")
    print("\nMatches by Rule:")
    for rule, count in sorted(summary["rule_counts"].items()):
        pct = (count / summary["total_stats_rows"]) * 100
        print(f"  Rule {rule:<6}: {count:>5,}  ({pct:>5.1f}%)")

    rep = summary["validation_report"]
    print("\nAppearances Cross-Check (§7.4):")
    print(f"  Total checked         : {rep.total_checked:,}")
    print(f"  Passed (kept auto)    : {rep.passed:,}  ({rep.overall_pass_rate * 100:.1f}%)")
    print(f"  Failed (downgraded)   : {rep.failed:,}")
    print(f"  Skipped (no TM record): {rep.skipped_no_appearances:,}")

    print("\nLeague Breakdown & Review Queue Sizes:")
    print(
        f"  {'League':<24} {'Total':>7} {'Accepted':>10} {'Needs Review':>14} {'Review %':>10} {'App Pass %':>12}"
    )
    print("  " + "-" * 81)
    for lg, data in sorted(summary["league_breakdown"].items()):
        tot = data["total"]
        acc = data["auto_accepted"]
        nr = data["needs_review"]
        nr_pct = (nr / tot * 100) if tot > 0 else 0.0
        app_pass_pct = rep.league_pass_rates.get(lg, 0.0) * 100
        print(f"  {lg:<24} {tot:>7,} {acc:>10,} {nr:>14,} {nr_pct:>9.1f}% {app_pass_pct:>11.1f}%")

    print(f"\nReview queue CSV exported to:\n  {summary['review_queue_path']}")
    print("=======================================================\n")


if __name__ == "__main__":
    main()
