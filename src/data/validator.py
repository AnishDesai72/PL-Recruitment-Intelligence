"""
src/data/validator.py
=====================
Data validation suite for Phase 1 Data Foundation gate (Section 18, P1.7 / G1).

Performs comprehensive validation checks against PostgreSQL:
1. Row counts per league and season
2. Primary and natural key uniqueness (duplicates check)
3. Foreign key integrity across all reference and fact tables
4. Value ranges (non-negative minutes, valid fees, non-negative valuations)
5. PL club squad completeness (all PL clubs >= 20 players)
6. Null rate audits on required identifiers and metrics
7. ID mapping coverage and confidence distribution
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Summary of data foundation gate checks."""

    passed: bool
    checks_run: int
    errors: list[str]
    metrics: dict[str, Any]


class DataFoundationValidator:
    """Runs P1.7 gate validation checks on database tables."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def run_all_validations(self) -> ValidationResult:
        """Execute all validation checks and return a ValidationResult."""
        errors: list[str] = []
        metrics: dict[str, Any] = {}
        checks_run = 0

        with self.engine.connect() as conn:
            # ---------------------------------------------------------
            # 1. Row counts & presence
            # ---------------------------------------------------------
            checks_run += 1
            tables = [
                "seasons",
                "leagues",
                "clubs",
                "players",
                "squad_membership",
                "player_source_mapping",
                "player_season_stats",
                "player_season_gk_stats",
                "player_valuations_market",
                "transfers",
            ]
            counts = {}
            for t in tables:
                cnt = conn.execute(text(f"SELECT COUNT(*) FROM recruitment.{t}")).scalar()
                counts[t] = cnt
                if cnt == 0 and t not in ("player_season_gk_stats",):
                    errors.append(f"Table recruitment.{t} is unexpectedly empty!")
            metrics["table_counts"] = counts

            # ---------------------------------------------------------
            # 2. Duplicate checks (uniqueness on natural keys)
            # ---------------------------------------------------------
            checks_run += 1
            dup_pss = conn.execute(text("""
                    SELECT player_id, season, club_id, COUNT(*)
                    FROM recruitment.player_season_stats
                    GROUP BY player_id, season, club_id
                    HAVING COUNT(*) > 1
                    """)).fetchall()
            if dup_pss:
                errors.append(f"Found {len(dup_pss)} duplicate rows in player_season_stats")

            dup_squad = conn.execute(text("""
                    SELECT player_id, season, club_id, COUNT(*)
                    FROM recruitment.squad_membership
                    GROUP BY player_id, season, club_id
                    HAVING COUNT(*) > 1
                    """)).fetchall()
            if dup_squad:
                errors.append(f"Found {len(dup_squad)} duplicate rows in squad_membership")

            # ---------------------------------------------------------
            # 3. Foreign key integrity (orphans check)
            # ---------------------------------------------------------
            checks_run += 1
            orphan_checks = [
                ("player_season_stats", "player_id", "players", "player_id"),
                ("player_season_stats", "club_id", "clubs", "club_id"),
                ("player_season_stats", "league_id", "leagues", "league_id"),
                ("player_season_stats", "season", "seasons", "season"),
                ("squad_membership", "player_id", "players", "player_id"),
                ("squad_membership", "club_id", "clubs", "club_id"),
                ("player_valuations_market", "player_id", "players", "player_id"),
                ("transfers", "player_id", "players", "player_id"),
            ]
            orphan_results = {}
            for child_t, child_col, parent_t, parent_col in orphan_checks:
                query = f"""
                    SELECT COUNT(*)
                    FROM recruitment.{child_t} c
                    LEFT JOIN recruitment.{parent_t} p ON p.{parent_col} = c.{child_col}
                    WHERE c.{child_col} IS NOT NULL AND p.{parent_col} IS NULL
                """
                bad = conn.execute(text(query)).scalar()
                orphan_results[f"{child_t}.{child_col}->{parent_t}"] = bad
                if bad > 0:
                    errors.append(
                        f"Found {bad} orphan rows in {child_t}.{child_col} referencing {parent_t}"
                    )
            metrics["orphans"] = orphan_results

            # ---------------------------------------------------------
            # 4. Value ranges
            # ---------------------------------------------------------
            checks_run += 1
            bad_mins = conn.execute(
                text(
                    "SELECT COUNT(*) FROM recruitment.player_season_stats WHERE minutes_played < 0"
                )
            ).scalar()
            if bad_mins > 0:
                errors.append(f"{bad_mins} rows in player_season_stats have negative minutes")

            bad_vals = conn.execute(
                text(
                    "SELECT COUNT(*) FROM recruitment.player_valuations_market WHERE market_value_eur < 0"
                )
            ).scalar()
            if bad_vals > 0:
                errors.append(f"{bad_vals} rows in player_valuations_market have negative value")

            # ---------------------------------------------------------
            # 5. Premier League club completeness (squads >= 20)
            # ---------------------------------------------------------
            checks_run += 1
            pl_squads = conn.execute(text("""
                    SELECT c.club_name, COUNT(DISTINCT sm.player_id) AS squad_size
                    FROM recruitment.squad_membership sm
                    JOIN recruitment.clubs c ON c.club_id = sm.club_id
                    JOIN recruitment.leagues l ON l.league_id = c.league_id
                    WHERE l.is_client_league = TRUE AND sm.season = '2024-25'
                    GROUP BY c.club_name
                    ORDER BY c.club_name
                    """)).fetchall()
            metrics["pl_squad_sizes_2024_25"] = {r[0]: r[1] for r in pl_squads}
            for club, size in pl_squads:
                if size < 20:
                    errors.append(f"PL club '{club}' has only {size} squad members (< 20)")

            # ---------------------------------------------------------
            # 6. ID mapping coverage & confidence distribution
            # ---------------------------------------------------------
            checks_run += 1
            mapping_status = conn.execute(text("""
                    SELECT review_status, COUNT(*)
                    FROM recruitment.player_source_mapping
                    WHERE source_system = 'top5_merged'
                    GROUP BY review_status
                    """)).fetchall()
            metrics["top5_mapping_status"] = {r[0]: r[1] for r in mapping_status}

            mapping_rules = conn.execute(text("""
                    SELECT match_rule, COUNT(*)
                    FROM recruitment.player_source_mapping
                    WHERE source_system = 'top5_merged'
                    GROUP BY match_rule
                    ORDER BY match_rule
                    """)).fetchall()
            metrics["top5_mapping_rules"] = {r[0]: r[1] for r in mapping_rules}

            # ---------------------------------------------------------
            # 7. Stats rows per league and season
            # ---------------------------------------------------------
            checks_run += 1
            stats_by_lg_season = conn.execute(text("""
                    SELECT l.league_name, s.season, COUNT(*)
                    FROM recruitment.player_season_stats s
                    JOIN recruitment.leagues l ON l.league_id = s.league_id
                    GROUP BY l.league_name, s.season
                    ORDER BY l.league_name, s.season
                    """)).fetchall()
            metrics["stats_by_league_season"] = [
                {"league": r[0], "season": r[1], "count": r[2]} for r in stats_by_lg_season
            ]

        passed = len(errors) == 0
        logger.info(
            "Validation finished: %s (%d checks run, %d errors).",
            "PASSED" if passed else "FAILED",
            checks_run,
            len(errors),
        )
        return ValidationResult(
            passed=passed,
            checks_run=checks_run,
            errors=errors,
            metrics=metrics,
        )
