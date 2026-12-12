"""
src/data/appearances_validator.py
=================================
Independent validation of accepted matches against Transfermarkt appearances (Section 7.4).

Cross-checks accepted matches against aggregated Transfermarkt appearances
for the same season and league competitions (GB1, ES1, L1, IT1, FR1):
- Minutes within +-10% or +-90 minutes
- Goals within +-1
- Assists within +-1

Matches failing the cross-check are downgraded from 'auto_accepted' to 'needs_review'.
The outcome is recorded in player_source_mapping.appearances_check_passed.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.data.matcher import MatchResult
from src.data.stats_loader import StatsPlayerRow

logger = logging.getLogger(__name__)

_DEFAULT_MATCHING_CONFIG = (
    Path(__file__).resolve().parent.parent.parent / "config" / "matching.yaml"
)
_DEFAULT_APPEARANCES_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "data"
    / "raw"
    / "transfermarkt"
    / "appearances.csv"
)

BIG_5_COMPETITIONS = frozenset({"GB1", "ES1", "L1", "IT1", "FR1"})


@dataclass(frozen=True)
class PlayerAppearanceStats:
    """Aggregated Transfermarkt appearances for a player in a season."""

    minutes_played: int
    goals: int
    assists: int


@dataclass
class ValidationReport:
    """Summary metrics of appearances validation cross-check."""

    total_checked: int
    passed: int
    failed: int
    skipped_no_appearances: int
    overall_pass_rate: float
    league_pass_rates: dict[str, float]
    league_counts: dict[str, dict[str, int]]


class AppearancesValidator:
    """Validates player match stats against Transfermarkt appearances."""

    def __init__(
        self,
        config_path: Path | str | None = None,
        appearances_csv_path: Path | str | None = None,
        minutes_rel_tol: float | None = None,
        minutes_abs_tol: int | None = None,
        goals_abs_tol: int | None = None,
    ) -> None:
        cfg_file = Path(config_path) if config_path else _DEFAULT_MATCHING_CONFIG
        if cfg_file.exists():
            with open(cfg_file, encoding="utf-8") as f:
                raw_cfg = yaml.safe_load(f) or {}
            app_cfg = raw_cfg.get("matching", {}).get("appearances_check", {})
        else:
            app_cfg = {}

        self.minutes_rel_tol: float = (
            minutes_rel_tol
            if minutes_rel_tol is not None
            else float(app_cfg.get("minutes_rel_tol", 0.10))
        )
        self.minutes_abs_tol: int = (
            minutes_abs_tol
            if minutes_abs_tol is not None
            else int(app_cfg.get("minutes_abs_tol", 90))
        )
        self.goals_abs_tol: int = (
            goals_abs_tol if goals_abs_tol is not None else int(app_cfg.get("goals_abs_tol", 1))
        )

        self.appearances_path = (
            Path(appearances_csv_path) if appearances_csv_path else _DEFAULT_APPEARANCES_PATH
        )
        self._tm_stats: dict[tuple[int, str], PlayerAppearanceStats] = {}
        self._tm_club_stats: dict[tuple[int, int, str], PlayerAppearanceStats] = {}

    def load_transfermarkt_appearances(
        self,
        df_appearances: pd.DataFrame | None = None,
    ) -> None:
        """Load and aggregate Transfermarkt appearances for Big-5 competitions."""
        if df_appearances is None:
            if not self.appearances_path.exists():
                logger.warning(
                    "Appearances file %s does not exist; skipping loading.", self.appearances_path
                )
                return
            logger.info("Reading appearances from %s", self.appearances_path)
            chunks: list[pd.DataFrame] = []
            for chunk in pd.read_csv(
                self.appearances_path,
                usecols=[
                    "player_id",
                    "player_club_id",
                    "competition_id",
                    "date",
                    "minutes_played",
                    "goals",
                    "assists",
                ],
                dtype={
                    "player_id": "Int64",
                    "player_club_id": "Int64",
                    "competition_id": "str",
                    "minutes_played": "Int64",
                    "goals": "Int64",
                    "assists": "Int64",
                },
                parse_dates=["date"],
                chunksize=100_000,
            ):
                chunk = chunk[chunk["competition_id"].isin(BIG_5_COMPETITIONS)].copy()
                if not chunk.empty:
                    chunks.append(chunk)

            if not chunks:
                logger.warning("No Big-5 appearances found in %s", self.appearances_path)
                return
            df = pd.concat(chunks, ignore_index=True)
        else:
            df = df_appearances[df_appearances["competition_id"].isin(BIG_5_COMPETITIONS)].copy()
            if "date" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["date"]):
                df["date"] = pd.to_datetime(df["date"])

        # Infer season from match date
        def _get_season(d: Any) -> str | None:
            if pd.isna(d):
                return None
            if pd.Timestamp("2024-07-01") <= d <= pd.Timestamp("2025-06-30"):
                return "2024-25"
            elif pd.Timestamp("2025-07-01") <= d <= pd.Timestamp("2026-06-30"):
                return "2025-26"
            return None

        df["season"] = df["date"].apply(_get_season)
        df = df[df["season"].notna()].copy()

        agg = (
            df.groupby(["player_id", "season"])
            .agg(
                minutes_played=("minutes_played", "sum"),
                goals=("goals", "sum"),
                assists=("assists", "sum"),
            )
            .reset_index()
        )

        self._tm_stats.clear()
        for _, row in agg.iterrows():
            tm_pid = int(row["player_id"])
            season = str(row["season"])
            self._tm_stats[(tm_pid, season)] = PlayerAppearanceStats(
                minutes_played=int(row["minutes_played"]),
                goals=int(row["goals"]),
                assists=int(row["assists"]),
            )

        self._tm_club_stats.clear()
        if "player_club_id" in df.columns:
            club_agg = (
                df[df["player_club_id"].notna()]
                .groupby(["player_id", "player_club_id", "season"])
                .agg(
                    minutes_played=("minutes_played", "sum"),
                    goals=("goals", "sum"),
                    assists=("assists", "sum"),
                )
                .reset_index()
            )
            for _, row in club_agg.iterrows():
                tm_pid = int(row["player_id"])
                tm_cid = int(row["player_club_id"])
                season = str(row["season"])
                self._tm_club_stats[(tm_pid, tm_cid, season)] = PlayerAppearanceStats(
                    minutes_played=int(row["minutes_played"]),
                    goals=int(row["goals"]),
                    assists=int(row["assists"]),
                )
        logger.info(
            "Aggregated Transfermarkt appearances: %d (player, season) and %d (player, club, season) entries.",
            len(self._tm_stats),
            len(self._tm_club_stats),
        )

    def validate_match(
        self,
        stats_row: StatsPlayerRow,
        tm_player_id: int | None,
    ) -> bool | None:
        """Validate stats against TM appearances (club-stint first, season-sum fallback).

        Returns:
            True if all checks pass.
            False if any check fails.
            None if no TM appearance records exist for the player/season.
        """
        if tm_player_id is None:
            return None

        tm_record = None
        if stats_row.db_club_id is not None and self._tm_club_stats:
            tm_record = self._tm_club_stats.get(
                (tm_player_id, stats_row.db_club_id, stats_row.season)
            )
        if tm_record is None:
            tm_record = self._tm_stats.get((tm_player_id, stats_row.season))
        if tm_record is None:
            return None

        # Check minutes
        min_diff = abs(tm_record.minutes_played - stats_row.minutes_played)
        min_passed = (min_diff <= self.minutes_abs_tol) or (
            stats_row.minutes_played > 0
            and (min_diff / stats_row.minutes_played) <= self.minutes_rel_tol
        )

        # Check goals
        goals_diff = abs(tm_record.goals - stats_row.goals)
        goals_passed = goals_diff <= self.goals_abs_tol

        # Check assists
        assists_diff = abs(tm_record.assists - stats_row.assists)
        assists_passed = assists_diff <= self.goals_abs_tol

        return bool(min_passed and goals_passed and assists_passed)

    def validate_all(
        self,
        matches: list[MatchResult],
        stats_by_id: dict[Any, StatsPlayerRow],
        db_to_tm_player_map: dict[int, int],
    ) -> tuple[dict[Any, bool | None], ValidationReport]:
        """Run validation on all matches, downgrading failing auto_accepted matches.

        Returns
        -------
        dict[Any, bool | None]:
            mapping of key (source_player_id or (source_player_id, season)) -> check_passed (True/False/None)
        ValidationReport:
            Summary report with pass rates per league.
        """
        outcomes: dict[Any, bool | None] = {}
        league_counts: dict[str, dict[str, int]] = defaultdict(
            lambda: {"passed": 0, "failed": 0, "skipped": 0}
        )

        use_tuple_keys = any(isinstance(k, tuple) for k in stats_by_id)

        total_checked = 0
        total_passed = 0
        total_failed = 0
        total_skipped = 0

        for match in matches:
            key: Any = (
                (match.source_player_id, match.season) if use_tuple_keys else match.source_player_id
            )
            stats_row = stats_by_id[key]
            league = match.source_league_raw or "Unknown"

            if match.player_id is None:
                outcomes[key] = None
                continue

            tm_pid = db_to_tm_player_map.get(match.player_id)
            passed = self.validate_match(stats_row, tm_pid)
            outcomes[key] = passed

            if passed is True:
                total_checked += 1
                total_passed += 1
                league_counts[league]["passed"] += 1
            elif passed is False:
                total_checked += 1
                total_failed += 1
                league_counts[league]["failed"] += 1
                # Downgrade failing match
                if match.review_status == "auto_accepted":
                    match.review_status = "needs_review"
            else:
                total_skipped += 1
                league_counts[league]["skipped"] += 1

        overall_pass_rate = (total_passed / total_checked) if total_checked > 0 else 0.0

        league_pass_rates: dict[str, float] = {}
        for lg, counts in league_counts.items():
            tot = counts["passed"] + counts["failed"]
            league_pass_rates[lg] = (counts["passed"] / tot) if tot > 0 else 0.0

        report = ValidationReport(
            total_checked=total_checked,
            passed=total_passed,
            failed=total_failed,
            skipped_no_appearances=total_skipped,
            overall_pass_rate=overall_pass_rate,
            league_pass_rates=league_pass_rates,
            league_counts=dict(league_counts),
        )

        logger.info(
            "Appearances check complete: %d checked, %d passed (%.2f%%), %d failed, %d skipped.",
            total_checked,
            total_passed,
            overall_pass_rate * 100,
            total_failed,
            total_skipped,
        )
        return outcomes, report
