"""
src/analytics/features.py
=========================
Feature engineering layer for the Premier League Recruitment Intelligence Platform.

Conforms to PROJECT_CONTEXT.md Section 8 & 9:
- Multi-club players: raw counting statistics are summed across clubs for the season,
  and rate features are then recomputed (Section 8.4).
- Rate features: metric_per90 = (metric / minutes) * 90 for minutes > 0 (Section 9.1).
- Derived percentages: pass_completion_pct, aerial_win_pct recomputed from summed counts
  (Section 8.3: never average percentages across rows).
- Age: computed from date_of_birth relative to the season snapshot_date (Section 9.2).
- Low sample: is_low_sample = (minutes < min_minutes), default 450 (Section 8.2).
- Completeness: fraction of the position group's scoring features non-null (Section 8.5).
"""

from __future__ import annotations

import datetime
import logging
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)

# FBref club-stint columns that must always be summed across clubs
STINT_ADDITIVE_COLS = {
    "matches_played",
    "matches_started",
    "minutes_played",
    "goals",
    "assists",
    "shots_total",
    "shots_on_target",
    "yellow_cards",
    "red_cards",
}

# Outfield counting columns aggregated for multi-club players
OUTFIELD_SUM_COLS = [
    "matches_played",
    "matches_started",
    "minutes_played",
    "goals",
    "assists",
    "non_penalty_goals",
    "penalty_goals",
    "xg",
    "npxg",
    "xa",
    "xg_chain",
    "xg_buildup",
    "shots_total",
    "shots_on_target",
    "key_passes",
    "passes_completed",
    "passes_attempted",
    "progressive_passes",
    "progressive_carries",
    "passes_final_third",
    "crosses_attempted",
    "crosses_completed",
    "dribbles_attempted",
    "dribbles_completed",
    "dispossessed",
    "tackles",
    "tackles_won",
    "interceptions",
    "clearances",
    "blocks",
    "aerial_duels_won",
    "aerial_duels_total",
    "ball_recoveries",
    "errors_leading_to_shot",
    "fouls_committed",
    "fouls_won",
    "yellow_cards",
    "red_cards",
    "touches",
    "touches_att_third",
    "touches_def_third",
    "touches_box",
]


def resolve_feature_col(feat: str, columns: Any) -> str | None:
    """Resolve config feature name (e.g. 'npxg') to per-90 column ('npxg_per90') when present."""
    p90 = f"{feat}_per90"
    if p90 in columns:
        return p90
    if feat in columns:
        return feat
    return None


def calculate_per90(metric: float | None, minutes: float | None) -> float | None:
    """Calculate per-90 rate: metric / minutes * 90. Returns None if minutes <= 0 or metric is None."""
    if metric is None or minutes is None or minutes <= 0:
        return None
    return round(float(metric) / float(minutes) * 90.0, 4)


def calculate_pct(numerator: float | None, denominator: float | None) -> float | None:
    """Calculate percentage: numerator / denominator * 100. Returns None if denominator <= 0."""
    if numerator is None or denominator is None or denominator <= 0:
        return None
    val = float(numerator) / float(denominator) * 100.0
    return round(val, 2)


def calculate_age_at_date(dob: datetime.date | None, snapshot_date: datetime.date) -> float | None:
    """Calculate age in years at snapshot_date. Returns None if dob is None."""
    if dob is None:
        return None
    diff_days = (snapshot_date - dob).days
    if diff_days <= 0:
        return None
    return round(diff_days / 365.25, 2)


class FeatureEngineer:
    """Extracts, aggregates, and engineers features for player seasons."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def get_raw_stats_dataframe(self, season: str) -> pd.DataFrame:
        """Fetch raw player stats joined with players, leagues, clubs, and identity mapping.

        SQL lives here in the DAL/analytics infrastructure interface.
        """
        query = text("""
            SELECT
                pss.stat_id,
                pss.player_id,
                p.full_name,
                p.primary_position,
                p.position_group,
                p.date_of_birth,
                p.nationality,
                pss.club_id,
                c.club_name,
                pss.league_id,
                l.league_name,
                pss.season,
                se.snapshot_date,
                pss.matches_played,
                pss.matches_started,
                pss.minutes_played,
                pss.goals,
                pss.assists,
                pss.non_penalty_goals,
                pss.penalty_goals,
                pss.xg,
                pss.npxg,
                pss.xa,
                pss.xg_chain,
                pss.xg_buildup,
                pss.shots_total,
                pss.shots_on_target,
                pss.key_passes,
                pss.passes_completed,
                pss.passes_attempted,
                pss.progressive_passes,
                pss.progressive_carries,
                pss.passes_final_third,
                pss.crosses_attempted,
                pss.crosses_completed,
                pss.dribbles_attempted,
                pss.dribbles_completed,
                pss.dispossessed,
                pss.tackles,
                pss.tackles_won,
                pss.interceptions,
                pss.clearances,
                pss.blocks,
                pss.aerial_duels_won,
                pss.aerial_duels_total,
                pss.ball_recoveries,
                pss.errors_leading_to_shot,
                pss.fouls_committed,
                pss.fouls_won,
                pss.yellow_cards,
                pss.red_cards,
                pss.touches,
                pss.touches_att_third,
                pss.touches_def_third,
                pss.touches_box,
                COALESCE(sm.is_primary_club, FALSE) AS is_primary_club_sm,
                psm.match_confidence,
                psm.review_status,
                psm.appearances_check_passed
            FROM recruitment.player_season_stats pss
            JOIN recruitment.players p ON p.player_id = pss.player_id
            JOIN recruitment.clubs c ON c.club_id = pss.club_id
            JOIN recruitment.leagues l ON l.league_id = pss.league_id
            JOIN recruitment.seasons se ON se.season = pss.season
            LEFT JOIN recruitment.squad_membership sm
                   ON sm.player_id = pss.player_id
                  AND sm.club_id = pss.club_id
                  AND sm.season = pss.season
            LEFT JOIN (
                SELECT DISTINCT ON (player_id, source_season)
                    player_id,
                    source_season,
                    match_confidence,
                    review_status,
                    appearances_check_passed
                FROM recruitment.player_source_mapping
                WHERE source_system = 'top5_merged'
                ORDER BY
                    player_id,
                    source_season,
                    (review_status IN ('auto_accepted', 'manual_accepted')) DESC,
                    match_confidence DESC NULLS LAST,
                    appearances_check_passed DESC NULLS LAST,
                    mapping_id DESC
            ) psm
                   ON psm.player_id = pss.player_id
                  AND psm.source_season = pss.season
            WHERE pss.season = :season
            """)
        with self.engine.connect() as conn:
            df = pd.read_sql_query(query, conn, params={"season": season})
        return df

    def aggregate_multi_club_player_stats(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate multi-club records for each player in a season.

        - Sums raw counting stats.
        - Identifies primary club and primary league (most minutes or is_primary_club_sm).
        - Accumulates clubs into 'clubs_played_for' list.
        """
        if raw_df.empty:
            return pd.DataFrame()

        records: list[dict[str, Any]] = []

        grouped = raw_df.groupby("player_id", sort=False)

        for player_id, group in grouped:
            first = group.iloc[0]

            # Primary club resolution:
            # 1. Row where is_primary_club_sm is TRUE
            # 2. Or row with maximum minutes_played
            primary_row = group[group["is_primary_club_sm"] == True]  # noqa: E712
            if primary_row.empty:
                primary_row = group.sort_values(by="minutes_played", ascending=False).iloc[[0]]
            else:
                primary_row = primary_row.iloc[[0]]

            primary_club_id = int(primary_row["club_id"].iloc[0])
            primary_club_name = str(primary_row["club_name"].iloc[0])
            primary_league_id = int(primary_row["league_id"].iloc[0])
            primary_league_name = str(primary_row["league_name"].iloc[0])

            all_clubs = list(dict.fromkeys(group["club_name"].tolist()))
            other_clubs = [c for c in all_clubs if c != primary_club_name]

            # Sum counts across all club rows for this player in this season
            rec: dict[str, Any] = {
                "player_id": int(player_id),
                "full_name": first["full_name"],
                "primary_position": first["primary_position"],
                "position_group": first["position_group"],
                "date_of_birth": first["date_of_birth"],
                "nationality": first["nationality"],
                "season": first["season"],
                "snapshot_date": first["snapshot_date"],
                "primary_club_id": primary_club_id,
                "primary_club_name": primary_club_name,
                "primary_league_id": primary_league_id,
                "primary_league_name": primary_league_name,
                "other_clubs": other_clubs,
                "num_clubs": len(group),
                "match_confidence": (
                    float(primary_row["match_confidence"].iloc[0])
                    if pd.notna(primary_row["match_confidence"].iloc[0])
                    else None
                ),
                "review_status": (
                    str(primary_row["review_status"].iloc[0])
                    if pd.notna(primary_row["review_status"].iloc[0])
                    else None
                ),
                "appearances_check_passed": (
                    bool(primary_row["appearances_check_passed"].iloc[0])
                    if pd.notna(primary_row["appearances_check_passed"].iloc[0])
                    else None
                ),
            }

            # Aggregate counts (min_count=1 preserves NULL when all source rows are NULL — D12).
            # Understat/SofaScore season-total columns repeated identically across stints
            # of a multi-club player are deduplicated rather than double-counted.
            n_stints = len(group)
            for col in OUTFIELD_SUM_COLS:
                if col not in group.columns:
                    rec[col] = None
                    continue
                non_null = group[col].dropna()
                if non_null.empty:
                    rec[col] = None
                elif (
                    n_stints > 1
                    and col not in STINT_ADDITIVE_COLS
                    and non_null.nunique() == 1
                    and float(non_null.iloc[0]) != 0.0
                ):
                    rec[col] = float(non_null.iloc[0])
                else:
                    rec[col] = float(non_null.sum())

            records.append(rec)

        agg_df = pd.DataFrame(records)
        return agg_df

    def build_features(
        self,
        season: str,
        min_minutes: int = 450,
        position_features_cfg: dict[str, dict] | None = None,
    ) -> pd.DataFrame:
        """Build complete per-90 and percentage features DataFrame for a season.

        Parameters
        ----------
        season: str
            e.g. '2024-25'
        min_minutes: int
            Minimum minutes threshold for low_sample flag (default 450)
        position_features_cfg: dict
            Mapping from position code ('ST', 'W', etc.) to feature specs.
        """
        raw_df = self.get_raw_stats_dataframe(season)
        if raw_df.empty:
            logger.warning("No stats found for season %s", season)
            return pd.DataFrame()

        agg_df = self.aggregate_multi_club_player_stats(raw_df)

        # 1. Rate features (per 90)
        agg_df["minutes"] = agg_df["minutes_played"]
        agg_df["is_low_sample"] = agg_df["minutes"] < min_minutes

        # Compute per-90 rates
        rate_cols = [
            "goals",
            "assists",
            "non_penalty_goals",
            "penalty_goals",
            "xg",
            "npxg",
            "xa",
            "xg_chain",
            "xg_buildup",
            "shots_total",
            "shots_on_target",
            "key_passes",
            "passes_completed",
            "passes_attempted",
            "progressive_passes",
            "progressive_carries",
            "passes_final_third",
            "crosses_attempted",
            "crosses_completed",
            "dribbles_attempted",
            "dribbles_completed",
            "dispossessed",
            "tackles",
            "tackles_won",
            "interceptions",
            "clearances",
            "blocks",
            "aerial_duels_won",
            "aerial_duels_total",
            "ball_recoveries",
            "errors_leading_to_shot",
            "fouls_committed",
            "fouls_won",
            "touches",
            "touches_box",
        ]

        minutes_num = pd.to_numeric(agg_df["minutes"], errors="coerce")
        valid_min = minutes_num > 0
        per90_cols_dict: dict[str, pd.Series] = {}
        for col in rate_cols:
            p90_col = f"{col}_per90" if not col.endswith("_per90") else col
            raw_vals = pd.to_numeric(agg_df[col], errors="coerce")
            per90_cols_dict[p90_col] = pd.Series(
                np.where(
                    valid_min & raw_vals.notna(), np.round(raw_vals / minutes_num * 90.0, 4), np.nan
                ),
                index=agg_df.index,
            )
        agg_df = pd.concat([agg_df, pd.DataFrame(per90_cols_dict, index=agg_df.index)], axis=1)

        # 2. Derived percentage features (recomputed from summed raw counts)
        p_comp = pd.to_numeric(agg_df["passes_completed"], errors="coerce")
        p_att = pd.to_numeric(agg_df["passes_attempted"], errors="coerce")
        agg_df["pass_completion_pct"] = np.where(
            (p_att > 0) & p_comp.notna(), np.round(p_comp / p_att * 100.0, 2), np.nan
        )

        a_won = pd.to_numeric(agg_df["aerial_duels_won"], errors="coerce")
        a_tot = pd.to_numeric(agg_df["aerial_duels_total"], errors="coerce")
        agg_df["aerial_win_pct"] = np.where(
            (a_tot > 0) & a_won.notna(), np.round(a_won / a_tot * 100.0, 2), np.nan
        )

        # 3. Age at season snapshot date
        agg_df["age"] = agg_df.apply(
            lambda r: calculate_age_at_date(r["date_of_birth"], r["snapshot_date"]), axis=1
        )

        # 4. Data completeness score per player based on their primary position features
        if position_features_cfg:
            agg_df["data_completeness_score"] = agg_df.apply(
                lambda r: self._compute_completeness(r, position_features_cfg, agg_df.columns),
                axis=1,
            )
        else:
            agg_df["data_completeness_score"] = 1.0

        return agg_df

    @staticmethod
    def _compute_completeness(
        row: pd.Series, position_features_cfg: dict[str, dict], columns: Any = None
    ) -> float:
        """Compute fraction of position-group scoring features non-null (Section 8.5)."""
        pos = row.get("primary_position")
        if not pos or pos not in position_features_cfg:
            return 0.0

        features = list(position_features_cfg[pos].keys())
        if not features:
            return 0.0

        cols = columns if columns is not None else row.index
        present_count = 0
        for feat in features:
            col_name = resolve_feature_col(feat, cols)
            val = row.get(col_name) if col_name else None
            if pd.notna(val) and val is not None:
                present_count += 1

        return round(float(present_count) / float(len(features)), 3)
