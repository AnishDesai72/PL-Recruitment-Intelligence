"""
src/analytics/scoring.py
========================
Scoring engine for the Premier League Recruitment Intelligence Platform.

Conforms to PROJECT_CONTEXT.md Section 8 & 9:
- Percentile ranking: rank-based within (season, position_pool) among players
  meeting the minimum-minutes rule (default 450), pooled across the five leagues (D9).
  Ties get average rank; inverted features (higher_is_better=False) are reversed (Section 9.5).
  Also computes league-relative percentile for display.
- Performance score (0–100): Σ (feature_weight * feature_percentile) using the position's
  feature weights from config/features.yaml. Missing features are renormalized if
  present-weight coverage >= min_weight_coverage (default 0.85), else NULL (Section 8.3 & 9.5).
- Confidence tier: high, medium, low based on minutes, data completeness, and mapping confidence (Section 8.5).
- Persists config-versioned outputs to recruitment.player_scores.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import pandas as pd
from scipy.stats import percentileofscore
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.analytics.features import resolve_feature_col

logger = logging.getLogger(__name__)

VALID_OUTFIELD_POSITIONS = {"CB", "FB", "DM", "CM", "AM", "W", "ST"}


def compute_series_percentiles(
    series: pd.Series,
    qualified_mask: pd.Series,
    higher_is_better: bool = True,
) -> pd.Series:
    """Compute percentiles [0, 100] for a series against the qualified distribution.

    Qualified players get average-rank percentiles in [0, 100].
    Low-sample players get evaluated against the empirical CDF of qualified players.
    """
    res = pd.Series(index=series.index, dtype=float)

    qualified_vals = series[qualified_mask & series.notna()].values
    if len(qualified_vals) == 0:
        return res

    # 1. Percentiles for qualified players
    if higher_is_better:
        res[qualified_mask & series.notna()] = (
            series[qualified_mask & series.notna()].rank(pct=True, method="average") * 100.0
        )
    else:
        res[qualified_mask & series.notna()] = (
            series[qualified_mask & series.notna()].rank(
                pct=True, method="average", ascending=False
            )
            * 100.0
        )

    # 2. Percentiles for low-sample players against the qualified distribution
    low_sample_idx = series.index[(~qualified_mask) & series.notna()]
    for idx in low_sample_idx:
        val = series.loc[idx]
        pct = percentileofscore(qualified_vals, val, kind="mean")
        if not higher_is_better:
            pct = 100.0 - pct
        res.loc[idx] = pct

    return res


def compute_confidence_level(
    minutes: int | float | None,
    completeness: float | None,
    match_confidence: float | None,
    review_status: str | None,
    appearances_check_passed: bool | None,
) -> str:
    """Determine confidence tier (Section 8.5).

    High:
      minutes >= 1350 and completeness >= 0.85 and
      (match_confidence >= 0.95 or review_status == 'manual_accepted' or
       (match_confidence >= 0.90 and appearances_check_passed is True))
    Medium:
      minutes >= 450 and completeness >= 0.60 and review_status in ('auto_accepted', 'manual_accepted')
    Low:
      everything else
    """
    m = float(minutes) if minutes is not None else 0.0
    c = float(completeness) if completeness is not None else 0.0
    conf = float(match_confidence) if match_confidence is not None else 0.0
    rev = str(review_status) if review_status is not None else ""
    app_pass = bool(appearances_check_passed) if appearances_check_passed is not None else False

    # Check High tier
    is_high_mapping = (
        conf >= 0.95 or rev == "manual_accepted" or (conf >= 0.90 and app_pass is True)
    )
    if m >= 1350 and c >= 0.85 and is_high_mapping:
        return "high"

    # Check Medium tier
    is_med_mapping = rev in ("auto_accepted", "manual_accepted")
    if m >= 450 and c >= 0.60 and is_med_mapping:
        return "medium"

    return "low"


class ScoringEngine:
    """Calculates percentiles, performance scores, confidence tiers, and persists player scores."""

    def __init__(
        self,
        engine: Engine,
        features_config: dict[str, Any],
        settings_config: dict[str, Any],
        config_version: str = "v1.0",
        feature_version: str = "v1.0",
    ) -> None:
        self.engine = engine
        self.features_config = features_config
        self.settings_config = settings_config
        self.config_version = config_version
        self.feature_version = feature_version

        scouting_cfg = self.settings_config.get("scouting", {})
        self.min_minutes = int(scouting_cfg.get("min_minutes", 450))
        self.min_weight_coverage = float(scouting_cfg.get("min_weight_coverage", 0.85))

    def score_players(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Compute percentiles, performance scores, and confidence tiers for all outfield players."""
        if features_df.empty:
            return pd.DataFrame()

        df = features_df.copy()

        # Filter strictly to valid outfield positions
        df = df[df["primary_position"].isin(VALID_OUTFIELD_POSITIONS)].copy()
        if df.empty:
            return pd.DataFrame()

        # Add result columns
        df["performance_score"] = None
        df["league_relative_score"] = None
        df["percentiles_json"] = None
        df["confidence_level"] = "low"

        # Group by position pool
        for pos, pos_group in df.groupby("primary_position"):
            pos_cfg = self.features_config.get("features", {}).get(pos, {})
            if not pos_cfg:
                logger.warning("No feature configuration for position %s", pos)
                continue

            pos_indices = pos_group.index
            qualified_mask = pos_group["minutes"] >= self.min_minutes

            # 1. Compute pooled and league percentiles for each feature in this position
            pooled_pcts: dict[str, pd.Series] = {}
            league_pcts: dict[str, pd.Series] = {}
            resolved_cols: dict[str, str] = {}

            for feat, feat_meta in pos_cfg.items():
                col_name = resolve_feature_col(feat, pos_group.columns)
                if col_name is None:
                    logger.warning("Feature %s missing from DataFrame for position %s", feat, pos)
                    continue

                resolved_cols[feat] = col_name
                higher_is_better = feat_meta.get("higher_is_better", True)
                feat_series = pos_group[col_name]

                # Pooled percentile across all 5 leagues
                pooled_pcts[feat] = compute_series_percentiles(
                    feat_series, qualified_mask, higher_is_better=higher_is_better
                )

                # League-relative percentile within league
                league_res = pd.Series(index=pos_indices, dtype=float)
                for _l_id, l_subgroup in pos_group.groupby("primary_league_id"):
                    l_mask = l_subgroup["minutes"] >= self.min_minutes
                    l_pcts = compute_series_percentiles(
                        l_subgroup[col_name], l_mask, higher_is_better=higher_is_better
                    )
                    league_res.loc[l_pcts.index] = l_pcts
                league_pcts[feat] = league_res

            # 2. Compute performance score, league-relative score, and percentiles_json per player
            for idx in pos_indices:
                row = pos_group.loc[idx]
                pct_dict: dict[str, dict[str, float | None]] = {}

                present_weight = 0.0
                weighted_pooled_sum = 0.0
                weighted_league_sum = 0.0

                for feat, feat_meta in pos_cfg.items():
                    if feat not in pooled_pcts:
                        continue
                    col_name = resolved_cols[feat]
                    p_pooled = pooled_pcts[feat].loc[idx]
                    p_league = league_pcts[feat].loc[idx]
                    w = float(feat_meta.get("weight", 0.0))

                    if pd.notna(p_pooled) and pd.notna(row.get(col_name)):
                        present_weight += w
                        weighted_pooled_sum += w * p_pooled
                        if pd.notna(p_league):
                            weighted_league_sum += w * p_league

                        pct_dict[feat] = {
                            "pooled": round(float(p_pooled), 1),
                            "league": round(float(p_league), 1) if pd.notna(p_league) else None,
                        }
                    else:
                        pct_dict[feat] = {"pooled": None, "league": None}

                # Evaluate present weight coverage
                if present_weight >= self.min_weight_coverage and present_weight > 0:
                    perf_score = round(weighted_pooled_sum / present_weight, 2)
                    league_score = round(weighted_league_sum / present_weight, 2)
                else:
                    perf_score = None
                    league_score = None

                # Compute confidence tier
                conf_level = compute_confidence_level(
                    minutes=row.get("minutes"),
                    completeness=row.get("data_completeness_score"),
                    match_confidence=row.get("match_confidence"),
                    review_status=row.get("review_status"),
                    appearances_check_passed=row.get("appearances_check_passed"),
                )

                df.loc[idx, "performance_score"] = perf_score
                df.loc[idx, "league_relative_score"] = league_score
                df.loc[idx, "percentiles_json"] = json.dumps(pct_dict)
                df.loc[idx, "confidence_level"] = conf_level

        return df

    def save_player_scores_to_db(self, scored_df: pd.DataFrame) -> int:
        """Persist scored players into recruitment.player_scores table."""
        if scored_df.empty:
            return 0

        rows_to_insert: list[dict[str, Any]] = []

        for _, row in scored_df.iterrows():
            pos = row["primary_position"]
            if pos not in VALID_OUTFIELD_POSITIONS:
                continue

            rows_to_insert.append(
                {
                    "player_id": int(row["player_id"]),
                    "season": str(row["season"]),
                    "config_version": self.config_version,
                    "feature_version": self.feature_version,
                    "position_pool": pos,
                    "minutes_total": int(row["minutes"]) if pd.notna(row["minutes"]) else 0,
                    "is_low_sample": bool(row["is_low_sample"]),
                    "performance_score": (
                        float(row["performance_score"])
                        if pd.notna(row["performance_score"])
                        else None
                    ),
                    "league_relative_score": (
                        float(row["league_relative_score"])
                        if pd.notna(row["league_relative_score"])
                        else None
                    ),
                    "percentiles_json": (
                        row["percentiles_json"]
                        if isinstance(row["percentiles_json"], str)
                        else json.dumps(row["percentiles_json"])
                    ),
                    "data_completeness_score": (
                        float(row["data_completeness_score"])
                        if pd.notna(row["data_completeness_score"])
                        else None
                    ),
                    "confidence_level": str(row["confidence_level"]),
                }
            )

        logger.info(
            "Persisting %d player_scores rows for season %s...",
            len(rows_to_insert),
            scored_df["season"].iloc[0] if not scored_df.empty else "unknown",
        )

        stmt = text("""
            INSERT INTO recruitment.player_scores
                (player_id, season, config_version, feature_version,
                 position_pool, minutes_total, is_low_sample,
                 performance_score, league_relative_score, percentiles_json,
                 data_completeness_score, confidence_level)
            VALUES
                (:player_id, :season, :config_version, :feature_version,
                 :position_pool, :minutes_total, :is_low_sample,
                 :performance_score, :league_relative_score, CAST(:percentiles_json AS JSONB),
                 :data_completeness_score, :confidence_level)
            ON CONFLICT (player_id, season, config_version, feature_version)
            DO UPDATE SET
                position_pool = EXCLUDED.position_pool,
                minutes_total = EXCLUDED.minutes_total,
                is_low_sample = EXCLUDED.is_low_sample,
                performance_score = EXCLUDED.performance_score,
                league_relative_score = EXCLUDED.league_relative_score,
                percentiles_json = EXCLUDED.percentiles_json,
                data_completeness_score = EXCLUDED.data_completeness_score,
                confidence_level = EXCLUDED.confidence_level,
                scored_at = now()
            """)

        with self.engine.begin() as conn:
            for i in range(0, len(rows_to_insert), 1000):
                chunk = rows_to_insert[i : i + 1000]
                conn.execute(stmt, chunk)

        return len(rows_to_insert)
