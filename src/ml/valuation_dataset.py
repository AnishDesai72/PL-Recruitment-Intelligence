"""
src/ml/valuation_dataset.py
===========================
Valuation Dataset Builder & Leakage Guards (Prompt 10a / P4).

Conforms to PROJECT_CONTEXT.md Section 10.4 and Hard Rule 6:
- Training & evaluation universe: outfield players (CB, FB, DM, CM, AM, W, ST),
  mapping accepted, minutes >= scouting.min_minutes (450), with one-sided
  Transfermarkt snapshot value <= max_valuation_staleness_days (270).
- Strictly forbids: club identity, TM values, contract expiry, transfer fees,
  SoFIFA/FIFA columns, and 2025-26-only features (GPS, progressive_*).
- Exposes explicit step-by-step filter counts and leakage assertions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

OUTFIELD_POSITIONS = ["CB", "FB", "DM", "CM", "AM", "W", "ST"]
TRACKED_LEAGUES = ["Premier League", "La Liga", "Bundesliga", "Serie A", "Ligue 1"]

# Features consistently observed across 2024-25 and 2025-26
CORE_PERF_FEATURES = [
    "goals_per90",
    "assists_per90",
    "non_penalty_goals_per90",
    "xg_per90",
    "npxg_per90",
    "xa_per90",
    "xg_chain_per90",
    "xg_buildup_per90",
    "shots_total_per90",
    "shots_on_target_per90",
    "key_passes_per90",
    "passes_completed_per90",
    "passes_attempted_per90",
    "pass_completion_pct",
    "passes_final_third_per90",
    "crosses_completed_per90",
    "dribbles_completed_per90",
    "dispossessed_per90",
    "tackles_won_per90",
    "interceptions_per90",
    "clearances_per90",
    "aerial_duels_won_per90",
    "aerial_win_pct",
    "ball_recoveries_per90",
    "touches_per90",
]

# Extended features (XGBoost handles missing blocks_per90 natively; D12)
EXTRA_PERF_FEATURES = [
    "blocks_per90",
]

DEFAULT_FORBIDDEN_PATTERNS = [
    "club_id",
    "primary_club",
    "club_name",
    "contract_expiry",
    "market_value",
    "highest_market_value",
    "reference_value",
    "sofifa",
    "fifa_",
    "wage_",
    "release_clause",
    "transfer_fee",
    "top_speed",
    "distance_covered",
    "sprints",
    "progressive_passes",
    "progressive_carries",
    "value_delta",
    "undervalued",
    "model_value",
]


def validate_no_forbidden_features(
    feature_cols: list[str],
    extra_forbidden: list[str] | None = None,
) -> None:
    """Assert zero forbidden or leaky columns appear in model feature_cols."""
    forbidden_tokens = list(DEFAULT_FORBIDDEN_PATTERNS)
    if extra_forbidden:
        forbidden_tokens.extend([f.lower() for f in extra_forbidden])

    violations: list[str] = []
    for col in feature_cols:
        c_low = col.lower()
        for pat in forbidden_tokens:
            if pat in c_low:
                violations.append(f"{col} (matched '{pat}')")
                break
        if c_low == "season":
            violations.append(f"{col} (season leakage)")

    if violations:
        raise ValueError(
            f"Forbidden leakage features detected in valuation feature set: {violations}"
        )


def assert_no_group_overlap(
    train_player_ids: Any,
    test_player_ids: Any,
    context: str = "CV split",
) -> None:
    """Assert strict player_id disjointness between train and validation/test sets."""
    overlap = set(int(x) for x in train_player_ids) & set(int(x) for x in test_player_ids)
    if overlap:
        raise AssertionError(
            f"Group leakage detected in {context}: {len(overlap)} shared player_ids "
            f"(sample: {sorted(overlap)[:5]})"
        )


@dataclass
class FilterAudit:
    """Row counts after every filtering stage for a season dataset."""

    season: str
    raw_aggregated: int = 0
    after_outfield: int = 0
    after_accepted_mapping: int = 0
    after_min_minutes: int = 0
    labeled_with_snapshot: int = 0
    unlabeled_eligible: int = 0
    context_feature_cols: list[str] = field(default_factory=list)
    core_feature_cols: list[str] = field(default_factory=list)
    full_feature_cols: list[str] = field(default_factory=list)


class ValuationDatasetBuilder:
    """Constructs leakage-free feature matrices and targets for valuation modeling."""

    def __init__(self, valuation_config: dict[str, Any], settings_config: dict[str, Any]) -> None:
        self.val_cfg = valuation_config.get("valuation", {})
        self.scouting_cfg = settings_config.get("scouting", {})
        self.min_minutes = int(self.scouting_cfg.get("min_minutes", 450))
        self.max_staleness_days = int(self.val_cfg.get("max_valuation_staleness_days", 270))
        self.forbidden_cfg = list(self.val_cfg.get("forbidden_features", []))

    def build_season_dataset(
        self,
        features_df: pd.DataFrame,
        players_df: pd.DataFrame,
        snapshot_vals_df: pd.DataFrame,
        season: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame, FilterAudit]:
        """Filter eligible players and assemble feature matrix + target for a season.

        Returns
        -------
        labeled_df: pd.DataFrame
            Eligible players with non-null snapshot market value within staleness window.
        unlabeled_df: pd.DataFrame
            Eligible players missing qualifying snapshot market value (scored via full refit).
        audit: FilterAudit
            Step-by-step row count breakdown + verified feature column lists.
        """
        audit = FilterAudit(season=season)
        if features_df.empty:
            return pd.DataFrame(), pd.DataFrame(), audit

        df = features_df.copy()
        audit.raw_aggregated = len(df)

        # 1. Outfield only (D8)
        df = df[df["primary_position"].isin(OUTFIELD_POSITIONS)].copy()
        audit.after_outfield = len(df)

        # 2. Accepted identity mapping only
        df = df[df["review_status"].isin(["auto_accepted", "manual_accepted"])].copy()
        audit.after_accepted_mapping = len(df)

        # 3. Minimum minutes threshold
        df = df[df["minutes"] >= self.min_minutes].copy()
        audit.after_min_minutes = len(df)

        # Merge physical height_cm from players table (allowed non-leaky attribute)
        if not players_df.empty and "height_cm" in players_df.columns:
            h_map = players_df[["player_id", "height_cm"]].drop_duplicates("player_id")
            df = df.merge(h_map, on="player_id", how="left")
        else:
            df["height_cm"] = np.nan

        # Merge snapshot reference valuations (one-sided <= snapshot_date, <= 270 days)
        if not snapshot_vals_df.empty:
            sv = snapshot_vals_df[
                ["player_id", "market_value_eur", "valuation_date", "days_stale"]
            ].drop_duplicates("player_id")
            df = df.merge(sv, on="player_id", how="left")
        else:
            df["market_value_eur"] = np.nan
            df["valuation_date"] = None
            df["days_stale"] = np.nan

        df["reference_value_eur"] = pd.to_numeric(df["market_value_eur"], errors="coerce")
        df["reference_value_date"] = df["valuation_date"]
        df["log_target"] = np.where(
            df["reference_value_eur"].notna() & (df["reference_value_eur"] > 0),
            np.log1p(df["reference_value_eur"]),
            np.nan,
        )

        # Build deterministic, non-leaky feature columns
        df["log_minutes"] = np.log1p(pd.to_numeric(df["minutes"], errors="coerce").fillna(0.0))
        df["age"] = pd.to_numeric(df["age"], errors="coerce")
        df["height_cm"] = pd.to_numeric(df["height_cm"], errors="coerce")

        # Deterministic one-hot encoding for fixed canonical positions and tracked leagues
        context_cols = ["age", "log_minutes", "height_cm"]
        for pos in OUTFIELD_POSITIONS:
            col_name = f"pos_{pos}"
            df[col_name] = (df["primary_position"] == pos).astype(float)
            context_cols.append(col_name)

        for lg in TRACKED_LEAGUES:
            slug = lg.lower().replace(" ", "_")
            col_name = f"league_{slug}"
            df[col_name] = (df["primary_league_name"] == lg).astype(float)
            context_cols.append(col_name)

        core_cols = list(context_cols) + [c for c in CORE_PERF_FEATURES if c in df.columns]
        full_cols = list(core_cols) + [c for c in EXTRA_PERF_FEATURES if c in df.columns]

        # Ensure numeric dtype across all feature columns
        for col in full_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Run explicit forbidden-feature check before returning
        validate_no_forbidden_features(context_cols, self.forbidden_cfg)
        validate_no_forbidden_features(core_cols, self.forbidden_cfg)
        validate_no_forbidden_features(full_cols, self.forbidden_cfg)

        labeled_mask = df["reference_value_eur"].notna() & (df["reference_value_eur"] > 0)
        labeled_df = df[labeled_mask].reset_index(drop=True)
        unlabeled_df = df[~labeled_mask].reset_index(drop=True)

        audit.labeled_with_snapshot = len(labeled_df)
        audit.unlabeled_eligible = len(unlabeled_df)
        audit.context_feature_cols = context_cols
        audit.core_feature_cols = core_cols
        audit.full_feature_cols = full_cols

        return labeled_df, unlabeled_df, audit
