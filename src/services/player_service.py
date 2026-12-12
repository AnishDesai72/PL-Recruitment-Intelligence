"""
src/services/player_service.py
==============================
Service layer for Player Scouting & Profiles (Section 10.2 & 11.1).
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sqlalchemy.engine import Engine

from src.db.connection import get_engine
from src.db.repositories import (
    ClubRepository,
    PlayerRepository,
    StatsRepository,
    TransferRepository,
    ValuationRepository,
)
from src.services.data_service import load_yaml_config


class PlayerService:
    """Provides searchable product-season catalog and rich individual player profiles."""

    def __init__(self, engine: Engine | None = None) -> None:
        self.engine = engine or get_engine()
        self.player_repo = PlayerRepository(self.engine)
        self.club_repo = ClubRepository(self.engine)
        self.stats_repo = StatsRepository(self.engine)
        self.transfer_repo = TransferRepository(self.engine)
        self.val_repo = ValuationRepository(self.engine)

        self.settings_cfg = load_yaml_config("settings.yaml")
        self.product_season: str = self.settings_cfg.get("settings", {}).get(
            "product_season", "2024-25"
        )
        self.config_version: str = "v1.0"

    def get_scouting_catalog(self) -> pd.DataFrame:
        """Fetch full product-season catalog enriched with 'also played for' notes."""
        df = self.player_repo.get_scouting_catalog(
            season=self.product_season, config_version=self.config_version
        )
        if df.empty:
            return df
        notes = self.club_repo.get_multi_club_notes(season=self.product_season)
        df["also_played_for"] = df["player_id"].map(notes).fillna("")
        return df

    def filter_catalog(
        self,
        catalog_df: pd.DataFrame,
        search_text: str = "",
        positions: list[str] | None = None,
        leagues: list[str] | None = None,
        clubs: list[str] | None = None,
        min_minutes: int = 450,
        age_range: tuple[int, int] = (16, 42),
        min_performance: float = 0.0,
        confidence_tiers: list[str] | None = None,
    ) -> pd.DataFrame:
        """Apply UI scouting filters cleanly in memory."""
        if catalog_df.empty:
            return catalog_df

        mask = pd.Series(True, index=catalog_df.index)
        if search_text.strip():
            q = search_text.strip().lower()
            mask &= catalog_df["full_name"].str.lower().str.contains(q, na=False)
        if positions:
            mask &= catalog_df["primary_position"].isin(positions)
        if leagues:
            mask &= catalog_df["primary_league_name"].isin(leagues)
        if clubs:
            mask &= catalog_df["primary_club_name"].isin(clubs)
        if min_minutes > 0:
            mask &= catalog_df["minutes_total"].fillna(0) >= min_minutes

        age_s = pd.to_numeric(catalog_df["age_at_snapshot"], errors="coerce")
        mask &= age_s.isna() | ((age_s >= age_range[0]) & (age_s <= age_range[1]))

        if min_performance > 0:
            mask &= catalog_df["performance_score"].fillna(-1.0) >= min_performance
        if confidence_tiers:
            mask &= catalog_df["confidence_level"].isin(confidence_tiers)

        return catalog_df[mask].reset_index(drop=True)

    def get_player_profile(self, player_id: int) -> dict[str, Any]:
        """Retrieve complete player profile, club stints, percentiles, value & transfers."""
        identity = self.player_repo.get_by_id(player_id)
        catalog = self.get_scouting_catalog()
        score_rows = catalog[catalog["player_id"] == player_id]
        summary = score_rows.iloc[0].to_dict() if not score_rows.empty else {}
        stints = self.stats_repo.get_player_club_stints(player_id, season=self.product_season)
        transfers = self.transfer_repo.get_player_transfers(player_id)

        # Aggregate observed counting totals cleanly across club stints
        obs_totals = {
            "matches_played": sum(int(s["matches_played"] or 0) for s in stints),
            "minutes_played": sum(int(s["stats_minutes"] or 0) for s in stints),
            "goals": sum(int(s["goals"] or 0) for s in stints),
            "assists": sum(int(s["assists"] or 0) for s in stints),
        }

        return {
            "identity": identity,
            "summary": summary,
            "stints": stints,
            "observed_totals": obs_totals,
            "transfers": transfers,
            "percentiles": summary.get("percentiles_json") or {},
        }
