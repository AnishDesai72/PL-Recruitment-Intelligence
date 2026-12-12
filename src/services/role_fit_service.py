"""
src/services/role_fit_service.py
================================
Service layer for Release 2 Role Fit Evaluation (Section 10.6 & 11.1).
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sqlalchemy.engine import Engine

from src.analytics.features import FeatureEngineer
from src.analytics.role_fit import RoleAvailability, RoleFitEngine
from src.db.connection import get_engine
from src.db.repositories import ClubRepository, PlayerRepository
from src.services.data_service import load_yaml_config


class RoleFitService:
    """Provides role availability checks, role fit rankings, and attribute breakdowns."""

    def __init__(self, engine: Engine | None = None) -> None:
        self.engine = engine or get_engine()
        self.fe = FeatureEngineer(self.engine)
        self.club_repo = ClubRepository(self.engine)
        self.player_repo = PlayerRepository(self.engine)

        self.roles_cfg = load_yaml_config("roles.yaml")
        self.settings_cfg = load_yaml_config("settings.yaml")
        self.features_cfg = load_yaml_config("features.yaml")

        self.product_season: str = self.settings_cfg.get("settings", {}).get(
            "product_season", "2024-25"
        )
        self.min_minutes = int(self.settings_cfg.get("scouting", {}).get("min_minutes", 450))
        self.engine_rf = RoleFitEngine(self.roles_cfg, self.settings_cfg)

    def get_role_availability(self, features_df: pd.DataFrame) -> dict[str, RoleAvailability]:
        return self.engine_rf.evaluate_role_availability(features_df)

    def score_players_for_role(
        self,
        features_df: pd.DataFrame,
        role_key: str,
        min_minutes: int | None = None,
    ) -> dict[str, Any]:
        avail, scored_df = self.engine_rf.score_role(features_df, role_key)
        if not avail.enabled or scored_df.empty:
            return {"availability": avail, "scores_df": scored_df}

        if min_minutes is not None:
            scored_df = scored_df[scored_df["minutes"] >= min_minutes].reset_index(drop=True)

        notes = self.club_repo.get_multi_club_notes(season=self.product_season)
        catalog = self.player_repo.get_scouting_catalog(season=self.product_season)
        conf_map = dict(zip(catalog["player_id"], catalog["confidence_level"]))
        val_map = dict(zip(catalog["player_id"], catalog["model_value_eur"]))

        scored_df["also_played_for"] = scored_df["player_id"].map(notes).fillna("")
        scored_df["confidence_level"] = scored_df["player_id"].map(conf_map).fillna("low")
        scored_df["model_value_eur"] = scored_df["player_id"].map(val_map)
        return {"availability": avail, "scores_df": scored_df}
