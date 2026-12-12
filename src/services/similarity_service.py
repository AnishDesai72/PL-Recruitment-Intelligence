"""
src/services/similarity_service.py
==================================
Service layer for Player Similarity Search & Standardized Deltas (Section 10.3 & 11.1).
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sqlalchemy.engine import Engine

from src.analytics.features import FeatureEngineer
from src.analytics.similarity import SimilarityEngine
from src.db.connection import get_engine
from src.db.repositories import IntelligenceRepository
from src.services.data_service import load_yaml_config


class SimilarityService:
    """Exposes stored cosine-kNN neighbors and live feature-level explanations."""

    def __init__(self, engine: Engine | None = None) -> None:
        self.engine = engine or get_engine()
        self.intel_repo = IntelligenceRepository(self.engine)
        self.fe = FeatureEngineer(self.engine)

        self.features_cfg = load_yaml_config("features.yaml")
        self.settings_cfg = load_yaml_config("settings.yaml")
        self.product_season: str = self.settings_cfg.get("settings", {}).get(
            "product_season", "2024-25"
        )
        self.min_minutes = int(self.settings_cfg.get("scouting", {}).get("min_minutes", 450))
        self.sim_engine = SimilarityEngine(self.features_cfg, self.settings_cfg)

    def get_stored_similar_players(self, player_id: int, limit: int = 25) -> pd.DataFrame:
        return self.intel_repo.get_similar_players(
            player_id=player_id, season=self.product_season, limit=limit
        )

    def build_product_features_df(self) -> pd.DataFrame:
        return self.fe.build_features(
            season=self.product_season,
            min_minutes=self.min_minutes,
            position_features_cfg=self.features_cfg.get("features", {}),
        )

    def find_similar_with_explanations(
        self,
        features_df: pd.DataFrame,
        anchor_player_id: int,
        same_position_only: bool = True,
        top_n: int = 10,
    ) -> dict[str, Any]:
        return self.sim_engine.explain_neighbors_in_memory(
            features_df=features_df,
            anchor_player_id=anchor_player_id,
            same_position_only=same_position_only,
            top_n=top_n,
        )
