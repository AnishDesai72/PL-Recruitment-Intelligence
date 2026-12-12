"""
src/services/data_service.py
============================
Core Data Service exposing configuration, platform KPIs, tracked clubs/leagues,
active model runs, and multi-club annotations for the UI layer.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sqlalchemy.engine import Engine

from src.db.connection import get_engine
from src.db.repositories import ClubRepository, ModelRunRepository, ScoresRepository

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"


@lru_cache(maxsize=16)
def load_yaml_config(name: str) -> dict[str, Any]:
    path = CONFIG_DIR / name
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class DataService:
    """Provides platform-level metadata, KPIs, and club/league reference data."""

    def __init__(self, engine: Engine | None = None) -> None:
        self.engine = engine or get_engine()
        self.club_repo = ClubRepository(self.engine)
        self.model_repo = ModelRunRepository(self.engine)
        self.scores_repo = ScoresRepository(self.engine)

        self.settings_cfg = load_yaml_config("settings.yaml")
        self.product_season: str = self.settings_cfg.get("settings", {}).get(
            "product_season", "2024-25"
        )
        self.config_version: str = "v1.0"

    def get_platform_kpis(self) -> dict[str, Any]:
        kpis = self.club_repo.get_product_season_kpis(season=self.product_season)
        active_val = self.model_repo.get_active_run("valuation")
        active_sim = self.model_repo.get_active_run("similarity")
        active_clust = self.model_repo.get_active_run("clustering")
        kpis["product_season"] = self.product_season
        kpis["config_version"] = self.config_version
        kpis["valuation_model_version"] = active_val["model_version"] if active_val else "N/A"
        kpis["similarity_model_version"] = active_sim["model_version"] if active_sim else "N/A"
        kpis["clustering_model_version"] = active_clust["model_version"] if active_clust else "N/A"
        return kpis

    def get_pl_clubs(self) -> list[dict[str, Any]]:
        return self.club_repo.get_pl_clubs()

    def get_all_clubs(self) -> list[dict[str, Any]]:
        return self.club_repo.get_all_clubs()

    def get_multi_club_notes(self) -> dict[int, str]:
        return self.club_repo.get_multi_club_notes(season=self.product_season)

    def get_club_summary_table(self) -> pd.DataFrame:
        return self.club_repo.get_club_summary_product_season()

    def get_top_performers_by_position(
        self, position: str, limit: int = 10, min_minutes: int = 450
    ) -> pd.DataFrame:
        return self.scores_repo.get_top_players_by_position(
            position=position,
            season=self.product_season,
            config_version=self.config_version,
            limit=limit,
            min_minutes=min_minutes,
            exclude_low_confidence=True,
        )

    def get_confidence_distribution(self) -> dict[str, int]:
        return self.scores_repo.get_confidence_tier_counts(
            season=self.product_season, config_version=self.config_version
        )

    def get_active_model_run(self, model_kind: str) -> dict[str, Any]:
        return self.model_repo.get_active_run(model_kind) or {}
