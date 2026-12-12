"""
src/services/valuation_service.py
=================================
Service layer for Player Valuation, Undervalued Screener, and TreeSHAP Drivers (Section 10.4 & 10.5).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sqlalchemy.engine import Engine

from src.analytics.features import FeatureEngineer
from src.db.connection import get_engine
from src.db.repositories import (
    ClubRepository,
    ModelRunRepository,
    PlayerRepository,
    ValuationRepository,
)
from src.ml.valuation_dataset import ValuationDatasetBuilder
from src.ml.valuation_scorer import compute_treeshaP_explanations
from src.services.data_service import PROJECT_ROOT, load_yaml_config


class ValuationService:
    """Provides model valuations, undervalued player screeners, bucket reliability MAEs, and SHAP."""

    def __init__(self, engine: Engine | None = None) -> None:
        self.engine = engine or get_engine()
        self.val_repo = ValuationRepository(self.engine)
        self.model_repo = ModelRunRepository(self.engine)
        self.club_repo = ClubRepository(self.engine)
        self.player_repo = PlayerRepository(self.engine)

        self.settings_cfg = load_yaml_config("settings.yaml")
        self.val_cfg = load_yaml_config("valuation.yaml")
        self.features_cfg = load_yaml_config("features.yaml")
        self.product_season: str = self.settings_cfg.get("settings", {}).get(
            "product_season", "2024-25"
        )

    def get_active_model_metadata(self) -> dict[str, Any]:
        run = self.model_repo.get_active_run("valuation")
        return run or {}

    def get_value_bucket_reliability(self, reference_value_eur: float | None) -> str:
        """Return cross-validated bucket MAE reliability label for a reference value (Section 8.5)."""
        run = self.get_active_model_metadata()
        metrics = run.get("metrics_json") or {}
        oof = metrics.get("oof_2024_25") or {}
        buckets = oof.get("bucket_mae_m") or {}
        if reference_value_eur is None or pd.isna(reference_value_eur):
            return f"Overall OOF MAE: €{oof.get('mae_m', 'N/A')}M (data/model reliability indicator, not statistical certainty)"
        v = float(reference_value_eur)
        if v < 5_000_000:
            b_key = "<€5M"
        elif v < 20_000_000:
            b_key = "€5-20M"
        elif v < 50_000_000:
            b_key = "€20-50M"
        else:
            b_key = ">€50M"
        b_mae = buckets.get(b_key, "N/A")
        return f"Bucket {b_key} 5-fold OOF MAE: €{b_mae}M (data/model reliability indicator, not statistical certainty)"

    def get_undervalued_players(self) -> pd.DataFrame:
        df = self.val_repo.get_undervalued_players()
        if df.empty:
            return df
        notes = self.club_repo.get_multi_club_notes(season=self.product_season)
        df["also_played_for"] = df["player_id"].map(notes).fillna("")
        return df.sort_values("value_delta_eur", ascending=False).reset_index(drop=True)

    def get_all_product_valuations(self) -> pd.DataFrame:
        return self.val_repo.get_model_valuations(season=self.product_season)

    def get_player_shap_drivers(self, player_id: int) -> dict[str, Any] | None:
        """Load saved valuation artifact and compute exact TreeSHAP drivers for one player."""
        run = self.get_active_model_metadata()
        if not run or not run.get("artifact_path"):
            return None
        art_path = Path(run["artifact_path"])
        if not art_path.is_absolute():
            art_path = PROJECT_ROOT / art_path
        if not art_path.exists():
            return None

        bundle = joblib.load(art_path)
        model = bundle["model"]
        feature_cols = bundle["feature_cols"]

        fe = FeatureEngineer(self.engine)
        min_min = int(self.settings_cfg.get("scouting", {}).get("min_minutes", 450))
        max_stale = int(self.val_cfg.get("valuation", {}).get("max_valuation_staleness_days", 270))
        f_df = fe.build_features(
            self.product_season, min_min, self.features_cfg.get("features", {})
        )
        f_sub = f_df[f_df["player_id"] == player_id]
        if f_sub.empty:
            return None

        players_df = self.player_repo.get_all_players()
        sv_df = self.val_repo.get_snapshot_values_within_staleness(self.product_season, max_stale)
        ds_builder = ValuationDatasetBuilder(self.val_cfg, self.settings_cfg)
        lab_df, unl_df, _ = ds_builder.build_season_dataset(
            f_sub, players_df, sv_df, self.product_season
        )
        comb = pd.concat([lab_df, unl_df], ignore_index=True)
        if comb.empty:
            return None

        return compute_treeshaP_explanations(model, comb.iloc[0], feature_cols, top_n=5)
