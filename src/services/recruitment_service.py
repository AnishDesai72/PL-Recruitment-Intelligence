"""
src/services/recruitment_service.py
===================================
Service layer for Interactive Recruitment Shortlisting (Section 10.7, 10.8, 11.1).
"""

from __future__ import annotations

import pandas as pd
from sqlalchemy.engine import Engine

from src.analytics.recruitment import RecruitmentScorer
from src.db.connection import get_engine
from src.db.repositories import (
    ClubRepository,
    IntelligenceRepository,
    RecruitmentRepository,
    SquadRepository,
)
from src.services.data_service import load_yaml_config


class RecruitmentService:
    """Computes interactive budget/constraint-filtered candidate shortlists for PL clubs."""

    def __init__(self, engine: Engine | None = None) -> None:
        self.engine = engine or get_engine()
        self.rec_repo = RecruitmentRepository(self.engine)
        self.squad_repo = SquadRepository(self.engine)
        self.club_repo = ClubRepository(self.engine)
        self.intel_repo = IntelligenceRepository(self.engine)

        self.rec_cfg = load_yaml_config("recruitment.yaml")
        self.settings_cfg = load_yaml_config("settings.yaml")
        self.val_cfg = load_yaml_config("valuation.yaml")

        self.product_season: str = self.settings_cfg.get("settings", {}).get(
            "product_season", "2024-25"
        )
        self.config_version: str = "v1.0"
        self.max_cost_staleness = int(
            self.val_cfg.get("valuation", {}).get("max_cost_value_staleness_days", 365)
        )
        self.scorer = RecruitmentScorer(
            self.rec_cfg, self.settings_cfg, config_version=self.config_version
        )

    def load_prepared_candidate_pool(self) -> pd.DataFrame:
        raw_pool = self.rec_repo.get_candidate_base_pool(
            season=self.product_season,
            config_version=self.config_version,
            feature_version="v1.0",
            max_cost_staleness_days=self.max_cost_staleness,
        )
        prep = self.scorer.prepare_position_value_scores(raw_pool)
        notes = self.club_repo.get_multi_club_notes(season=self.product_season)
        prep["also_played_for"] = prep["player_id"].map(notes).fillna("")
        return prep

    def run_shortlist(
        self,
        prepared_pool: pd.DataFrame,
        target_club_id: int,
        target_positions: list[str] | None = None,
        budget_eur: float | None = None,
        age_min: float = 18.0,
        age_max: float = 32.0,
        min_minutes: int = 450,
        min_performance: float = 0.0,
        exclude_low_confidence: bool = True,
        reference_player_id: int | None = None,
        top_n: int = 25,
    ) -> pd.DataFrame:
        """Compute live interactive recruitment shortlist with decomposable breakdowns."""
        rosters = self.rec_repo.get_club_roster_ids_by_club(season=self.product_season)
        club_roster = rosters.get(target_club_id, set())
        needs_df = self.squad_repo.get_squad_needs(
            club_id=target_club_id, season=self.product_season, config_version=self.config_version
        )

        similarity_map: dict[int, float] | None = None
        if reference_player_id is not None:
            sim_df = self.intel_repo.get_similar_players(
                player_id=reference_player_id, season=self.product_season, limit=100
            )
            if not sim_df.empty:
                similarity_map = {
                    int(r["similar_player_id"]): float(r["similarity_score"])
                    for _, r in sim_df.iterrows()
                }

        scored = self.scorer.score_candidates_for_club(
            prepared_pool_df=prepared_pool,
            target_club_id=target_club_id,
            club_roster_ids=club_roster,
            club_needs_df=needs_df,
            season=self.product_season,
            target_positions=target_positions or None,
            budget_eur=budget_eur,
            min_minutes=min_minutes,
            age_min=age_min,
            age_max=age_max,
            min_performance=min_performance,
            exclude_low_confidence=exclude_low_confidence,
            similarity_map=similarity_map,
        )
        if scored.empty:
            return scored
        notes_map = self.club_repo.get_multi_club_notes(season=self.product_season)
        scored["also_played_for"] = scored["candidate_player_id"].map(notes_map).fillna("")
        return scored.head(top_n).reset_index(drop=True)
