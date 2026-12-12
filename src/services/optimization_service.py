"""
src/services/optimization_service.py
====================================
Service layer for Release 2 Transfer Optimization & Package Simulation (Section 10.9 & 10.10).
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sqlalchemy.engine import Engine

from src.analytics.optimization import OptimizationOutcome, TransferOptimizer
from src.analytics.simulator import simulate_transfer_package
from src.db.connection import get_engine
from src.db.repositories import ModelRunRepository, OptimizationRepository
from src.services.data_service import load_yaml_config
from src.services.recruitment_service import RecruitmentService
from src.services.squad_service import SquadService


class OptimizationService:
    """Orchestrates CP-SAT transfer package optimization, persistence, and simulation."""

    def __init__(self, engine: Engine | None = None) -> None:
        self.engine = engine or get_engine()
        self.opt_repo = OptimizationRepository(self.engine)
        self.model_repo = ModelRunRepository(self.engine)
        self.rec_svc = RecruitmentService(self.engine)
        self.squad_svc = SquadService(self.engine)

        self.rec_cfg = load_yaml_config("recruitment.yaml")
        self.squad_cfg = load_yaml_config("squad.yaml")
        self.opt_cfg = self.rec_cfg.get("optimization", {})
        self.optimizer = TransferOptimizer(self.opt_cfg)
        self.config_version = "v1.0"

    def run_and_persist_optimization(
        self,
        prepared_pool: pd.DataFrame,
        target_club_id: int,
        budget_eur: float,
        max_players: int = 3,
        position_bounds: dict[str, tuple[int, int]] | None = None,
        age_min: float = 18.0,
        age_max: float = 30.0,
        min_minutes: int = 450,
        min_performance: float = 40.0,
        min_avg_role_fit: float | None = None,
        role_fit_map: dict[int, float] | None = None,
        num_alternatives: int = 3,
        persist_run: bool = True,
    ) -> dict[str, Any]:
        """Score eligible pool, solve CP-SAT optimization (Plan 1..K), simulate before/after, and log run."""
        rosters = self.rec_svc.rec_repo.get_club_roster_ids_by_club(
            season=self.rec_svc.product_season
        )
        club_roster = rosters.get(target_club_id, set())
        needs_df = self.squad_svc.squad_repo.get_squad_needs(
            club_id=target_club_id,
            season=self.rec_svc.product_season,
            config_version=self.config_version,
        )

        # Restrict candidate positions to any explicitly bounded positions with max > 0 if specified
        target_pos = [p for p, (_, hi) in (position_bounds or {}).items() if hi > 0] or None

        scored_df = self.rec_svc.scorer.score_candidates_for_club(
            prepared_pool_df=prepared_pool,
            target_club_id=target_club_id,
            club_roster_ids=club_roster,
            club_needs_df=needs_df,
            season=self.rec_svc.product_season,
            target_positions=target_pos,
            budget_eur=budget_eur if budget_eur > 0 else None,
            age_min=age_min,
            age_max=age_max,
            min_minutes=min_minutes,
            min_performance=min_performance,
            exclude_low_confidence=True,
            role_fit_map=role_fit_map,
        )

        outcome: OptimizationOutcome = self.optimizer.optimize(
            candidates_df=scored_df,
            budget_eur=budget_eur,
            max_players=max_players,
            position_bounds=position_bounds or {},
            min_avg_role_fit=min_avg_role_fit,
            num_alternatives=num_alternatives,
        )

        # Simulate projected squad improvement for each plan
        overview = self.squad_svc.get_club_squad_overview(target_club_id)
        roster_df = overview["roster_df"]

        plan_simulations: dict[int, dict[str, Any]] = {}
        for plan in outcome.plans:
            pkg_df = pd.DataFrame(plan.players)
            plan_simulations[plan.plan_number] = simulate_transfer_package(
                current_roster_df=roster_df,
                incoming_candidates=pkg_df,
                squad_config=self.squad_cfg,
                budget_eur=budget_eur,
            )

        run_id: int | None = None
        if persist_run:
            active_val = self.model_repo.get_active_run("valuation")
            val_mv = active_val["model_version"] if active_val else "val_xgb_v1.0"
            db_status = "completed" if outcome.plans else "infeasible"
            run_id = self.opt_repo.save_optimization_run(
                target_club_id=target_club_id,
                budget_eur=budget_eur,
                constraints={
                    "max_players": max_players,
                    "position_bounds": {k: list(v) for k, v in (position_bounds or {}).items()},
                    "age_range": [age_min, age_max],
                    "min_minutes": min_minutes,
                    "min_performance": min_performance,
                    "min_avg_role_fit": min_avg_role_fit,
                },
                status=db_status,
                config_version=self.config_version,
                model_version=val_mv,
                random_seed=self.optimizer.random_seed,
                plans=[
                    {
                        "plan_number": p.plan_number,
                        "solver_status": p.solver_status,
                        "objective_value": p.objective_value,
                        "total_cost_eur": p.total_cost_eur,
                        "players": p.players,
                    }
                    for p in outcome.plans
                ],
            )

        return {
            "outcome": outcome,
            "simulations": plan_simulations,
            "run_id": run_id,
            "eligible_count": len(scored_df),
        }

    def simulate_custom_package(
        self,
        target_club_id: int,
        selected_candidates_df: pd.DataFrame,
        budget_eur: float | None = None,
    ) -> dict[str, Any]:
        """Run before/after simulation on any user-selected candidate package."""
        overview = self.squad_svc.get_club_squad_overview(target_club_id)
        return simulate_transfer_package(
            current_roster_df=overview["roster_df"],
            incoming_candidates=selected_candidates_df,
            squad_config=self.squad_cfg,
            budget_eur=budget_eur,
        )

    def get_recent_runs(self, club_id: int | None = None, limit: int = 20) -> pd.DataFrame:
        return self.opt_repo.get_recent_optimization_runs(club_id=club_id, limit=limit)
