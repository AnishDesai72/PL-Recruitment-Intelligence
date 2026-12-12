"""
src/analytics/optimization.py
=============================
Transfer Budget Optimization Engine using Google OR-Tools CP-SAT (Prompt 15 / P9).

Conforms to PROJECT_CONTEXT.md Section 10.9:
- Binary decision variable x_i ∈ {0, 1} per eligible candidate.
- Objective: maximize Σ round(100 * overall_score_i) * x_i.
- Budget constraint: Σ cost_units_i * x_i <= floor(budget_eur / cost_unit_eur),
  with cost_unit_eur = 100,000 (€100k) and cost rounded up via math.ceil so
  exact EUR spend never exceeds budget_eur.
- Count constraint: Σ x_i <= max_players (and >= max(1, sum min_pos) when budget > 0).
- Position bounds: min_p <= Σ_{i in pos} x_i <= max_p.
- Optional minimum average role fit:
    Σ round(100 * role_fit_i) * x_i >= round(100 * min_avg_role_fit) * Σ x_i.
- Alternative plans (Plan 1..K, default K=3) via no-good cuts:
    Σ_{i in S_k} x_i <= |S_k| - 1.
- Determinism: num_search_workers=1, fixed random_seed=42, bounded time limit.
- Honest INFEASIBLE handling: reports exact reason and minimum feasible budget
  when computable; budget <= 0 returns INFEASIBLE cleanly.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from ortools.sat.python import cp_model

logger = logging.getLogger(__name__)


@dataclass
class OptimizationPlan:
    plan_number: int
    solver_status: str
    objective_value: float
    total_cost_eur: float
    remaining_budget_eur: float
    positions_filled: dict[str, int]
    average_overall_score: float
    average_role_fit: float | None
    players: list[dict[str, Any]]


@dataclass
class OptimizationOutcome:
    status: str  # 'OPTIMAL', 'FEASIBLE', 'INFEASIBLE'
    plans: list[OptimizationPlan] = field(default_factory=list)
    infeasible_reason: str | None = None
    min_feasible_budget_eur: float | None = None


class TransferOptimizer:
    """Solves reproducible CP-SAT multi-signing budget optimization problems."""

    def __init__(
        self,
        optimization_config: dict[str, Any] | None = None,
    ) -> None:
        cfg = (optimization_config or {}).get("optimization", optimization_config or {})
        self.num_workers = int(cfg.get("num_workers", 1))
        self.random_seed = int(cfg.get("random_seed", 42))
        self.time_limit_seconds = float(cfg.get("time_limit_seconds", 30))
        self.cost_unit_eur = int(cfg.get("cost_unit_eur", 100_000))
        self.default_alternatives = int(cfg.get("alternative_plans", 3))

    def _build_base_model(
        self,
        df: pd.DataFrame,
        budget_eur: float | None,
        max_players: int,
        position_bounds: dict[str, tuple[int, int]],
        min_avg_role_fit: float | None = None,
        minimize_cost_mode: bool = False,
    ) -> tuple[cp_model.CpModel, list[cp_model.IntVar], list[int], list[int]]:
        """Construct CP-SAT model and return (model, x_vars, cost_units, score_ints)."""
        model = cp_model.CpModel()
        n = len(df)
        x = [model.NewBoolVar(f"x_{i}") for i in range(n)]

        cost_units = [
            int(math.ceil(float(c) / self.cost_unit_eur)) for c in df["acquisition_cost_eur"]
        ]
        score_ints = [int(round(100.0 * float(s))) for s in df["overall_score"]]

        # Budget constraint (omitted when solving for min_feasible_budget_eur)
        if budget_eur is not None:
            budget_units = int(math.floor(float(budget_eur) / self.cost_unit_eur))
            model.Add(sum(cost_units[i] * x[i] for i in range(n)) <= budget_units)

        # Total player bounds
        total_min_pos = sum(max(0, int(lo)) for lo, _ in position_bounds.values())
        min_total = max(1, total_min_pos)
        model.Add(sum(x) >= min_total)
        model.Add(sum(x) <= max_players)

        # Position min/max constraints
        for pos, (lo, hi) in position_bounds.items():
            pos_indices = [i for i in range(n) if str(df.iloc[i]["primary_position"]) == pos]
            if lo > 0:
                model.Add(sum(x[i] for i in pos_indices) >= int(lo))
            if hi >= 0:
                model.Add(sum(x[i] for i in pos_indices) <= int(hi))

        # Optional minimum average role fit
        if min_avg_role_fit is not None and "role_fit_score" in df.columns:
            target_rf_int = int(round(100.0 * float(min_avg_role_fit)))
            terms = []
            for i in range(n):
                rf = df.iloc[i].get("role_fit_score")
                if pd.isna(rf):
                    model.Add(x[i] == 0)
                else:
                    rf_int = int(round(100.0 * float(rf)))
                    terms.append((rf_int - target_rf_int) * x[i])
            if terms:
                model.Add(sum(terms) >= 0)

        if minimize_cost_mode:
            model.Minimize(sum(cost_units[i] * x[i] for i in range(n)))
        else:
            model.Maximize(sum(score_ints[i] * x[i] for i in range(n)))

        return model, x, cost_units, score_ints

    def _new_solver(self) -> cp_model.CpSolver:
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = self.num_workers
        solver.parameters.random_seed = self.random_seed
        solver.parameters.max_time_in_seconds = self.time_limit_seconds
        return solver

    def _diagnose_infeasibility(
        self,
        df: pd.DataFrame,
        budget_eur: float,
        max_players: int,
        position_bounds: dict[str, tuple[int, int]],
        min_avg_role_fit: float | None,
    ) -> tuple[str, float | None]:
        """Determine structural infeasibility cause and compute minimum feasible budget if solvable."""
        total_min_pos = sum(max(0, int(lo)) for lo, _ in position_bounds.values())
        if total_min_pos > max_players:
            return (
                f"Required minimum signings across positions ({total_min_pos}) exceeds max players ({max_players}).",
                None,
            )

        for pos, (lo, _hi) in position_bounds.items():
            cnt = int((df["primary_position"] == pos).sum())
            if cnt < lo:
                return (
                    f"Position '{pos}' requires at least {lo} signing(s), but only {cnt} eligible candidates match your filters.",
                    None,
                )

        # Solve without budget cap minimizing total cost to find minimum feasible budget
        model_min, x_min, cost_units, _ = self._build_base_model(
            df=df,
            budget_eur=None,
            max_players=max_players,
            position_bounds=position_bounds,
            min_avg_role_fit=min_avg_role_fit,
            minimize_cost_mode=True,
        )
        solver = self._new_solver()
        st = solver.Solve(model_min)
        if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            chosen_idx = [i for i in range(len(df)) if solver.BooleanValue(x_min[i])]
            min_cost_eur = round(
                float(sum(df.iloc[i]["acquisition_cost_eur"] for i in chosen_idx)), 2
            )
            return (
                f"Budget of €{budget_eur/1e6:.2f}M is below the minimum cost (€{min_cost_eur/1e6:.2f}M) needed to satisfy position/role constraints.",
                min_cost_eur,
            )

        return (
            "No valid candidate combination satisfies all position, role-fit, and squad size constraints simultaneously.",
            None,
        )

    def optimize(
        self,
        candidates_df: pd.DataFrame,
        budget_eur: float,
        max_players: int = 3,
        position_bounds: dict[str, tuple[int, int]] | None = None,
        min_avg_role_fit: float | None = None,
        num_alternatives: int | None = None,
    ) -> OptimizationOutcome:
        """Solve for Plan 1 (best) and up to K-1 distinct alternative packages."""
        if budget_eur <= 0:
            return OptimizationOutcome(
                status="INFEASIBLE",
                infeasible_reason="Budget is €0.00M. Increase transfer budget above €0 to build a recruitment package.",
                min_feasible_budget_eur=None,
            )
        if candidates_df.empty or max_players <= 0:
            return OptimizationOutcome(
                status="INFEASIBLE",
                infeasible_reason="No eligible candidates or max_players <= 0.",
                min_feasible_budget_eur=None,
            )

        df = candidates_df.reset_index(drop=True).copy()
        bounds = position_bounds or {}
        k_plans = num_alternatives if num_alternatives is not None else self.default_alternatives

        model, x, cost_units, score_ints = self._build_base_model(
            df=df,
            budget_eur=budget_eur,
            max_players=max_players,
            position_bounds=bounds,
            min_avg_role_fit=min_avg_role_fit,
            minimize_cost_mode=False,
        )

        plans: list[OptimizationPlan] = []
        prior_solutions: list[list[int]] = []

        for plan_num in range(1, k_plans + 1):
            solver = self._new_solver()
            status_code = solver.Solve(model)

            if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                if plan_num == 1:
                    reason, min_b = self._diagnose_infeasibility(
                        df=df,
                        budget_eur=budget_eur,
                        max_players=max_players,
                        position_bounds=bounds,
                        min_avg_role_fit=min_avg_role_fit,
                    )
                    return OptimizationOutcome(
                        status="INFEASIBLE",
                        plans=[],
                        infeasible_reason=reason,
                        min_feasible_budget_eur=min_b,
                    )
                break  # No further feasible alternatives exist

            chosen_idx = [i for i in range(len(df)) if solver.BooleanValue(x[i])]
            if not chosen_idx:
                break

            prior_solutions.append(chosen_idx)
            # No-good cut excluding this exact subset S_k so Plan k+1 must differ
            model.Add(sum(x[i] for i in chosen_idx) <= len(chosen_idx) - 1)

            chosen_df = df.iloc[chosen_idx].sort_values("overall_score", ascending=False)
            total_cost = round(float(chosen_df["acquisition_cost_eur"].sum()), 2)
            obj_val = round(float(chosen_df["overall_score"].sum()), 2)
            avg_score = round(float(chosen_df["overall_score"].mean()), 2)

            rf_vals = (
                chosen_df["role_fit_score"].dropna()
                if "role_fit_score" in chosen_df.columns
                else pd.Series(dtype=float)
            )
            avg_rf = round(float(rf_vals.mean()), 2) if not rf_vals.empty else None

            pos_counts = chosen_df["primary_position"].value_counts().to_dict()
            players_list = []
            for _, pr in chosen_df.iterrows():
                rec = pr.to_dict()
                if "candidate_player_id" in rec and "player_id" not in rec:
                    rec["player_id"] = int(rec["candidate_player_id"])
                players_list.append(rec)

            solver_label = "OPTIMAL" if status_code == cp_model.OPTIMAL else "FEASIBLE"
            plans.append(
                OptimizationPlan(
                    plan_number=plan_num,
                    solver_status=solver_label,
                    objective_value=obj_val,
                    total_cost_eur=total_cost,
                    remaining_budget_eur=round(float(budget_eur) - total_cost, 2),
                    positions_filled={str(k): int(v) for k, v in pos_counts.items()},
                    average_overall_score=avg_score,
                    average_role_fit=avg_rf,
                    players=players_list,
                )
            )

        return OptimizationOutcome(
            status=plans[0].solver_status if plans else "INFEASIBLE",
            plans=plans,
        )
