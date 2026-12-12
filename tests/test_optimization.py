"""
tests/test_optimization.py
==========================
Unit, reproducibility, infeasibility, simulator, and DB integration tests
for Release 2 CP-SAT Transfer Optimization & Package Simulator (Prompt 15 & 16).
"""

from __future__ import annotations

import pandas as pd

from src.analytics.optimization import TransferOptimizer
from src.analytics.simulator import simulate_transfer_package
from src.services.data_service import DataService, load_yaml_config
from src.services.optimization_service import OptimizationService


def _sample_candidates() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "player_id": 1,
                "full_name": "ST Elite",
                "primary_position": "ST",
                "current_club": "C1",
                "age_at_snapshot": 24,
                "acquisition_cost_eur": 45_000_000.0,
                "overall_score": 88.0,
                "performance_score": 85.0,
                "model_value_eur": 55e6,
                "confidence_level": "high",
                "breakdown": "b1",
            },
            {
                "player_id": 2,
                "full_name": "ST Value",
                "primary_position": "ST",
                "current_club": "C2",
                "age_at_snapshot": 23,
                "acquisition_cost_eur": 20_000_000.0,
                "overall_score": 78.0,
                "performance_score": 75.0,
                "model_value_eur": 30e6,
                "confidence_level": "high",
                "breakdown": "b2",
            },
            {
                "player_id": 3,
                "full_name": "CB Anchor",
                "primary_position": "CB",
                "current_club": "C3",
                "age_at_snapshot": 25,
                "acquisition_cost_eur": 30_000_000.0,
                "overall_score": 82.0,
                "performance_score": 80.0,
                "model_value_eur": 35e6,
                "confidence_level": "high",
                "breakdown": "b3",
            },
            {
                "player_id": 4,
                "full_name": "CB Bargain",
                "primary_position": "CB",
                "current_club": "C4",
                "age_at_snapshot": 22,
                "acquisition_cost_eur": 12_000_000.0,
                "overall_score": 74.0,
                "performance_score": 72.0,
                "model_value_eur": 20e6,
                "confidence_level": "high",
                "breakdown": "b4",
            },
            {
                "player_id": 5,
                "full_name": "W Star",
                "primary_position": "W",
                "current_club": "C5",
                "age_at_snapshot": 24,
                "acquisition_cost_eur": 35_000_000.0,
                "overall_score": 84.0,
                "performance_score": 83.0,
                "model_value_eur": 42e6,
                "confidence_level": "high",
                "breakdown": "b5",
            },
        ]
    )


def test_cpsat_budget_constraints_alternatives_and_reproducibility():
    opt = TransferOptimizer(
        {
            "num_workers": 1,
            "random_seed": 42,
            "time_limit_seconds": 10,
            "cost_unit_eur": 100_000,
            "alternative_plans": 3,
        }
    )
    cands = _sample_candidates()

    # Budget €60M, max 2 players, at least 1 ST and 1 CB
    out1 = opt.optimize(
        cands,
        budget_eur=60_000_000.0,
        max_players=2,
        position_bounds={"ST": (1, 1), "CB": (1, 1), "W": (0, 0)},
        num_alternatives=3,
    )
    out2 = opt.optimize(
        cands,
        budget_eur=60_000_000.0,
        max_players=2,
        position_bounds={"ST": (1, 1), "CB": (1, 1), "W": (0, 0)},
        num_alternatives=3,
    )

    assert out1.status == "OPTIMAL"
    assert len(out1.plans) == 3

    # Reproducibility check
    sets1 = [{p["player_id"] for p in pl.players} for pl in out1.plans]
    sets2 = [{p["player_id"] for p in pl.players} for pl in out2.plans]
    assert sets1 == sets2

    # Distinct alternatives & hard budget check
    assert len({frozenset(s) for s in sets1}) == 3
    for pl in out1.plans:
        assert pl.total_cost_eur <= 60_000_000.0
        assert pl.positions_filled == {"ST": 1, "CB": 1}

    # Best plan picks ST Elite (45M) + CB Bargain (12M) = 57M, score 88 + 74 = 162 > 78+82=160
    assert sets1[0] == {1, 4}


def test_cpsat_infeasible_handling_and_zero_budget():
    opt = TransferOptimizer()
    cands = _sample_candidates()

    # Budget = 0
    zero_out = opt.optimize(cands, budget_eur=0.0, max_players=2)
    assert zero_out.status == "INFEASIBLE"
    assert "0.00M" in zero_out.infeasible_reason

    # Too tight budget (€25M) for 1 ST + 1 CB (cheapest pair = 20M + 12M = €32M)
    tight_out = opt.optimize(
        cands,
        budget_eur=25_000_000.0,
        max_players=2,
        position_bounds={"ST": (1, 1), "CB": (1, 1)},
    )
    assert tight_out.status == "INFEASIBLE"
    assert tight_out.min_feasible_budget_eur == 32_000_000.0


def test_transfer_simulator_before_after_improvement():
    squad_cfg = load_yaml_config("squad.yaml")
    current_roster = pd.DataFrame(
        [
            {
                "player_id": 100,
                "full_name": "Old ST",
                "primary_position": "ST",
                "club_minutes": 2000,
                "season_minutes": 2000,
                "is_low_sample": False,
                "performance_score": 50.0,
            },
            {
                "player_id": 101,
                "full_name": "Solid CB",
                "primary_position": "CB",
                "club_minutes": 2500,
                "season_minutes": 2500,
                "is_low_sample": False,
                "performance_score": 70.0,
            },
            {
                "player_id": 102,
                "full_name": "Solid CB2",
                "primary_position": "CB",
                "club_minutes": 2400,
                "season_minutes": 2400,
                "is_low_sample": False,
                "performance_score": 68.0,
            },
        ]
    )
    incoming = _sample_candidates().iloc[[0]]  # ST Elite with perf 85.0
    sim = simulate_transfer_package(current_roster, incoming, squad_cfg, budget_eur=60_000_000.0)

    assert sim["n_signings"] == 1
    assert sim["projected_squad_metric_improvement"] > 0
    st_row = sim["position_deltas_df"][sim["position_deltas_df"]["position"] == "ST"].iloc[0]
    assert st_row["strength_before"] == 50.0
    assert st_row["strength_after"] == 85.0
    assert st_row["projected_delta"] == 35.0


def test_optimization_service_db_roundtrip():
    opt_svc = OptimizationService()
    data_svc = DataService()
    pool = opt_svc.rec_svc.load_prepared_candidate_pool()
    pl_clubs = data_svc.get_pl_clubs()
    arsenal = next((c for c in pl_clubs if "Arsenal" in c["club_name"]), pl_clubs[0])

    res = opt_svc.run_and_persist_optimization(
        prepared_pool=pool,
        target_club_id=int(arsenal["club_id"]),
        budget_eur=90_000_000.0,
        max_players=3,
        position_bounds={"CB": (1, 1), "ST": (1, 1)},
        num_alternatives=3,
        persist_run=True,
    )
    assert res["run_id"] is not None
    assert res["outcome"].status in ("OPTIMAL", "FEASIBLE")
    assert len(res["outcome"].plans) == 3
    runs_df = opt_svc.get_recent_runs(club_id=int(arsenal["club_id"]))
    assert int(res["run_id"]) in set(runs_df["run_id"])
