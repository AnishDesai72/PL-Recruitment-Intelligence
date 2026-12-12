"""
tests/test_valuation.py
=======================
Unit, leakage-guard, and DB integration tests for Phase 4 Valuation Engine (Prompts 10a-10c).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.db.connection import get_engine
from src.db.repositories import ModelRunRepository, ValuationRepository
from src.ml.valuation_dataset import (
    assert_no_group_overlap,
    validate_no_forbidden_features,
)
from src.ml.valuation_scorer import ValuationScorer, compute_treeshaP_explanations
from src.ml.valuation_trainer import compute_valuation_metrics, make_candidate_estimator


def test_forbidden_feature_guard_catches_leaks():
    # Clean list passes
    validate_no_forbidden_features(
        ["age", "log_minutes", "npxg_per90", "pos_ST", "league_premier_league"]
    )

    # Any forbidden substring or exact leaky column raises ValueError
    for leaky in [
        "club_id",
        "primary_club_id",
        "contract_expiry_date",
        "market_value_eur",
        "highest_market_value_eur",
        "sofifa_overall",
        "wage_eur_per_year",
        "release_clause_eur",
        "transfer_fee_eur",
        "top_speed_kmh",
        "progressive_passes_per90",
        "season",
    ]:
        with pytest.raises(ValueError):
            validate_no_forbidden_features(["age", leaky])


def test_group_leak_guard_catches_overlap():
    assert_no_group_overlap([1, 2, 3], [4, 5, 6], context="clean")
    with pytest.raises(AssertionError):
        assert_no_group_overlap([1, 2, 3], [3, 4, 5], context="dirty")


def test_valuation_metrics_calculation():
    y_true = np.array([10_000_000.0, 20_000_000.0, 40_000_000.0])
    y_pred = np.array([12_000_000.0, 18_000_000.0, 40_000_000.0])
    m = compute_valuation_metrics(y_true, y_pred)
    assert m["n"] == 3
    assert m["mae_m"] == pytest.approx(1.333, abs=0.01)
    assert m["r2_eur"] > 0.95
    assert "bucket_mae_m" in m


def test_treeshaP_explanation_returns_drivers():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        {
            "age": rng.uniform(19, 34, 40),
            "log_minutes": rng.uniform(6.2, 8.0, 40),
            "npxg_per90": rng.uniform(0.05, 0.7, 40),
        }
    )
    y = 15.0 - 0.1 * (X["age"] - 24) + 2.0 * X["npxg_per90"] + rng.normal(0, 0.1, 40)
    est = make_candidate_estimator(
        "xgboost", random_state=42, xgb_params={"n_estimators": 20, "max_depth": 3}
    )
    est.fit(X.values, y.values)

    exp = compute_treeshaP_explanations(
        est, X.iloc[0], ["age", "log_minutes", "npxg_per90"], top_n=2
    )
    assert exp["predicted_value_eur"] > 0
    assert "top_positive_drivers" in exp
    assert "top_negative_drivers" in exp


def test_undervalued_flag_thresholds():
    val_cfg = {
        "valuation": {
            "undervalued": {"min_pct": 25.0, "min_eur": 2_000_000.0},
            "oof": {"n_splits": 5},
        }
    }
    settings_cfg = {"scouting": {"min_minutes": 450}}
    scorer = ValuationScorer(val_cfg, settings_cfg, model_version="val_test")

    vm_df = pd.DataFrame(
        [
            {
                "player_id": 1,
                "reference_value_eur": 5_000_000,
                "value_delta_eur": 4_000_000,
                "value_delta_pct": 80.0,
            },  # valid
            {
                "player_id": 2,
                "reference_value_eur": 5_000_000,
                "value_delta_eur": 4_000_000,
                "value_delta_pct": 80.0,
            },  # low conf -> False
            {
                "player_id": 3,
                "reference_value_eur": 2_000_000,
                "value_delta_eur": 1_500_000,
                "value_delta_pct": 75.0,
            },  # < 2M -> False
            {
                "player_id": 4,
                "reference_value_eur": 20_000_000,
                "value_delta_eur": 3_000_000,
                "value_delta_pct": 15.0,
            },  # < 25% -> False
        ]
    )
    ps_df = pd.DataFrame(
        [
            {"player_id": 1, "minutes_total": 1800, "confidence_level": "high"},
            {"player_id": 2, "minutes_total": 1800, "confidence_level": "low"},
            {"player_id": 3, "minutes_total": 1800, "confidence_level": "high"},
            {"player_id": 4, "minutes_total": 1800, "confidence_level": "medium"},
        ]
    )
    res = {
        r["player_id"]: r["undervalued_flag"]
        for r in scorer.evaluate_undervalued_flags(vm_df, ps_df)
    }
    assert res == {1: True, 2: False, 3: False, 4: False}


@pytest.fixture(scope="module")
def db_engine():
    return get_engine()


class TestValuationDB:
    def test_active_valuation_run_and_outputs(self, db_engine):
        model_repo = ModelRunRepository(db_engine)
        active = model_repo.get_active_run("valuation")
        assert active is not None
        assert "oof_2024_25" in active["metrics_json"]
        assert "oot_2025_26_all" in active["metrics_json"]

        # Verify stored features have zero forbidden names
        validate_no_forbidden_features(active["feature_list_json"])

        val_repo = ValuationRepository(db_engine)
        vm_2425 = val_repo.get_model_valuations(season="2024-25")
        assert len(vm_2425) >= 1500
        assert (vm_2425["model_value_eur"] >= 0).all()

        uv_df = val_repo.get_undervalued_players()
        assert not uv_df.empty
        assert (uv_df["value_delta_pct"] >= 25.0).all()
        assert (uv_df["value_delta_eur"] >= 2_000_000.0).all()
        assert (uv_df["confidence_level"] != "low").all()
