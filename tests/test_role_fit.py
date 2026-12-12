"""
tests/test_role_fit.py
======================
Unit and integration tests for Release 2 Role Fit Engine (Prompt 14 / P8).
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics.role_fit import RoleFitEngine
from src.config.settings import RoleDefinition, load_config
from src.services.role_fit_service import RoleFitService


def test_role_config_validation_rejects_bad_weights():
    cfg = load_config()
    assert cfg.roles is not None
    assert len(cfg.roles.roles) == 10

    with pytest.raises(ValueError, match="must sum to 1.0"):
        RoleDefinition(
            label="Broken Role",
            positions=["ST"],
            weights={"npxg": {"weight": 0.5}, "shots_total": {"weight": 0.2}},
        )


def test_role_availability_disables_missing_feature_role():
    roles_cfg = {
        "roles": {
            "enabled_role": {
                "label": "Poacher",
                "positions": ["ST"],
                "weights": {"npxg": {"weight": 0.6}, "shots_total": {"weight": 0.4}},
            },
            "disabled_role": {
                "label": "Pressing Forward",
                "positions": ["ST"],
                "weights": {"pressures": {"weight": 0.5}, "npxg": {"weight": 0.5}},
            },
        }
    }
    settings_cfg = {"scouting": {"min_minutes": 450, "min_feature_coverage": 0.90}}
    eng = RoleFitEngine(roles_cfg, settings_cfg)

    df = pd.DataFrame(
        [
            {
                "player_id": 1,
                "full_name": "A",
                "primary_position": "ST",
                "minutes": 1800,
                "npxg_per90": 0.6,
                "shots_total_per90": 3.5,
            },
            {
                "player_id": 2,
                "full_name": "B",
                "primary_position": "ST",
                "minutes": 1500,
                "npxg_per90": 0.3,
                "shots_total_per90": 2.0,
            },
            {
                "player_id": 3,
                "full_name": "C",
                "primary_position": "ST",
                "minutes": 1200,
                "npxg_per90": 0.1,
                "shots_total_per90": 1.0,
            },
        ]
    )
    avail = eng.evaluate_role_availability(df)
    assert avail["enabled_role"].enabled is True
    assert avail["disabled_role"].enabled is False
    assert "pressures" in avail["disabled_role"].disabled_reason

    _, disabled_scores = eng.score_role(df, "disabled_role")
    assert disabled_scores.empty

    _, enabled_scores = eng.score_role(df, "enabled_role")
    assert len(enabled_scores) == 3
    assert enabled_scores.iloc[0]["player_id"] == 1
    assert enabled_scores.iloc[0]["role_fit_score"] == 100.0


def test_role_fit_service_real_data():
    svc = RoleFitService()
    f_df = svc.fe.build_features("2024-25", svc.min_minutes, svc.features_cfg.get("features", {}))
    avail = svc.get_role_availability(f_df)

    # Pressing forward MUST be disabled due to missing pressures data
    assert avail["pressing_forward"].enabled is False
    # Core roles MUST be enabled
    assert avail["inside_forward"].enabled is True
    assert avail["deep_lying_playmaker"].enabled is True
    assert avail["ball_winning_midfielder"].enabled is True

    res = svc.score_players_for_role(f_df, "inside_forward", min_minutes=900)
    assert not res["scores_df"].empty
    assert res["scores_df"]["role_fit_score"].between(0, 100).all()
