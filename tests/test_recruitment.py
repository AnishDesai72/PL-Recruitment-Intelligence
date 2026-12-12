"""
tests/test_recruitment.py
=========================
Unit, property, and DB integration tests for Recruitment Scoring Engine (Prompt 11 / P5).
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics.recruitment import (
    RecruitmentScorer,
    compute_age_fit_score,
    compute_raw_efficiency,
    compute_weighted_overall_score,
    format_score_breakdown,
)
from src.db.connection import get_engine
from src.db.repositories import ClubRepository, RecruitmentRepository


def test_age_fit_score_band_and_decay():
    assert compute_age_fit_score(24.0, 18.0, 32.0, 4.0) == 100.0
    assert compute_age_fit_score(18.0, 18.0, 32.0, 4.0) == 100.0
    assert compute_age_fit_score(32.0, 18.0, 32.0, 4.0) == 100.0
    # 2 years over 32 -> 50.0
    assert compute_age_fit_score(34.0, 18.0, 32.0, 4.0) == 50.0
    # 5 years over 32 -> clamped to 0.0
    assert compute_age_fit_score(37.0, 18.0, 32.0, 4.0) == 0.0
    # 1 year under 18 -> 75.0
    assert compute_age_fit_score(17.0, 18.0, 32.0, 4.0) == 75.0
    assert compute_age_fit_score(None) is None


@pytest.mark.parametrize("poor_perf", [10.0, 25.0, 40.0])
@pytest.mark.parametrize("poor_cost", [10_000_000.0, 20_000_000.0, 30_000_000.0])
@pytest.mark.parametrize("elite_perf", [75.0, 85.0, 95.0])
@pytest.mark.parametrize("mult", [1.0, 2.5, 5.0])
def test_efficiency_property_poor_player_never_beats_elite_within_5x_cost(
    poor_perf: float, poor_cost: float, elite_perf: float, mult: float
):
    """Section 10.7 property test: a poor player (perf <= 40, cost >= €10M) must not
    have a higher Efficiency than an elite player (perf >= 75) costing up to 5x as much."""
    elite_cost = poor_cost * mult
    poor_eff = compute_raw_efficiency(poor_perf, poor_cost, cost_floor_eur=2_000_000.0)
    elite_eff = compute_raw_efficiency(elite_perf, elite_cost, cost_floor_eur=2_000_000.0)
    assert elite_eff > poor_eff


def test_weight_renormalization_missing_components():
    base_weights = {
        "performance": 0.25,
        "role_fit": 0.20,
        "value": 0.20,
        "need": 0.15,
        "age": 0.10,
        "similarity": 0.10,
    }
    # Release 1 batch: role_fit and similarity omitted -> remaining sum = 0.70
    comps = {
        "performance": 80.0,
        "role_fit": None,
        "value": 70.0,
        "need": 60.0,
        "age": 100.0,
        "similarity": None,
    }
    score, eff_w = compute_weighted_overall_score(comps, base_weights)
    assert sum(eff_w.values()) == pytest.approx(1.0, abs=1e-3)
    assert eff_w["performance"] == pytest.approx(0.25 / 0.70, abs=1e-3)
    expected = (0.25 * 80 + 0.20 * 70 + 0.15 * 60 + 0.10 * 100) / 0.70
    assert score == pytest.approx(expected, abs=0.05)

    breakdown = format_score_breakdown(comps, eff_w, score)
    assert "Performance" in breakdown
    assert "Role" not in breakdown
    assert f"Total {score:.1f}/100" in breakdown


def test_scorer_excludes_target_club_and_low_confidence():
    rec_cfg = {
        "recruitment": {
            "weights": {
                "performance": 0.25,
                "role_fit": 0.20,
                "value": 0.20,
                "need": 0.15,
                "age": 0.10,
                "similarity": 0.10,
            },
            "value_split": {"undervaluation": 0.5, "efficiency": 0.5},
            "cost_floor_eur": 2_000_000.0,
            "fee_premium": 1.0,
            "age": {"min": 18, "max": 32, "decay_years": 4},
            "position_match_factor": {"same_primary": 1.0, "same_group": 0.5},
            "exclude_low_confidence": True,
        }
    }
    settings_cfg = {"scouting": {"min_minutes": 450}}
    scorer = RecruitmentScorer(rec_cfg, settings_cfg)

    pool = pd.DataFrame(
        [
            {
                "player_id": 1,
                "full_name": "Own Player",
                "primary_position": "ST",
                "position_group": "FWD",
                "primary_club_name": "Target FC",
                "primary_league_name": "PL",
                "minutes_total": 2000,
                "performance_score": 90.0,
                "confidence_level": "high",
                "age_at_snapshot": 24.0,
                "reference_value_eur": 20e6,
                "model_value_eur": 30e6,
                "value_delta_pct": 50.0,
                "latest_market_value_eur": 22e6,
                "valuation_model_version": "val_v1",
            },
            {
                "player_id": 2,
                "full_name": "Low Conf",
                "primary_position": "ST",
                "position_group": "FWD",
                "primary_club_name": "Other",
                "primary_league_name": "PL",
                "minutes_total": 1000,
                "performance_score": 85.0,
                "confidence_level": "low",
                "age_at_snapshot": 24.0,
                "reference_value_eur": 10e6,
                "model_value_eur": 15e6,
                "value_delta_pct": 50.0,
                "latest_market_value_eur": 10e6,
                "valuation_model_version": "val_v1",
            },
            {
                "player_id": 3,
                "full_name": "Valid Target",
                "primary_position": "ST",
                "position_group": "FWD",
                "primary_club_name": "Other",
                "primary_league_name": "L1",
                "minutes_total": 1800,
                "performance_score": 80.0,
                "confidence_level": "high",
                "age_at_snapshot": 23.0,
                "reference_value_eur": 15e6,
                "model_value_eur": 25e6,
                "value_delta_pct": 66.7,
                "latest_market_value_eur": 18e6,
                "valuation_model_version": "val_v1",
            },
        ]
    )
    prep = scorer.prepare_position_value_scores(pool)
    needs = pd.DataFrame(
        [{"club_id": 99, "specific_position": "ST", "need_score": 70.0, "data_limited": False}]
    )

    ranked = scorer.score_candidates_for_club(
        prepared_pool_df=prep,
        target_club_id=99,
        club_roster_ids={1},  # player 1 is already at club 99
        club_needs_df=needs,
    )
    assert list(ranked["candidate_player_id"]) == [3]
    assert ranked.iloc[0]["need_score"] == 70.0


@pytest.fixture(scope="module")
def db_engine():
    return get_engine()


class TestRecruitmentDB:
    def test_recruitment_scores_persisted_for_pl_clubs(self, db_engine):
        club_repo = ClubRepository(db_engine)
        rec_repo = RecruitmentRepository(db_engine)
        pl_clubs = club_repo.get_pl_clubs()
        assert len(pl_clubs) >= 20

        first_cid = int(pl_clubs[0]["club_id"])
        top = rec_repo.get_recruitment_scores(target_club_id=first_cid, season="2024-25", limit=20)
        assert len(top) == 20
        assert top["overall_score"].is_monotonic_decreasing
        assert top["overall_score"].between(0, 100).all()
        assert top["role_fit_score"].isna().all()
        assert top["similarity_score"].isna().all()
