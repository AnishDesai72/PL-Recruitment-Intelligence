"""
tests/test_scoring.py
=====================
Unit and integration tests for scoring, percentiles, and confidence tiers (Prompt 7 / P2).
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics.scoring import (
    ScoringEngine,
    compute_confidence_level,
    compute_series_percentiles,
)
from src.db.connection import get_engine
from src.db.repositories import ScoresRepository


def test_percentiles_higher_is_better():
    # 5 qualified players with values 10, 20, 30, 40, 50
    s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, 25.0])
    qualified = pd.Series([True, True, True, True, True, False])

    pcts = compute_series_percentiles(s, qualified, higher_is_better=True)

    # 50.0 is top -> percentile 100.0
    assert pcts.iloc[4] == 100.0
    # 10.0 is lowest -> percentile 20.0 (1/5)
    assert pcts.iloc[0] == 20.0
    # Low sample player with 25.0 is between 20.0 and 30.0 (50th percentile)
    assert 40.0 <= pcts.iloc[5] <= 60.0


def test_percentiles_lower_is_better():
    # Inverted metric like dispossessed: lower is better
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    qualified = pd.Series([True, True, True, True, True])

    pcts = compute_series_percentiles(s, qualified, higher_is_better=False)

    # 1.0 is lowest count -> best percentile (100.0)
    assert pcts.iloc[0] == 100.0
    # 5.0 is highest count -> worst percentile (20.0)
    assert pcts.iloc[4] == 20.0


def test_confidence_level_rules():
    # High: minutes >= 1350, completeness >= 0.85, match_confidence >= 0.95
    assert (
        compute_confidence_level(
            minutes=1400,
            completeness=0.90,
            match_confidence=1.0,
            review_status="auto_accepted",
            appearances_check_passed=True,
        )
        == "high"
    )

    # Medium: minutes >= 450, completeness >= 0.60
    assert (
        compute_confidence_level(
            minutes=500,
            completeness=0.75,
            match_confidence=1.0,
            review_status="auto_accepted",
            appearances_check_passed=True,
        )
        == "medium"
    )

    # Low: minutes < 450
    assert (
        compute_confidence_level(
            minutes=300,
            completeness=0.90,
            match_confidence=1.0,
            review_status="auto_accepted",
            appearances_check_passed=True,
        )
        == "low"
    )

    # Low: completeness < 0.60
    assert (
        compute_confidence_level(
            minutes=1500,
            completeness=0.50,
            match_confidence=1.0,
            review_status="auto_accepted",
            appearances_check_passed=True,
        )
        == "low"
    )

    # Low: unaccepted mapping (needs_review)
    assert (
        compute_confidence_level(
            minutes=1500,
            completeness=0.95,
            match_confidence=0.80,
            review_status="needs_review",
            appearances_check_passed=False,
        )
        == "low"
    )


def test_scoring_engine_renormalization_and_null_threshold():
    """Performance score renormalizes when weight coverage >= 0.85 and returns None below."""
    features_cfg = {
        "features": {
            "CB": {
                "tackles_won": {"weight": 0.50, "higher_is_better": True},
                "interceptions": {"weight": 0.40, "higher_is_better": True},
                "blocks": {"weight": 0.10, "higher_is_better": True},
            }
        }
    }
    settings_cfg = {"scouting": {"min_minutes": 450, "min_weight_coverage": 0.85}}
    scorer = ScoringEngine(None, features_cfg, settings_cfg)

    df = pd.DataFrame(
        [
            {
                "player_id": 1,
                "season": "2024-25",
                "primary_position": "CB",
                "primary_league_id": 1,
                "minutes": 1800,
                "is_low_sample": False,
                "tackles_won_per90": 2.0,
                "interceptions_per90": 1.5,
                "blocks_per90": 0.8,
                "data_completeness_score": 1.0,
                "match_confidence": 1.0,
                "review_status": "auto_accepted",
                "appearances_check_passed": True,
            },
            {
                "player_id": 2,
                "season": "2024-25",
                "primary_position": "CB",
                "primary_league_id": 1,
                "minutes": 1800,
                "is_low_sample": False,
                "tackles_won_per90": 1.0,
                "interceptions_per90": 1.0,
                "blocks_per90": None,  # missing 0.10 -> 0.90 >= 0.85 -> renormalizes
                "data_completeness_score": 0.67,
                "match_confidence": 1.0,
                "review_status": "auto_accepted",
                "appearances_check_passed": True,
            },
            {
                "player_id": 3,
                "season": "2024-25",
                "primary_position": "CB",
                "primary_league_id": 1,
                "minutes": 1800,
                "is_low_sample": False,
                "tackles_won_per90": 1.5,
                "interceptions_per90": None,  # missing 0.40 -> 0.60 < 0.85 -> NULL score
                "blocks_per90": 0.4,
                "data_completeness_score": 0.67,
                "match_confidence": 1.0,
                "review_status": "auto_accepted",
                "appearances_check_passed": True,
            },
        ]
    )

    scored = scorer.score_players(df)
    assert pd.notna(scored.loc[scored["player_id"] == 1, "performance_score"].iloc[0])
    assert pd.notna(scored.loc[scored["player_id"] == 2, "performance_score"].iloc[0])
    assert pd.isna(scored.loc[scored["player_id"] == 3, "performance_score"].iloc[0])


@pytest.fixture(scope="module")
def db_engine():
    return get_engine()


class TestScoringEngineDB:
    def test_scoring_and_repository_queries(self, db_engine):
        repo = ScoresRepository(db_engine)

        # Check that player_scores is populated for 2024-25
        scores_df = repo.get_player_scores(season="2024-25")
        assert not scores_df.empty, "player_scores table should have rows"
        assert len(scores_df) >= 1500

        # Check top strikers
        top_st = repo.get_top_players_by_position("ST", season="2024-25", limit=10)
        assert len(top_st) == 10
        assert "performance_score" in top_st.columns
        # Top score should be high (>= 80)
        assert top_st.iloc[0]["performance_score"] >= 80.0

        # Check confidence distribution
        dist = repo.get_confidence_tier_counts(season="2024-25")
        assert "high" in dist
        assert "medium" in dist
        assert "low" in dist
        assert dist["high"] > 0
        assert dist["medium"] > 0
