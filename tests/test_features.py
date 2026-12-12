"""
tests/test_features.py
======================
Unit and integration tests for feature engineering (Prompt 7 / P2).
"""

from __future__ import annotations

import datetime

import pandas as pd
import pytest

from src.analytics.features import (
    FeatureEngineer,
    calculate_age_at_date,
    calculate_pct,
    calculate_per90,
)
from src.db.connection import get_engine


def test_calculate_per90():
    # 10 goals in 900 minutes = 1.0 per 90
    assert calculate_per90(10, 900) == 1.0
    assert calculate_per90(5, 450) == 1.0
    assert calculate_per90(0, 900) == 0.0
    assert calculate_per90(None, 900) is None
    assert calculate_per90(10, 0) is None
    assert calculate_per90(10, -50) is None


def test_calculate_pct():
    assert calculate_pct(80, 100) == 80.0
    assert calculate_pct(1, 3) == 33.33
    assert calculate_pct(0, 50) == 0.0
    assert calculate_pct(50, 0) is None
    assert calculate_pct(None, 100) is None


def test_calculate_age_at_date():
    dob = datetime.date(2000, 1, 1)
    snapshot = datetime.date(2025, 6, 1)
    age = calculate_age_at_date(dob, snapshot)
    assert age is not None
    assert 25.3 <= age <= 25.5
    assert calculate_age_at_date(None, snapshot) is None


def test_multi_club_aggregation_logic():
    engine = None
    fe = FeatureEngineer(engine)  # engine not used for pure in-memory aggregation

    # Mock player with 2 clubs in the same season
    raw_records = [
        {
            "player_id": 999,
            "full_name": "Test Player",
            "primary_position": "ST",
            "position_group": "FWD",
            "date_of_birth": datetime.date(2001, 5, 1),
            "nationality": "England",
            "club_id": 10,
            "club_name": "Club A",
            "league_id": 1,
            "league_name": "Premier League",
            "season": "2024-25",
            "snapshot_date": datetime.date(2025, 6, 1),
            "matches_played": 10,
            "matches_started": 8,
            "minutes_played": 700,
            "goals": 5,
            "assists": 2,
            "shots_total": 20,
            "passes_completed": 100,
            "passes_attempted": 120,
            "aerial_duels_won": 15,
            "aerial_duels_total": 25,
            "is_primary_club_sm": True,
            "match_confidence": 1.0,
            "review_status": "auto_accepted",
            "appearances_check_passed": True,
        },
        {
            "player_id": 999,
            "full_name": "Test Player",
            "primary_position": "ST",
            "position_group": "FWD",
            "date_of_birth": datetime.date(2001, 5, 1),
            "nationality": "England",
            "club_id": 20,
            "club_name": "Club B",
            "league_id": 1,
            "league_name": "Premier League",
            "season": "2024-25",
            "snapshot_date": datetime.date(2025, 6, 1),
            "matches_played": 5,
            "matches_started": 4,
            "minutes_played": 350,
            "goals": 2,
            "assists": 1,
            "shots_total": 10,
            "passes_completed": 50,
            "passes_attempted": 60,
            "aerial_duels_won": 5,
            "aerial_duels_total": 10,
            "is_primary_club_sm": False,
            "match_confidence": 1.0,
            "review_status": "auto_accepted",
            "appearances_check_passed": True,
        },
    ]

    mock_df = pd.DataFrame(raw_records)
    agg_df = fe.aggregate_multi_club_player_stats(mock_df)

    assert len(agg_df) == 1
    row = agg_df.iloc[0]
    assert row["player_id"] == 999
    # Summed counts
    assert row["minutes_played"] == 1050
    assert row["goals"] == 7
    assert row["assists"] == 3
    assert row["shots_total"] == 30
    assert row["passes_completed"] == 150
    assert row["passes_attempted"] == 180
    assert row["aerial_duels_won"] == 20
    assert row["aerial_duels_total"] == 35
    # Primary club selected (Club A has 700 min vs Club B 350 min)
    assert row["primary_club_id"] == 10
    assert row["primary_club_name"] == "Club A"
    assert "Club B" in row["other_clubs"]


def test_multi_club_deduplicates_season_total_columns_and_preserves_nulls():
    """Understat/SofaScore columns repeated identically across stints must not be doubled,
    and columns that are all-NULL must remain None rather than becoming 0.0."""
    fe = FeatureEngineer(None)
    raw_records = [
        {
            "player_id": 1001,
            "full_name": "Pablo Multi",
            "primary_position": "CB",
            "position_group": "DEF",
            "date_of_birth": datetime.date(1993, 8, 31),
            "nationality": "Spain",
            "club_id": 1,
            "club_name": "Monza",
            "league_id": 4,
            "league_name": "Serie A",
            "season": "2024-25",
            "snapshot_date": datetime.date(2025, 6, 1),
            "minutes_played": 1628,
            "matches_played": 19,
            "tackles_won": 28.0,  # Repeated season total across both rows
            "blocks": None,  # Observed missing
            "is_primary_club_sm": True,
            "match_confidence": 1.0,
            "review_status": "auto_accepted",
            "appearances_check_passed": True,
        },
        {
            "player_id": 1001,
            "full_name": "Pablo Multi",
            "primary_position": "CB",
            "position_group": "DEF",
            "date_of_birth": datetime.date(1993, 8, 31),
            "nationality": "Spain",
            "club_id": 2,
            "club_name": "Fiorentina",
            "league_id": 4,
            "league_name": "Serie A",
            "season": "2024-25",
            "snapshot_date": datetime.date(2025, 6, 1),
            "minutes_played": 1098,
            "matches_played": 13,
            "tackles_won": 28.0,  # Repeated season total across both rows
            "blocks": None,
            "is_primary_club_sm": False,
            "match_confidence": 1.0,
            "review_status": "auto_accepted",
            "appearances_check_passed": True,
        },
    ]
    agg_df = fe.aggregate_multi_club_player_stats(pd.DataFrame(raw_records))
    assert len(agg_df) == 1
    r = agg_df.iloc[0]
    assert r["minutes_played"] == 2726
    assert r["matches_played"] == 32
    assert r["tackles_won"] == 28.0
    assert pd.isna(r["blocks"])


@pytest.fixture(scope="module")
def db_engine():
    return get_engine()


class TestFeatureEngineerDB:
    def test_build_features_product_season(self, db_engine):
        fe = FeatureEngineer(db_engine)
        features_df = fe.build_features(season="2024-25", min_minutes=450)

        assert not features_df.empty
        assert len(features_df) >= 2000
        assert "goals_per90" in features_df.columns
        assert "npxg" in features_df.columns
        assert "pass_completion_pct" in features_df.columns
        assert "aerial_win_pct" in features_df.columns
        assert "age" in features_df.columns
        assert "is_low_sample" in features_df.columns

        # Verify rate calculation logic on real data
        qualified = features_df[features_df["minutes"] >= 900]
        assert not qualified.empty
        sample_player = qualified.iloc[0]
        expected_g_p90 = calculate_per90(sample_player["goals"], sample_player["minutes"])
        assert sample_player["goals_per90"] == expected_g_p90
