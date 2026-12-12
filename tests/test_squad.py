"""
tests/test_squad.py
===================
Unit and integration tests for Squad Intelligence Engine (Prompt 8 / P2).
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics.squad import (
    SquadAnalyzer,
    compute_age_risk,
    compute_depth_score,
    compute_position_strength,
)
from src.db.connection import get_engine
from src.db.repositories import SquadRepository


def _make_squad_rows(rows: list[dict]) -> pd.DataFrame:
    defaults = {
        "club_id": 1,
        "club_name": "Test FC",
        "player_id": 1,
        "full_name": "Player",
        "primary_position": "CB",
        "position_group": "DEF",
        "age_at_snapshot": 25.0,
        "club_minutes": 1800,
        "season_minutes": 1800,
        "is_low_sample": False,
        "performance_score": 70.0,
    }
    return pd.DataFrame([{**defaults, **r} for r in rows])


def test_position_strength_minutes_weighted():
    # Two scored players, starter_slots = 2 -> minutes-weighted average
    df = _make_squad_rows(
        [
            {"player_id": 1, "performance_score": 80.0, "club_minutes": 3000},
            {"player_id": 2, "performance_score": 60.0, "club_minutes": 1000},
            {"player_id": 3, "performance_score": 40.0, "club_minutes": 2000},
        ]
    )
    # Top 2 by score are 80 (3000 min) and 60 (1000 min) -> (80*3000 + 60*1000)/4000 = 75.0
    assert compute_position_strength(df, starter_slots=2) == 75.0


def test_position_strength_no_scored_players_returns_none():
    df = _make_squad_rows(
        [
            {"player_id": 1, "performance_score": None, "club_minutes": 1000},
            {"player_id": 2, "performance_score": 80.0, "is_low_sample": True, "club_minutes": 200},
        ]
    )
    assert compute_position_strength(df, starter_slots=2) is None


def test_depth_score_empty_slot_penalty_vs_missing_stats_renormalization():
    # 1. Empty slot penalty: ideal_depth=3, 2 scored players [80, 60], 3rd slot empty
    df_thin = _make_squad_rows(
        [
            {"player_id": 1, "performance_score": 80.0},
            {"player_id": 2, "performance_score": 60.0},
        ]
    )
    score_thin, qty_thin, qual_thin = compute_depth_score(
        df_thin, ideal_depth=3, depth_weights=[0.5, 0.3, 0.2]
    )
    assert qty_thin == pytest.approx(2 / 3, abs=1e-4)
    # Quality = 0.5*0.8 + 0.3*0.6 + 0.2*0.0 = 0.58
    assert qual_thin == pytest.approx(0.58, abs=1e-4)
    assert score_thin == pytest.approx(100 * (0.4 * (2 / 3) + 0.6 * 0.58), abs=0.05)

    # 2. Unscored occupied slot: 3 players [80, 60, None], missing slot excluded & renormalized
    df_unscored = _make_squad_rows(
        [
            {"player_id": 1, "performance_score": 80.0},
            {"player_id": 2, "performance_score": 60.0},
            {"player_id": 3, "performance_score": None, "club_minutes": 0},
        ]
    )
    score_unsc, qty_unsc, qual_unsc = compute_depth_score(
        df_unscored, ideal_depth=3, depth_weights=[0.5, 0.3, 0.2]
    )
    assert qty_unsc == 1.0
    # Weights [0.5, 0.3] renormalized over 0.8 -> (0.5*0.8 + 0.3*0.6)/0.8 = 0.725
    assert qual_unsc == pytest.approx(0.725, abs=1e-4)
    assert score_unsc == pytest.approx(100 * (0.4 * 1.0 + 0.6 * 0.725), abs=0.05)


def test_age_risk_minutes_sorted_share():
    df = _make_squad_rows(
        [
            {"player_id": 1, "club_minutes": 2800, "age_at_snapshot": 33.0},  # >= 32 (weight 0.5)
            {"player_id": 2, "club_minutes": 2500, "age_at_snapshot": 26.0},  # < 32 (weight 0.3)
            {"player_id": 3, "club_minutes": 1000, "age_at_snapshot": 32.0},  # >= 32 (weight 0.2)
        ]
    )
    # 0.5 + 0.2 = 0.7 -> 70.0
    assert (
        compute_age_risk(df, ideal_depth=3, depth_weights=[0.5, 0.3, 0.2], age_threshold=32) == 70.0
    )


def test_analyzer_end_to_end_with_data_limited_position():
    cfg = {
        "squad": {
            "ideal_depth": {p: 2 for p in ["GK", "CB", "FB", "DM", "CM", "AM", "W", "ST"]},
            "starter_slots": {p: 1 for p in ["GK", "CB", "FB", "DM", "CM", "AM", "W", "ST"]},
            "age_risk_threshold": {p: 32 for p in ["GK", "CB", "FB", "DM", "CM", "AM", "W", "ST"]},
            "depth_weights": [0.5, 0.3, 0.2],
            "depth_blend": {"quantity": 0.4, "quality": 0.6},
            "need_weights": {
                "weakness": 0.35,
                "depth_risk": 0.25,
                "age_risk": 0.15,
                "performance_gap": 0.25,
            },
            "target_percentile": 75,
        }
    }
    analyzer = SquadAnalyzer(cfg)

    # Club 1 stronger than Club 2 at CB; neither has scored GK or ST
    squad_df = _make_squad_rows(
        [
            {
                "club_id": 1,
                "club_name": "Club A",
                "player_id": 1,
                "primary_position": "CB",
                "position_group": "DEF",
                "performance_score": 85.0,
            },
            {
                "club_id": 1,
                "club_name": "Club A",
                "player_id": 2,
                "primary_position": "CB",
                "position_group": "DEF",
                "performance_score": 75.0,
            },
            {
                "club_id": 2,
                "club_name": "Club B",
                "player_id": 3,
                "primary_position": "CB",
                "position_group": "DEF",
                "performance_score": 50.0,
            },
            {
                "club_id": 2,
                "club_name": "Club B",
                "player_id": 4,
                "primary_position": "GK",
                "position_group": "GK",
                "performance_score": None,
            },
        ]
    )

    needs_rows, summary_df = analyzer.analyze_league_squads(squad_df, season="2024-25")
    assert len(summary_df) == 2

    cb_a = next(r for r in needs_rows if r["club_id"] == 1 and r["specific_position"] == "CB")
    cb_b = next(r for r in needs_rows if r["club_id"] == 2 and r["specific_position"] == "CB")
    gk_b = next(r for r in needs_rows if r["club_id"] == 2 and r["specific_position"] == "GK")

    assert cb_a["data_limited"] is False
    assert cb_b["data_limited"] is False
    assert cb_b["need_score"] > cb_a["need_score"]
    # Data-limited positions enforce NULL need_score and NULL priority
    assert gk_b["data_limited"] is True
    assert gk_b["need_score"] is None
    assert gk_b["priority"] is None


@pytest.fixture(scope="module")
def db_engine():
    return get_engine()


class TestSquadAnalysisDB:
    def test_squad_needs_persisted_and_valid(self, db_engine):
        repo = SquadRepository(db_engine)
        df = repo.get_squad_needs(season="2024-25", config_version="v1.0")
        assert not df.empty
        # 23 seeded PL clubs * 8 canonical positions = 184 rows
        assert df["club_id"].nunique() >= 20
        assert len(df) == df["club_id"].nunique() * 8

        # Outfield positions with data must have non-null priority and score in [0, 100]
        scored_needs = df[~df["data_limited"]]
        assert not scored_needs.empty
        assert scored_needs["need_score"].between(0, 100).all()
        assert scored_needs["priority"].notna().all()

        # Data-limited rows must satisfy DB contract (need_score is NULL & priority is NULL)
        dl_needs = df[df["data_limited"]]
        assert dl_needs["need_score"].isna().all()
        assert dl_needs["priority"].isna().all()
