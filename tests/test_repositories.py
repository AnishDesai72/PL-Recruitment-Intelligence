"""
tests/test_repositories.py
==========================
Unit and integration tests for Data Access Layer (repositories.py / P1.8).
"""

from __future__ import annotations

import pytest

from src.db.connection import get_engine
from src.db.repositories import (
    ClubRepository,
    PlayerRepository,
    StatsRepository,
    TransferRepository,
    ValuationRepository,
)


@pytest.fixture(scope="module")
def db_engine():
    return get_engine()


class TestRepositories:
    def test_player_repository(self, db_engine):
        repo = PlayerRepository(db_engine)
        players_df = repo.get_all_players()
        assert len(players_df) >= 2500
        assert "player_id" in players_df.columns
        assert "primary_position" in players_df.columns

        first_id = int(players_df.iloc[0]["player_id"])
        p = repo.get_by_id(first_id)
        assert p is not None
        assert p["player_id"] == first_id

        # Search test
        search_res = repo.search_by_name("Saka", limit=5)
        assert len(search_res) >= 1
        assert any("Saka" in r["full_name"] for r in search_res)

    def test_club_repository(self, db_engine):
        repo = ClubRepository(db_engine)
        all_clubs = repo.get_all_clubs()
        assert len(all_clubs) >= 110

        pl_clubs = repo.get_pl_clubs()
        assert len(pl_clubs) >= 20

        summary_df = repo.get_club_summary_product_season()
        assert len(summary_df) >= 110
        assert "squad_size" in summary_df.columns

        pl_squad = repo.get_pl_squads_product_season()
        assert len(pl_squad) >= 400

    def test_stats_repository(self, db_engine):
        repo = StatsRepository(db_engine)
        per90_df = repo.get_per90_stats_product_season()
        assert "goals_per90" in per90_df.columns
        assert "stat_id" in per90_df.columns

        outfield_df = repo.get_outfield_stats_for_season("2024-25", min_minutes=450)
        assert len(outfield_df) >= 1000

        gk_df = repo.get_gk_stats_for_season("2024-25")
        assert len(gk_df) >= 50

    def test_valuation_repository(self, db_engine):
        repo = ValuationRepository(db_engine)
        latest_df = repo.get_latest_market_values()
        assert len(latest_df) >= 2000
        assert "market_value_eur" in latest_df.columns

        snapshot_df = repo.get_snapshot_market_values("2024-25")
        assert len(snapshot_df) >= 2000

    def test_transfer_repository(self, db_engine):
        repo = TransferRepository(db_engine)
        p_repo = PlayerRepository(db_engine)
        players = p_repo.get_all_players()
        first_id = int(players.iloc[0]["player_id"])
        transfers = repo.get_player_transfers(first_id)
        assert isinstance(transfers, list)
