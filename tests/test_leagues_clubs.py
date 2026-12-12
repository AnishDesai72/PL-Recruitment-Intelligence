"""Tests for Prompt 3 (P1.3): seasons, config_versions, leagues, clubs, and aliases."""

import pytest
from sqlalchemy import text

from src.data.aliases import ClubAliasResolver
from src.data.seeding import run_p1_3_seeding
from src.db.connection import get_engine


@pytest.fixture(scope="module")
def seeded_db():
    engine = get_engine()
    summary = run_p1_3_seeding(engine)
    return engine, summary


def test_seasons_seeded(seeded_db):
    engine, _ = seeded_db
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT season, season_role, snapshot_date FROM seasons ORDER BY season;")
        ).fetchall()
        assert len(rows) == 2

        s24 = [r for r in rows if r[0] == "2024-25"][0]
        assert s24[1] == "product"
        assert str(s24[2]) == "2025-06-01"

        s25 = [r for r in rows if r[0] == "2025-26"][0]
        assert s25[1] == "validation"
        assert str(s25[2]) == "2026-06-01"


def test_config_versions_seeded(seeded_db):
    engine, _ = seeded_db
    with engine.connect() as conn:
        active_ver = conn.execute(
            text(
                "SELECT config_version, config_hash, is_active FROM config_versions WHERE is_active = TRUE;"
            )
        ).fetchall()
        assert len(active_ver) == 1
        assert active_ver[0][0] == "v1.0"
        assert len(active_ver[0][1]) == 64


def test_leagues_seeded(seeded_db):
    engine, _ = seeded_db
    with engine.connect() as conn:
        leagues = conn.execute(
            text(
                "SELECT league_name, country, tier, source_code, is_client_league, in_scouting_pool FROM leagues ORDER BY league_name;"
            )
        ).fetchall()
        assert len(leagues) == 5

        # All 5 must be in scouting pool
        assert all(lg[5] is True for lg in leagues)

        # Only Premier League is client league
        pl = [lg for lg in leagues if lg[0] == "Premier League"][0]
        assert pl[4] is True
        assert pl[3] == "GB1"

        non_pl = [lg for lg in leagues if lg[0] != "Premier League"]
        assert all(lg[4] is False for lg in non_pl)

        codes = {lg[3] for lg in leagues}
        assert codes == {"GB1", "ES1", "L1", "IT1", "FR1"}


def test_clubs_seeded_and_headcount(seeded_db):
    engine, _ = seeded_db
    with engine.connect() as conn:
        total_clubs = conn.execute(text("SELECT count(*) FROM clubs;")).scalar()
        assert total_clubs == 110

        # Foreign key integrity: every club points to a valid league
        invalid_fks = conn.execute(text("""
                SELECT count(*) FROM clubs c
                LEFT JOIN leagues l ON c.league_id = l.league_id
                WHERE l.league_id IS NULL;
                """)).scalar()
        assert invalid_fks == 0

        # Unique constraint: no duplicate (club_name, league_id)
        dups = conn.execute(text("""
                SELECT club_name, league_id, count(*)
                FROM clubs
                GROUP BY club_name, league_id
                HAVING count(*) > 1;
                """)).fetchall()
        assert len(dups) == 0

        # PL has 23 clubs (20 product-season + 3 promoted in 2025-26)
        pl_clubs = conn.execute(text("""
                SELECT count(*) FROM clubs c
                JOIN leagues l ON c.league_id = l.league_id
                WHERE l.league_name = 'Premier League';
                """)).scalar()
        assert pl_clubs == 23


def test_all_top5_teams_resolved():
    resolver = ClubAliasResolver()
    from pathlib import Path

    import pandas as pd

    top5_csv = Path("data/raw/top5/data/master/player_seasons.csv")
    if top5_csv.exists():
        top5_df = pd.read_csv(top5_csv, low_memory=False)
        teams = sorted(top5_df["team"].unique())
        audit = resolver.audit_coverage(teams, source_system="top5_merged")
        assert len(audit["unresolved"]) == 0
        assert len(audit["resolved"]) == len(teams) == 110


def test_seeding_idempotency(seeded_db):
    engine, _ = seeded_db
    # Run a second time
    summary2 = run_p1_3_seeding(engine)
    assert summary2["clubs_seeded"] == 110

    with engine.connect() as conn:
        total_clubs = conn.execute(text("SELECT count(*) FROM clubs;")).scalar()
        assert total_clubs == 110
        total_leagues = conn.execute(text("SELECT count(*) FROM leagues;")).scalar()
        assert total_leagues == 5
        total_seasons = conn.execute(text("SELECT count(*) FROM seasons;")).scalar()
        assert total_seasons == 2
