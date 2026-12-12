"""
Test schema v1.1 and migrations against a real PostgreSQL instance.

Validates:
- All required tables and views exist in the 'recruitment' schema
- Model version foreign key enforcement across analytical tables
- Overflow probe on value_delta_pct (reference 25,000 vs model 3,000,000 -> 11,900%)
- Generated column calculations for value_delta_eur and value_delta_pct
- Unique constraints and canonical position constraints
- v_undervalued_players view filters to the active valuation model run
- test_migration_001.sql executes cleanly
"""

import re
from pathlib import Path

import pytest
from sqlalchemy import text

from src.db.connection import get_engine

TESTS_DIR = Path(__file__).resolve().parent
TEST_MIGRATION_SQL = TESTS_DIR / "test_migration_001.sql"

REQUIRED_TABLES = [
    "schema_migrations",
    "seasons",
    "config_versions",
    "leagues",
    "clubs",
    "players",
    "player_source_mapping",
    "player_mapping_candidates",
    "squad_membership",
    "player_season_stats",
    "player_season_gk_stats",
    "player_valuations_market",
    "player_valuations_model",
    "transfers",
    "player_similarity",
    "player_clusters",
    "player_scores",
    "squad_needs",
    "recruitment_scores",
    "optimization_runs",
    "optimization_plans",
    "optimization_results",
    "data_ingestion_log",
    "model_runs",
]

REQUIRED_VIEWS = [
    "v_player_per90_stats",
    "v_latest_market_value",
    "v_market_value_at_snapshot",
    "v_undervalued_players",
    "v_pl_squads_product_season",
    "v_club_summary",
]


@pytest.fixture
def db_conn():
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("SET search_path TO recruitment, public;"))
        yield conn
        conn.rollback()


def test_required_tables_exist(db_conn):
    result = db_conn.execute(text("""
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'recruitment' AND table_type = 'BASE TABLE';
            """))
    existing_tables = {row[0] for row in result.fetchall()}
    for table in REQUIRED_TABLES:
        assert table in existing_tables, f"Missing required table: {table}"


def test_required_views_exist(db_conn):
    result = db_conn.execute(text("""
            SELECT table_name
            FROM information_schema.views
            WHERE table_schema = 'recruitment';
            """))
    existing_views = {row[0] for row in result.fetchall()}
    for view in REQUIRED_VIEWS:
        assert view in existing_views, f"Missing required view: {view}"


def test_model_version_fk_enforcement(db_conn):
    db_conn.execute(text("""
            INSERT INTO seasons (season, season_role, snapshot_date)
            VALUES ('2024-25', 'product', '2025-06-01')
            ON CONFLICT (season) DO NOTHING;
            """))
    db_conn.execute(text("""
            INSERT INTO leagues (league_name, country, is_client_league, in_scouting_pool)
            VALUES ('Test League', 'England', TRUE, TRUE)
            ON CONFLICT (league_name) DO NOTHING;
            """))
    res = db_conn.execute(text("SELECT league_id FROM leagues WHERE league_name = 'Test League';"))
    league_id = res.scalar()

    db_conn.execute(text(f"""
            INSERT INTO clubs (club_name, league_id)
            VALUES ('Test FC', {league_id})
            ON CONFLICT (club_name, league_id) DO NOTHING;
            """))

    db_conn.execute(text("""
            INSERT INTO players (full_name, name_normalized, date_of_birth, primary_position)
            VALUES ('Test Player', 'test player', '2000-01-01', 'ST');
            """))
    res = db_conn.execute(
        text("SELECT player_id FROM players WHERE name_normalized = 'test player';")
    )
    player_id = res.scalar()

    # Attempt to insert valuation with non-existent model_version -> must fail
    with pytest.raises(Exception) as exc_info:
        db_conn.execute(text(f"""
                INSERT INTO player_valuations_model (player_id, season, model_version, model_value_eur)
                VALUES ({player_id}, '2024-25', 'non_existent_version', 5000000);
                """))
    assert "violates foreign key constraint" in str(exc_info.value).lower()
    db_conn.rollback()


def test_overflow_probe_and_generated_columns(db_conn):
    db_conn.execute(text("""
            INSERT INTO seasons (season, season_role, snapshot_date)
            VALUES ('2024-25', 'product', '2025-06-01')
            ON CONFLICT (season) DO NOTHING;
            """))
    db_conn.execute(text("""
            INSERT INTO model_runs (model_name, model_version, model_kind, is_active)
            VALUES ('val_test', 'val_overflow_probe_v1', 'valuation', TRUE)
            ON CONFLICT (model_version) DO NOTHING;
            """))
    db_conn.execute(text("""
            INSERT INTO players (full_name, name_normalized, date_of_birth, primary_position)
            VALUES ('Overflow Tester', 'overflow tester', '2000-01-01', 'ST');
            """))
    res = db_conn.execute(
        text("SELECT player_id FROM players WHERE name_normalized = 'overflow tester';")
    )
    player_id = res.scalar()

    # Overflow probe: reference = 25,000, model = 3,000,000 -> delta_pct = 11,900%
    db_conn.execute(text(f"""
            INSERT INTO player_valuations_model (player_id, season, model_version, model_value_eur, reference_value_eur, reference_value_date)
            VALUES ({player_id}, '2024-25', 'val_overflow_probe_v1', 3000000, 25000, '2025-05-30');
            """))

    res = db_conn.execute(text(f"""
            SELECT value_delta_eur, value_delta_pct
            FROM player_valuations_model
            WHERE player_id = {player_id};
            """))
    delta_eur, delta_pct = res.fetchone()
    assert delta_eur == 2975000.00
    assert delta_pct == 11900.00
    db_conn.rollback()


def test_position_canonical_check(db_conn):
    with pytest.raises(Exception) as exc_info:
        db_conn.execute(text("""
                INSERT INTO players (full_name, name_normalized, date_of_birth, primary_position)
                VALUES ('Bad Pos Player', 'bad pos player', '2000-01-01', 'QB');
                """))
    assert "check constraint" in str(exc_info.value).lower()
    db_conn.rollback()


def test_v_undervalued_players_active_run_only(db_conn):
    db_conn.execute(text("UPDATE config_versions SET is_active = FALSE WHERE is_active = TRUE;"))
    db_conn.execute(text("""
            INSERT INTO seasons (season, season_role, snapshot_date)
            VALUES ('2024-25', 'product', '2025-06-01')
            ON CONFLICT (season) DO NOTHING;
            """))
    db_conn.execute(text("""
            INSERT INTO config_versions (config_version, config_hash, is_active)
            VALUES ('cfg-test-active', 'hash123', TRUE)
            ON CONFLICT (config_version) DO UPDATE SET is_active = TRUE;
            """))
    db_conn.execute(text("""
            INSERT INTO model_runs (model_name, model_version, model_kind, is_active)
            VALUES ('val_active_test', 'val_active_run_v1', 'valuation', TRUE),
                   ('val_inactive_test', 'val_inactive_run_v2', 'valuation', FALSE)
            ON CONFLICT (model_version) DO NOTHING;
            """))
    db_conn.execute(text("""
            INSERT INTO players (full_name, name_normalized, date_of_birth, primary_position)
            VALUES ('Undervalued P1', 'undervalued p1', '2000-01-01', 'ST'),
                   ('Undervalued P2', 'undervalued p2', '2000-01-01', 'ST');
            """))
    res1 = db_conn.execute(
        text("SELECT player_id FROM players WHERE name_normalized = 'undervalued p1';")
    ).scalar()
    res2 = db_conn.execute(
        text("SELECT player_id FROM players WHERE name_normalized = 'undervalued p2';")
    ).scalar()

    # P1 scored with active model
    db_conn.execute(text(f"""
            INSERT INTO player_valuations_model (player_id, season, model_version, model_value_eur, reference_value_eur, reference_value_date)
            VALUES ({res1}, '2024-25', 'val_active_run_v1', 10000000, 5000000, '2025-05-30');
            """))
    # P2 scored with inactive model
    db_conn.execute(text(f"""
            INSERT INTO player_valuations_model (player_id, season, model_version, model_value_eur, reference_value_eur, reference_value_date)
            VALUES ({res2}, '2024-25', 'val_inactive_run_v2', 10000000, 5000000, '2025-05-30');
            """))
    # Score records
    db_conn.execute(text(f"""
            INSERT INTO player_scores (player_id, season, config_version, feature_version, position_pool, is_low_sample, valuation_model_version, undervalued_flag, confidence_level)
            VALUES ({res1}, '2024-25', 'cfg-test-active', 'fv1', 'ST', FALSE, 'val_active_run_v1', TRUE, 'high'),
                   ({res2}, '2024-25', 'cfg-test-active', 'fv1', 'ST', FALSE, 'val_inactive_run_v2', TRUE, 'high');
            """))

    # Query view
    result = db_conn.execute(
        text("SELECT player_id, model_version FROM v_undervalued_players;")
    ).fetchall()
    returned_pids = [row[0] for row in result]
    assert (
        res1 in returned_pids
    ), "Active model run undervalued player must be present in v_undervalued_players"
    assert (
        res2 not in returned_pids
    ), "Inactive model run undervalued player must NOT be in v_undervalued_players"
    db_conn.rollback()


def test_migration_001_sql_clean_execution(db_conn):
    if not TEST_MIGRATION_SQL.exists():
        pytest.skip(f"{TEST_MIGRATION_SQL} does not exist")
    sql_text = TEST_MIGRATION_SQL.read_text(encoding="utf-8")
    clean_lines = [line for line in sql_text.splitlines() if not re.match(r"^\s*\\", line)]
    clean_sql = "\n".join(clean_lines)

    clear_tables_sql = """
    DELETE FROM squad_needs;
    DELETE FROM player_valuations_model;
    DELETE FROM player_clusters;
    DELETE FROM player_similarity;
    DELETE FROM player_scores;
    DELETE FROM optimization_plans;
    DELETE FROM optimization_results;
    DELETE FROM optimization_runs;
    DELETE FROM recruitment_scores;
    DELETE FROM player_season_stats;
    DELETE FROM player_season_gk_stats;
    DELETE FROM player_valuations_market;
    DELETE FROM transfers;
    DELETE FROM squad_membership;
    DELETE FROM player_mapping_candidates;
    DELETE FROM player_source_mapping;
    DELETE FROM players;
    DELETE FROM clubs;
    DELETE FROM leagues;
    DELETE FROM seasons;
    DELETE FROM config_versions;
    DELETE FROM model_runs;
    """

    clean_sql = re.sub(
        r"(BEGIN\s*;)",
        r"\1\n" + clear_tables_sql,
        clean_sql,
        count=1,
        flags=re.IGNORECASE,
    )

    raw_conn = db_conn.connection.dbapi_connection
    cursor = raw_conn.cursor()
    try:
        cursor.execute(clean_sql)
        raw_conn.rollback()
    finally:
        cursor.close()
