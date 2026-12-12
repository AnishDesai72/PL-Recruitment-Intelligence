"""
tests/test_backbone.py
=======================
Tests for Prompt 4 — normalizer, position mapper, and DB state after backbone load.

DB-dependent tests are skipped automatically when the DB tables are still empty
(i.e. load_backbone.py has not been run yet), so pytest passes before and after
the load.  After the load, all DB tests are enforced.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text

from src.data.normalizer import normalize_name
from src.data.position_mapper import PositionMapper
from src.db.connection import get_engine

# ---------------------------------------------------------------------------
# Normalizer unit tests (no DB)
# ---------------------------------------------------------------------------


class TestNormalizer:
    def test_basic_lowercase(self):
        assert normalize_name("Mohamed Salah") == "mohamed salah"

    def test_diacritics_stripped(self):
        assert normalize_name("Éric Cantona") == "cantona eric"

    def test_hyphen_to_space(self):
        # Hyphen treated as separator → tokens sorted
        assert normalize_name("Trent Alexander-Arnold") == "alexander arnold trent"

    def test_apostrophe_to_space(self):
        assert normalize_name("O'Brien") == "brien o"

    def test_period_to_space(self):
        assert normalize_name("Jr. Smith") == "smith"  # 'jr' dropped

    def test_suffix_jr_dropped(self):
        assert normalize_name("Ronaldo Jr") == "ronaldo"

    def test_suffix_sr_dropped(self):
        assert normalize_name("Jones Sr") == "jones"

    def test_roman_ii_dropped(self):
        assert normalize_name("Henry II") == "henry"

    def test_roman_iii_dropped(self):
        assert normalize_name("James III") == "james"

    def test_roman_iv_dropped(self):
        assert normalize_name("James IV") == "james"

    def test_token_sort(self):
        # Token-sort makes name/surname order irrelevant
        assert normalize_name("Salah Mohamed") == normalize_name("Mohamed Salah")

    def test_empty_string(self):
        assert normalize_name("") == ""

    def test_whitespace_only(self):
        assert normalize_name("   ") == ""

    def test_leading_trailing_whitespace(self):
        assert normalize_name("  Mbappe  ") == "mbappe"

    def test_multiple_spaces_collapsed(self):
        assert normalize_name("Van  Der  Sar") == "der sar van"

    def test_all_suffix_becomes_empty(self):
        # Degenerate: name is only a suffix
        assert normalize_name("Jr") == ""

    def test_type_error(self):
        with pytest.raises(TypeError):
            normalize_name(123)  # type: ignore[arg-type]

    def test_unicode_nfkd(self):
        # ü → u after NFKD + diacritic strip
        assert normalize_name("Müller") == "muller"

    def test_node_accent(self):
        assert normalize_name("André") == "andre"


# ---------------------------------------------------------------------------
# PositionMapper unit tests (no DB)
# ---------------------------------------------------------------------------


class TestPositionMapper:
    @pytest.fixture(scope="class")
    def mapper(self):
        return PositionMapper()

    def test_goalkeeper(self, mapper):
        assert mapper.map("Goalkeeper") == "GK"

    def test_centre_back(self, mapper):
        assert mapper.map("Centre-Back") == "CB"

    def test_left_back(self, mapper):
        assert mapper.map("Left-Back") == "FB"

    def test_right_back(self, mapper):
        assert mapper.map("Right-Back") == "FB"

    def test_defensive_mid(self, mapper):
        assert mapper.map("Defensive Midfield") == "DM"

    def test_central_mid(self, mapper):
        assert mapper.map("Central Midfield") == "CM"

    def test_attacking_mid(self, mapper):
        assert mapper.map("Attacking Midfield") == "AM"

    def test_left_mid_to_winger(self, mapper):
        assert mapper.map("Left Midfield") == "W"

    def test_right_mid_to_winger(self, mapper):
        assert mapper.map("Right Midfield") == "W"

    def test_left_winger(self, mapper):
        assert mapper.map("Left Winger") == "W"

    def test_right_winger(self, mapper):
        assert mapper.map("Right Winger") == "W"

    def test_second_striker(self, mapper):
        assert mapper.map("Second Striker") == "ST"

    def test_centre_forward(self, mapper):
        assert mapper.map("Centre-Forward") == "ST"

    def test_unknown_returns_none(self, mapper):
        assert mapper.map("Unknown Position") is None

    def test_none_input_returns_none(self, mapper):
        assert mapper.map(None) is None

    def test_map_strict_raises_on_unknown(self, mapper):
        with pytest.raises(KeyError):
            mapper.map_strict("Unknown Position")

    def test_map_strict_works_on_known(self, mapper):
        assert mapper.map_strict("Goalkeeper") == "GK"

    def test_all_12_sub_positions_covered(self, mapper):
        expected = {
            "Goalkeeper",
            "Centre-Back",
            "Left-Back",
            "Right-Back",
            "Defensive Midfield",
            "Central Midfield",
            "Attacking Midfield",
            "Left Midfield",
            "Right Midfield",
            "Left Winger",
            "Right Winger",
            "Second Striker",
            "Centre-Forward",
        }
        assert expected == set(mapper.known_sub_positions())


# ---------------------------------------------------------------------------
# DB-dependent tests — only run if backbone has been loaded
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def engine():
    return get_engine()


@pytest.fixture(scope="module")
def player_count(engine):
    with engine.connect() as conn:
        return conn.execute(text("SELECT COUNT(*) FROM recruitment.players")).scalar()


@pytest.fixture(scope="module")
def squad_count_2425(engine):
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT COUNT(*) FROM recruitment.squad_membership " "WHERE season = '2024-25'")
        ).scalar()


@pytest.fixture(scope="module")
def squad_count_2526(engine):
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT COUNT(*) FROM recruitment.squad_membership " "WHERE season = '2025-26'")
        ).scalar()


def _skip_if_empty(count, name):
    if count == 0:
        pytest.skip(f"{name} is empty — run scripts/load_backbone.py first")


class TestBackboneDB:
    def test_players_count_reasonable(self, engine, player_count):
        _skip_if_empty(player_count, "players")
        # Expect at least 2,500 players across the five tracked leagues
        assert player_count >= 2500, f"Expected ≥2500 players, got {player_count}"

    def test_squad_2425_count(self, engine, squad_count_2425):
        _skip_if_empty(squad_count_2425, "squad_membership 2024-25")
        assert (
            squad_count_2425 >= 2000
        ), f"Expected ≥2000 squad rows for 2024-25, got {squad_count_2425}"

    def test_squad_2526_count(self, engine, squad_count_2526):
        _skip_if_empty(squad_count_2526, "squad_membership 2025-26")
        assert (
            squad_count_2526 >= 1500
        ), f"Expected ≥1500 squad rows for 2025-26, got {squad_count_2526}"

    def test_all_pl_clubs_in_squad_2425(self, engine, squad_count_2425):
        """All seeded PL clubs appear in squad_membership 2024-25 with ≥20 players.

        Note: The PL pool includes promoted/relegated clubs relevant to the
        product season; the actual count is determined from the DB, not hardcoded.
        Every seeded PL club must have ≥20 squad rows.
        """
        _skip_if_empty(squad_count_2425, "squad_membership 2024-25")
        with engine.connect() as conn:
            # How many PL clubs were seeded?
            pl_club_count = conn.execute(text("""
                    SELECT COUNT(*)
                    FROM recruitment.clubs c
                    JOIN recruitment.leagues l ON l.league_id = c.league_id
                    WHERE l.is_client_league = TRUE
                    """)).scalar()

            rows = conn.execute(text("""
                    SELECT c.club_name, COUNT(DISTINCT sm.player_id) AS n
                    FROM recruitment.squad_membership sm
                    JOIN recruitment.clubs c ON c.club_id = sm.club_id
                    JOIN recruitment.leagues l ON l.league_id = c.league_id
                    WHERE sm.season = '2024-25' AND l.is_client_league = TRUE
                    GROUP BY c.club_name
                    ORDER BY c.club_name
                    """)).fetchall()

        # Every seeded PL club must appear in squad_membership 2024-25
        assert len(rows) == pl_club_count, (
            f"Expected {pl_club_count} PL clubs in squad_membership 2024-25, "
            f"got {len(rows)}: {[r[0] for r in rows]}"
        )
        # Each club must have at least 20 players
        for club_name, n in rows:
            assert n >= 20, f"Club '{club_name}' has only {n} players in squad_membership 2024-25"

    def test_primary_club_exactly_one_per_player_season(self, engine, squad_count_2425):
        """Every player-season has exactly one is_primary_club = TRUE row."""
        _skip_if_empty(squad_count_2425, "squad_membership 2024-25")
        with engine.connect() as conn:
            # Find any player-season with ≠1 primary club
            bad = conn.execute(text("""
                    SELECT player_id, season, COUNT(*) AS n_primary
                    FROM recruitment.squad_membership
                    WHERE is_primary_club = TRUE
                    GROUP BY player_id, season
                    HAVING COUNT(*) <> 1
                    """)).fetchall()
        assert bad == [], f"Found {len(bad)} player-seasons with ≠1 primary club: {bad[:5]}"

    def test_every_player_season_has_a_primary(self, engine, squad_count_2425):
        """No player-season is missing a primary club flag."""
        _skip_if_empty(squad_count_2425, "squad_membership 2024-25")
        with engine.connect() as conn:
            missing = conn.execute(text("""
                    SELECT player_id, season
                    FROM recruitment.squad_membership
                    GROUP BY player_id, season
                    HAVING BOOL_OR(is_primary_club) = FALSE
                    """)).fetchall()
        assert missing == [], f"Found {len(missing)} player-seasons with no primary club"

    def test_idempotency(self, engine, player_count, squad_count_2425):
        """Running the loader twice produces the same row counts.

        Uses a fresh engine so the long-running backbone load does not exhaust
        the shared module-scoped connection pool during a full pytest run.
        Run individually with:
            pytest tests/test_backbone.py::TestBackboneDB::test_idempotency
        """
        _skip_if_empty(player_count, "players")
        from pathlib import Path

        from src.data.backbone import load_players_backbone
        from src.db.connection import create_db_engine

        isolated_engine = create_db_engine()
        try:
            raw = Path(__file__).resolve().parent.parent / "data" / "raw"
            load_players_backbone(isolated_engine, raw)

            with isolated_engine.connect() as conn:
                p2 = conn.execute(text("SELECT COUNT(*) FROM recruitment.players")).scalar()
                s2 = conn.execute(
                    text(
                        "SELECT COUNT(*) FROM recruitment.squad_membership WHERE season = '2024-25'"
                    )
                ).scalar()
        finally:
            isolated_engine.dispose()

        assert p2 == player_count, f"Idempotency failed: players {player_count} → {p2}"
        assert s2 == squad_count_2425, f"Idempotency failed: squad_2425 {squad_count_2425} → {s2}"

    def test_fk_integrity_squad_to_players(self, engine, squad_count_2425):
        """All player_id in squad_membership reference a row in players."""
        _skip_if_empty(squad_count_2425, "squad_membership 2024-25")
        with engine.connect() as conn:
            orphans = conn.execute(text("""
                    SELECT sm.player_id
                    FROM recruitment.squad_membership sm
                    LEFT JOIN recruitment.players p ON p.player_id = sm.player_id
                    WHERE p.player_id IS NULL
                    LIMIT 5
                    """)).fetchall()
        assert orphans == [], f"Orphan player_ids in squad_membership: {orphans}"

    def test_tm_mappings_count(self, engine, player_count):
        """TM source mapping count equals player count (1:1 for backbone load)."""
        _skip_if_empty(player_count, "players")
        with engine.connect() as conn:
            m = conn.execute(
                text(
                    "SELECT COUNT(*) FROM recruitment.player_source_mapping "
                    "WHERE source_system = 'transfermarkt'"
                )
            ).scalar()
        assert m == player_count, f"TM mapping count ({m}) != players count ({player_count})"

    def test_no_null_name_normalized(self, engine, player_count):
        """name_normalized is never NULL or empty."""
        _skip_if_empty(player_count, "players")
        with engine.connect() as conn:
            bad = conn.execute(
                text(
                    "SELECT COUNT(*) FROM recruitment.players "
                    "WHERE name_normalized IS NULL OR name_normalized = ''"
                )
            ).scalar()
        assert bad == 0, f"{bad} players have null/empty name_normalized"

    def test_no_null_primary_position(self, engine, player_count):
        """primary_position is never NULL."""
        _skip_if_empty(player_count, "players")
        with engine.connect() as conn:
            bad = conn.execute(
                text("SELECT COUNT(*) FROM recruitment.players " "WHERE primary_position IS NULL")
            ).scalar()
        assert bad == 0, f"{bad} players have null primary_position"
