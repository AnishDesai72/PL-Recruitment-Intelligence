"""
src/db/repositories.py
======================
Data Access Layer and Reusable Repositories (Section 18, P1.8 & P2).

Per Hard Rule 3: "SQL lives only in src/db/. Streamlit pages contain no SQL
and no training. Training and inference are separate entry points."

Provides typed repositories for querying database entities, precomputed views,
and analytical features without raw SQL leaking into UI or ML layers.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)


class PlayerRepository:
    """Queries canonical player identities and profiles."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def get_by_id(self, player_id: int) -> dict[str, Any] | None:
        """Fetch canonical player row by player_id."""
        with self.engine.connect() as conn:
            row = (
                conn.execute(
                    text("""
                    SELECT player_id, full_name, name_normalized, date_of_birth,
                           nationality, second_nationality, height_cm, preferred_foot,
                           primary_position, secondary_position, position_group,
                           is_versatile, contract_expiry_date, wage_eur_per_year,
                           release_clause_eur, created_at, updated_at
                    FROM recruitment.players
                    WHERE player_id = :pid
                    """),
                    {"pid": player_id},
                )
                .mappings()
                .first()
            )
        return dict(row) if row else None

    def search_by_name(self, query: str, limit: int = 25) -> list[dict[str, Any]]:
        """Search players by normalized prefix or substring match."""
        from src.data.normalizer import normalize_name

        q_norm = normalize_name(query)
        pattern = f"%{q_norm}%"
        with self.engine.connect() as conn:
            rows = (
                conn.execute(
                    text("""
                    SELECT player_id, full_name, name_normalized, date_of_birth,
                           nationality, primary_position, position_group
                    FROM recruitment.players
                    WHERE name_normalized LIKE :pattern
                    ORDER BY full_name
                    LIMIT :lim
                    """),
                    {"pattern": pattern, "lim": limit},
                )
                .mappings()
                .all()
            )
        return [dict(r) for r in rows]

    def get_all_players(self) -> pd.DataFrame:
        """Fetch all canonical player identities into a DataFrame."""
        with self.engine.connect() as conn:
            return pd.read_sql(
                text("""
                    SELECT player_id, full_name, name_normalized, date_of_birth,
                           nationality, height_cm, preferred_foot,
                           primary_position, secondary_position, position_group,
                           is_versatile
                    FROM recruitment.players
                    ORDER BY player_id
                    """),
                conn,
            )

    def get_scouting_catalog(
        self,
        season: str = "2024-25",
        config_version: str = "v1.0",
    ) -> pd.DataFrame:
        """Fetch product-season scouting catalog (no 2025-26 data) with scores, clusters, and values."""
        query = """
            SELECT
                p.player_id,
                p.full_name,
                p.primary_position,
                p.secondary_position,
                p.position_group,
                p.is_versatile,
                p.nationality,
                p.height_cm,
                p.preferred_foot,
                CASE
                    WHEN p.date_of_birth IS NOT NULL
                    THEN ROUND(((se.snapshot_date - p.date_of_birth)::NUMERIC / 365.25), 1)
                    ELSE NULL
                END AS age_at_snapshot,
                c.club_id AS primary_club_id,
                c.club_name AS primary_club_name,
                l.league_name AS primary_league_name,
                ps.minutes_total,
                ps.is_low_sample,
                ps.performance_score,
                ps.league_relative_score,
                ps.data_completeness_score,
                ps.confidence_level,
                ps.percentiles_json,
                ps.undervalued_flag,
                vm.model_value_eur,
                vm.reference_value_eur,
                vm.reference_value_date,
                vm.value_delta_eur,
                vm.value_delta_pct,
                vm.model_version AS valuation_model_version,
                lmv.market_value_eur AS latest_market_value_eur,
                pc.cluster_label,
                pc.cluster_name
            FROM recruitment.player_scores ps
            JOIN recruitment.seasons se
                 ON se.season = ps.season
                AND se.season_role = 'product'
            JOIN recruitment.players p ON p.player_id = ps.player_id
            LEFT JOIN recruitment.squad_membership sm
                   ON sm.player_id = p.player_id
                  AND sm.season = ps.season
                  AND sm.is_primary_club = TRUE
            LEFT JOIN recruitment.clubs c ON c.club_id = sm.club_id
            LEFT JOIN recruitment.leagues l ON l.league_id = c.league_id
            LEFT JOIN recruitment.player_valuations_model vm
                   ON vm.player_id = p.player_id
                  AND vm.season = ps.season
                  AND vm.model_version = (
                      SELECT model_version FROM recruitment.model_runs
                      WHERE model_kind = 'valuation' AND is_active = TRUE
                      ORDER BY training_date DESC LIMIT 1
                  )
            LEFT JOIN recruitment.v_latest_market_value lmv
                   ON lmv.player_id = p.player_id
            LEFT JOIN recruitment.player_clusters pc
                   ON pc.player_id = p.player_id
                  AND pc.season = ps.season
                  AND pc.model_version = (
                      SELECT model_version FROM recruitment.model_runs
                      WHERE model_kind = 'clustering' AND is_active = TRUE
                      ORDER BY training_date DESC LIMIT 1
                  )
            WHERE ps.season = :season
              AND ps.config_version = :config_version
            ORDER BY ps.performance_score DESC NULLS LAST, ps.minutes_total DESC
        """
        with self.engine.connect() as conn:
            return pd.read_sql(
                text(query),
                conn,
                params={"season": season, "config_version": config_version},
            )


class StatsRepository:
    """Queries outfield and goalkeeper performance stats."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def get_per90_stats_product_season(self) -> pd.DataFrame:
        """Fetch product-season per-90 stats from v_player_per90_stats."""
        with self.engine.connect() as conn:
            return pd.read_sql(
                text("SELECT * FROM recruitment.v_player_per90_stats"),
                conn,
            )

    def get_outfield_stats_for_season(
        self, season: str = "2024-25", min_minutes: int = 0
    ) -> pd.DataFrame:
        """Fetch raw outfield season stats for a given season with minutes filter."""
        with self.engine.connect() as conn:
            return pd.read_sql(
                text("""
                    SELECT s.*, p.full_name, p.primary_position, p.position_group,
                           c.club_name, l.league_name
                    FROM recruitment.player_season_stats s
                    JOIN recruitment.players p ON p.player_id = s.player_id
                    JOIN recruitment.clubs c ON c.club_id = s.club_id
                    JOIN recruitment.leagues l ON l.league_id = s.league_id
                    WHERE s.season = :season AND s.minutes_played >= :min_min
                    ORDER BY s.minutes_played DESC
                    """),
                conn,
                params={"season": season, "min_min": min_minutes},
            )

    def get_gk_stats_for_season(self, season: str = "2024-25") -> pd.DataFrame:
        """Fetch goalkeeper season stats for a given season."""
        with self.engine.connect() as conn:
            return pd.read_sql(
                text("""
                    SELECT g.*, p.full_name, c.club_name, l.league_name
                    FROM recruitment.player_season_gk_stats g
                    JOIN recruitment.players p ON p.player_id = g.player_id
                    JOIN recruitment.clubs c ON c.club_id = g.club_id
                    JOIN recruitment.leagues l ON l.league_id = g.league_id
                    WHERE g.season = :season
                    ORDER BY g.minutes_played DESC
                    """),
                conn,
                params={"season": season},
            )

    def get_player_club_stints(
        self, player_id: int, season: str = "2024-25"
    ) -> list[dict[str, Any]]:
        """Fetch raw club-stint rows from squad_membership & stats for a player in a season."""
        with self.engine.connect() as conn:
            rows = (
                conn.execute(
                    text("""
                    SELECT sm.club_id, c.club_name, l.league_name, sm.is_primary_club,
                           COALESCE(sm.minutes_played, 0) AS sm_minutes,
                           COALESCE(sm.appearances, 0) AS sm_appearances,
                           pss.matches_played, pss.minutes_played AS stats_minutes,
                           pss.goals, pss.assists, pss.xg, pss.npxg, pss.xa
                    FROM recruitment.squad_membership sm
                    JOIN recruitment.clubs c ON c.club_id = sm.club_id
                    JOIN recruitment.leagues l ON l.league_id = c.league_id
                    LEFT JOIN recruitment.player_season_stats pss
                           ON pss.player_id = sm.player_id
                          AND pss.club_id = sm.club_id
                          AND pss.season = sm.season
                    WHERE sm.player_id = :pid AND sm.season = :season
                    ORDER BY sm.is_primary_club DESC, sm.minutes_played DESC NULLS LAST
                    """),
                    {"pid": player_id, "season": season},
                )
                .mappings()
                .all()
            )
        return [dict(r) for r in rows]


class ClubRepository:
    """Queries clubs, leagues, and season-time squad memberships."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def get_all_clubs(self) -> list[dict[str, Any]]:
        """Fetch all 110 seeded clubs joined with league metadata."""
        with self.engine.connect() as conn:
            rows = conn.execute(text("""
                    SELECT c.club_id, c.club_name, c.country, c.source_club_id_tm,
                           l.league_id, l.league_name, l.is_client_league
                    FROM recruitment.clubs c
                    JOIN recruitment.leagues l ON l.league_id = c.league_id
                    ORDER BY l.is_client_league DESC, l.league_name, c.club_name
                    """)).mappings().all()
        return [dict(r) for r in rows]

    def get_pl_clubs(self) -> list[dict[str, Any]]:
        """Fetch all Premier League clubs (is_client_league = TRUE)."""
        with self.engine.connect() as conn:
            rows = conn.execute(text("""
                    SELECT c.club_id, c.club_name, c.country, c.source_club_id_tm
                    FROM recruitment.clubs c
                    JOIN recruitment.leagues l ON l.league_id = c.league_id
                    WHERE l.is_client_league = TRUE
                    ORDER BY c.club_name
                    """)).mappings().all()
        return [dict(r) for r in rows]

    def get_club_summary_product_season(self) -> pd.DataFrame:
        """Fetch all club summaries for product season from v_club_summary."""
        with self.engine.connect() as conn:
            return pd.read_sql(
                text("SELECT * FROM recruitment.v_club_summary ORDER BY league_id, club_name"),
                conn,
            )

    def get_pl_squads_product_season(self) -> pd.DataFrame:
        """Fetch PL squad memberships from v_pl_squads_product_season."""
        with self.engine.connect() as conn:
            return pd.read_sql(
                text(
                    "SELECT * FROM recruitment.v_pl_squads_product_season ORDER BY club_name, full_name"
                ),
                conn,
            )

    def get_multi_club_notes(self, season: str = "2024-25") -> dict[int, str]:
        """Return {player_id: 'Club X (n min), ...'} for players with non-primary stints."""
        with self.engine.connect() as conn:
            rows = conn.execute(
                text("""
                    SELECT sm.player_id, c.club_name, COALESCE(sm.minutes_played, 0) AS mins
                    FROM recruitment.squad_membership sm
                    JOIN recruitment.clubs c ON c.club_id = sm.club_id
                    WHERE sm.season = :season
                      AND sm.is_primary_club = FALSE
                    ORDER BY sm.player_id, sm.minutes_played DESC NULLS LAST
                    """),
                {"season": season},
            ).fetchall()
        by_pid: dict[int, list[str]] = {}
        for pid, cname, mins in rows:
            by_pid.setdefault(int(pid), []).append(f"{cname} ({int(mins):,} min)")
        return {pid: "also played for: " + ", ".join(parts) for pid, parts in by_pid.items()}

    def get_product_season_kpis(self, season: str = "2024-25") -> dict[str, int]:
        """Fetch top-level product season KPI counts (clubs, leagues, scored players, PL clubs)."""
        with self.engine.connect() as conn:
            row = (
                conn.execute(
                    text("""
                        SELECT
                            (SELECT COUNT(*) FROM recruitment.leagues) AS total_leagues,
                            (SELECT COUNT(*) FROM recruitment.clubs) AS total_clubs,
                            (SELECT COUNT(*) FROM recruitment.clubs c
                             JOIN recruitment.leagues l ON l.league_id = c.league_id
                             WHERE l.is_client_league = TRUE) AS pl_clubs,
                            (SELECT COUNT(DISTINCT player_id) FROM recruitment.player_scores
                             WHERE season = :season AND performance_score IS NOT NULL) AS scored_players,
                            (SELECT COUNT(DISTINCT player_id) FROM recruitment.player_scores
                             WHERE season = :season AND undervalued_flag = TRUE) AS undervalued_count
                        """),
                    {"season": season},
                )
                .mappings()
                .first()
            )
        return dict(row) if row else {}


class ValuationRepository:
    """Queries Transfermarkt market valuations and model valuations."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def get_latest_market_values(self) -> pd.DataFrame:
        """Fetch acquisition cost proxy values from v_latest_market_value."""
        with self.engine.connect() as conn:
            return pd.read_sql(
                text("""
                    SELECT lmv.*, p.full_name, p.primary_position, p.position_group
                    FROM recruitment.v_latest_market_value lmv
                    JOIN recruitment.players p ON p.player_id = lmv.player_id
                    """),
                conn,
            )

    def get_snapshot_market_values(self, season: str = "2024-25") -> pd.DataFrame:
        """Fetch market values at season snapshot from v_market_value_at_snapshot."""
        with self.engine.connect() as conn:
            return pd.read_sql(
                text("""
                    SELECT mv.*, p.full_name, p.primary_position, p.position_group
                    FROM recruitment.v_market_value_at_snapshot mv
                    JOIN recruitment.players p ON p.player_id = mv.player_id
                    WHERE mv.season = :season
                    """),
                conn,
                params={"season": season},
            )

    def get_undervalued_players(self) -> pd.DataFrame:
        """Fetch potentially undervalued players from v_undervalued_players."""
        with self.engine.connect() as conn:
            return pd.read_sql(
                text("SELECT * FROM recruitment.v_undervalued_players"),
                conn,
            )

    def get_snapshot_values_within_staleness(
        self, season: str = "2024-25", max_staleness_days: int = 270
    ) -> pd.DataFrame:
        """Fetch one-sided snapshot market values <= snapshot_date within max staleness days."""
        with self.engine.connect() as conn:
            return pd.read_sql(
                text("""
                    SELECT player_id, season, valuation_date, market_value_eur, days_stale
                    FROM recruitment.v_market_value_at_snapshot
                    WHERE season = :season
                      AND days_stale >= 0
                      AND days_stale <= :max_days
                      AND market_value_eur > 0
                    """),
                conn,
                params={"season": season, "max_days": max_staleness_days},
            )

    def save_model_valuations(self, rows: list[dict[str, Any]]) -> int:
        """Bulk upsert OOF / out-of-time model valuations into recruitment.player_valuations_model."""
        if not rows:
            return 0

        stmt = text("""
            INSERT INTO recruitment.player_valuations_model
                (player_id, season, model_version, model_value_eur,
                 reference_value_eur, reference_value_date)
            VALUES
                (:player_id, :season, :model_version, :model_value_eur,
                 :reference_value_eur, :reference_value_date)
            ON CONFLICT (player_id, season, model_version)
            DO UPDATE SET
                model_value_eur = EXCLUDED.model_value_eur,
                reference_value_eur = EXCLUDED.reference_value_eur,
                reference_value_date = EXCLUDED.reference_value_date,
                scored_at = now()
            """)
        with self.engine.begin() as conn:
            for i in range(0, len(rows), 1000):
                conn.execute(stmt, rows[i : i + 1000])
        return len(rows)

    def get_model_valuations(
        self, season: str = "2024-25", model_version: str | None = None
    ) -> pd.DataFrame:
        """Fetch stored model valuations joined with player & club info."""
        query = """
            SELECT
                vm.valuation_id,
                vm.player_id,
                p.full_name,
                p.primary_position,
                p.position_group,
                c.club_name,
                l.league_name,
                vm.season,
                vm.model_version,
                vm.model_value_eur,
                vm.reference_value_eur,
                vm.reference_value_date,
                vm.value_delta_eur,
                vm.value_delta_pct,
                vm.scored_at
            FROM recruitment.player_valuations_model vm
            JOIN recruitment.model_runs mr
                 ON mr.model_version = vm.model_version
                AND mr.model_kind = 'valuation'
            JOIN recruitment.players p ON p.player_id = vm.player_id
            LEFT JOIN recruitment.squad_membership sm
                   ON sm.player_id = p.player_id
                  AND sm.season = vm.season
                  AND sm.is_primary_club = TRUE
            LEFT JOIN recruitment.clubs c ON c.club_id = sm.club_id
            LEFT JOIN recruitment.leagues l ON l.league_id = c.league_id
            WHERE vm.season = :season
        """
        params: dict[str, Any] = {"season": season}
        if model_version is not None:
            query += " AND vm.model_version = :mv"
            params["mv"] = model_version
        else:
            query += " AND mr.is_active = TRUE"

        query += " ORDER BY vm.value_delta_eur DESC NULLS LAST"
        with self.engine.connect() as conn:
            return pd.read_sql(text(query), conn, params=params)


class TransferRepository:
    """Queries historical player transfers."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def get_player_transfers(self, player_id: int) -> list[dict[str, Any]]:
        """Fetch transfers for a specific player ordered by transfer_date desc."""
        with self.engine.connect() as conn:
            rows = (
                conn.execute(
                    text("""
                    SELECT t.transfer_id, t.player_id, t.transfer_date, t.season,
                           t.transfer_fee_eur, t.market_value_at_transfer_eur,
                           t.transfer_type, t.from_club_name_raw, t.to_club_name_raw,
                           fc.club_name AS from_club_canonical,
                           tc.club_name AS to_club_canonical
                    FROM recruitment.transfers t
                    LEFT JOIN recruitment.clubs fc ON fc.club_id = t.from_club_id
                    LEFT JOIN recruitment.clubs tc ON tc.club_id = t.to_club_id
                    WHERE t.player_id = :pid
                    ORDER BY t.transfer_date DESC NULLS LAST
                    """),
                    {"pid": player_id},
                )
                .mappings()
                .all()
            )
        return [dict(r) for r in rows]


class ScoresRepository:
    """Queries computed player performance scores, percentiles, and confidence tiers."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def get_player_scores(
        self,
        season: str = "2024-25",
        config_version: str = "v1.0",
        feature_version: str = "v1.0",
        min_minutes: int | None = None,
    ) -> pd.DataFrame:
        """Fetch stored scores joined with player details and primary club."""
        query = """
            SELECT
                ps.player_score_id,
                ps.player_id,
                p.full_name,
                ps.position_pool,
                p.nationality,
                p.date_of_birth,
                c.club_name,
                l.league_name,
                ps.season,
                ps.minutes_total,
                ps.is_low_sample,
                ps.performance_score,
                ps.league_relative_score,
                ps.data_completeness_score,
                ps.confidence_level,
                ps.percentiles_json,
                ps.scored_at
            FROM recruitment.player_scores ps
            JOIN recruitment.players p ON p.player_id = ps.player_id
            LEFT JOIN recruitment.squad_membership sm
                   ON sm.player_id = ps.player_id
                  AND sm.season = ps.season
                  AND sm.is_primary_club = TRUE
            LEFT JOIN recruitment.clubs c ON c.club_id = sm.club_id
            LEFT JOIN recruitment.leagues l ON l.league_id = c.league_id
            WHERE ps.season = :season
              AND ps.config_version = :config_version
              AND ps.feature_version = :feature_version
        """
        params: dict[str, Any] = {
            "season": season,
            "config_version": config_version,
            "feature_version": feature_version,
        }
        if min_minutes is not None:
            query += " AND ps.minutes_total >= :min_minutes"
            params["min_minutes"] = min_minutes

        query += " ORDER BY ps.performance_score DESC NULLS LAST"

        with self.engine.connect() as conn:
            return pd.read_sql(text(query), conn, params=params)

    def get_top_players_by_position(
        self,
        position: str,
        season: str = "2024-25",
        config_version: str = "v1.0",
        limit: int = 10,
        min_minutes: int = 450,
        exclude_low_confidence: bool = False,
    ) -> pd.DataFrame:
        """Fetch top-N players for a specific position pool ordered by performance_score."""
        query = """
            SELECT
                ps.player_id,
                p.full_name,
                ps.position_pool,
                c.club_name,
                l.league_name,
                ps.minutes_total,
                ps.performance_score,
                ps.league_relative_score,
                ps.data_completeness_score,
                ps.confidence_level
            FROM recruitment.player_scores ps
            JOIN recruitment.players p ON p.player_id = ps.player_id
            LEFT JOIN recruitment.squad_membership sm
                   ON sm.player_id = ps.player_id
                  AND sm.season = ps.season
                  AND sm.is_primary_club = TRUE
            LEFT JOIN recruitment.clubs c ON c.club_id = sm.club_id
            LEFT JOIN recruitment.leagues l ON l.league_id = c.league_id
            WHERE ps.season = :season
              AND ps.config_version = :config_version
              AND ps.position_pool = :position
              AND ps.minutes_total >= :min_minutes
              AND ps.performance_score IS NOT NULL
        """
        params: dict[str, Any] = {
            "season": season,
            "config_version": config_version,
            "position": position,
            "min_minutes": min_minutes,
            "limit": limit,
        }
        if exclude_low_confidence:
            query += " AND ps.confidence_level != 'low'"

        query += " ORDER BY ps.performance_score DESC LIMIT :limit"

        with self.engine.connect() as conn:
            return pd.read_sql(text(query), conn, params=params)

    def get_player_score(
        self,
        player_id: int,
        season: str = "2024-25",
        config_version: str = "v1.0",
    ) -> dict[str, Any] | None:
        """Fetch individual player score row."""
        with self.engine.connect() as conn:
            row = (
                conn.execute(
                    text("""
                    SELECT *
                    FROM recruitment.player_scores
                    WHERE player_id = :pid
                      AND season = :season
                      AND config_version = :config_version
                    """),
                    {"pid": player_id, "season": season, "config_version": config_version},
                )
                .mappings()
                .first()
            )
        return dict(row) if row else None

    def get_confidence_tier_counts(
        self,
        season: str = "2024-25",
        config_version: str = "v1.0",
    ) -> dict[str, int]:
        """Fetch distribution of players across confidence tiers."""
        with self.engine.connect() as conn:
            rows = conn.execute(
                text("""
                SELECT confidence_level, COUNT(*)
                FROM recruitment.player_scores
                WHERE season = :season
                  AND config_version = :config_version
                GROUP BY confidence_level
                """),
                {"season": season, "config_version": config_version},
            ).fetchall()
        return {r[0]: r[1] for r in rows}

    def update_undervalued_flags(
        self,
        flag_updates: list[dict[str, Any]],
        valuation_model_version: str,
        season: str = "2024-25",
        config_version: str = "v1.0",
        feature_version: str = "v1.0",
    ) -> int:
        """Update undervalued_flag and valuation_model_version on recruitment.player_scores."""
        if not flag_updates:
            return 0

        stmt = text("""
            UPDATE recruitment.player_scores
            SET valuation_model_version = :vm_ver,
                undervalued_flag = :u_flag
            WHERE player_id = :player_id
              AND season = :season
              AND config_version = :config_version
              AND feature_version = :feature_version
            """)
        payload = [
            {
                "player_id": int(u["player_id"]),
                "u_flag": bool(u["undervalued_flag"]),
                "vm_ver": valuation_model_version,
                "season": season,
                "config_version": config_version,
                "feature_version": feature_version,
            }
            for u in flag_updates
        ]
        with self.engine.begin() as conn:
            for i in range(0, len(payload), 1000):
                conn.execute(stmt, payload[i : i + 1000])
        return len(payload)


class SquadRepository:
    """Queries and persists Premier League squad membership analytics and needs."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def get_pl_squad_players_for_analysis(
        self,
        season: str = "2024-25",
        config_version: str = "v1.0",
        feature_version: str = "v1.0",
        membership_min_minutes: int = 0,
    ) -> pd.DataFrame:
        """Fetch PL club squad members with 2024-25 performance scores and snapshot age."""
        query = text("""
            SELECT
                c.club_id,
                c.club_name,
                sm.player_id,
                p.full_name,
                p.primary_position,
                p.position_group,
                p.date_of_birth,
                se.snapshot_date,
                CASE
                    WHEN p.date_of_birth IS NOT NULL
                    THEN ROUND(((se.snapshot_date - p.date_of_birth)::NUMERIC / 365.25), 2)
                    ELSE NULL
                END AS age_at_snapshot,
                COALESCE(sm.minutes_played, 0) AS club_minutes,
                sm.appearances AS club_appearances,
                sm.is_primary_club,
                ps.minutes_total AS season_minutes,
                ps.is_low_sample,
                ps.performance_score,
                ps.confidence_level
            FROM recruitment.clubs c
            JOIN recruitment.leagues l ON l.league_id = c.league_id
            JOIN recruitment.squad_membership sm
                 ON sm.club_id = c.club_id
                AND sm.season = :season
            JOIN recruitment.seasons se ON se.season = sm.season
            JOIN recruitment.players p ON p.player_id = sm.player_id
            LEFT JOIN recruitment.player_scores ps
                   ON ps.player_id = sm.player_id
                  AND ps.season = sm.season
                  AND ps.config_version = :config_version
                  AND ps.feature_version = :feature_version
            WHERE l.is_client_league = TRUE
              AND COALESCE(sm.minutes_played, 0) >= :min_minutes
            ORDER BY c.club_name, p.primary_position, sm.minutes_played DESC
            """)
        with self.engine.connect() as conn:
            return pd.read_sql(
                query,
                conn,
                params={
                    "season": season,
                    "config_version": config_version,
                    "feature_version": feature_version,
                    "min_minutes": membership_min_minutes,
                },
            )

    def save_squad_needs(self, rows: list[dict[str, Any]]) -> int:
        """Bulk upsert calculated squad needs into recruitment.squad_needs."""
        if not rows:
            return 0

        stmt = text("""
            INSERT INTO recruitment.squad_needs
                (club_id, season, position_group, specific_position,
                 priority, need_score, components_json, config_version,
                 data_limited, notes)
            VALUES
                (:club_id, :season, :position_group, :specific_position,
                 :priority, :need_score, CAST(:components_json AS JSONB), :config_version,
                 :data_limited, :notes)
            ON CONFLICT (club_id, season, position_group, COALESCE(specific_position, ''), config_version)
            DO UPDATE SET
                priority = EXCLUDED.priority,
                need_score = EXCLUDED.need_score,
                components_json = EXCLUDED.components_json,
                data_limited = EXCLUDED.data_limited,
                notes = EXCLUDED.notes,
                created_at = now()
            """)

        payload = []
        for r in rows:
            item = dict(r)
            if not isinstance(item.get("components_json"), str):
                item["components_json"] = json.dumps(item.get("components_json") or {})
            payload.append(item)

        with self.engine.begin() as conn:
            for i in range(0, len(payload), 500):
                conn.execute(stmt, payload[i : i + 500])

        return len(payload)

    def get_squad_needs(
        self,
        club_id: int | None = None,
        season: str = "2024-25",
        config_version: str = "v1.0",
    ) -> pd.DataFrame:
        """Fetch stored squad_needs joined with club_name."""
        query = """
            SELECT
                sn.need_id,
                sn.club_id,
                c.club_name,
                sn.season,
                sn.position_group,
                sn.specific_position,
                sn.priority,
                sn.need_score,
                sn.components_json,
                sn.config_version,
                sn.data_limited,
                sn.notes,
                sn.created_at
            FROM recruitment.squad_needs sn
            JOIN recruitment.clubs c ON c.club_id = sn.club_id
            WHERE sn.season = :season
              AND sn.config_version = :config_version
        """
        params: dict[str, Any] = {
            "season": season,
            "config_version": config_version,
        }
        if club_id is not None:
            query += " AND sn.club_id = :club_id"
            params["club_id"] = club_id

        query += " ORDER BY c.club_name, sn.priority ASC NULLS LAST, sn.specific_position"

        with self.engine.connect() as conn:
            return pd.read_sql(text(query), conn, params=params)


class ModelRunRepository:
    """Manages model_runs registration and active model selection."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def register_model_run(
        self,
        model_name: str,
        model_version: str,
        model_kind: str,
        dataset_version: str | None = None,
        feature_version: str | None = None,
        config_hash: str | None = None,
        metrics: dict[str, Any] | None = None,
        feature_list: Any = None,
        parameters: dict[str, Any] | None = None,
        artifact_path: str | None = None,
        activate: bool = True,
    ) -> int:
        """Register or update a model_runs entry, optionally marking it active for model_name."""
        with self.engine.begin() as conn:
            if activate:
                conn.execute(
                    text(
                        "UPDATE recruitment.model_runs SET is_active = FALSE "
                        "WHERE model_name = :model_name AND model_version <> :model_version AND is_active = TRUE"
                    ),
                    {"model_name": model_name, "model_version": model_version},
                )

            run_id = conn.execute(
                text("""
                    INSERT INTO recruitment.model_runs
                        (model_name, model_version, model_kind, dataset_version, feature_version,
                         config_hash, metrics_json, feature_list_json, parameters_json,
                         artifact_path, is_active)
                    VALUES
                        (:model_name, :model_version, :model_kind, :dataset_version, :feature_version,
                         :config_hash, CAST(:metrics_json AS JSONB), CAST(:feature_list_json AS JSONB),
                         CAST(:parameters_json AS JSONB), :artifact_path, :is_active)
                    ON CONFLICT (model_version)
                    DO UPDATE SET
                        model_name = EXCLUDED.model_name,
                        model_kind = EXCLUDED.model_kind,
                        dataset_version = EXCLUDED.dataset_version,
                        feature_version = EXCLUDED.feature_version,
                        config_hash = EXCLUDED.config_hash,
                        metrics_json = EXCLUDED.metrics_json,
                        feature_list_json = EXCLUDED.feature_list_json,
                        parameters_json = EXCLUDED.parameters_json,
                        artifact_path = EXCLUDED.artifact_path,
                        is_active = EXCLUDED.is_active,
                        training_date = now()
                    RETURNING model_run_id
                    """),
                {
                    "model_name": model_name,
                    "model_version": model_version,
                    "model_kind": model_kind,
                    "dataset_version": dataset_version,
                    "feature_version": feature_version,
                    "config_hash": config_hash,
                    "metrics_json": json.dumps(metrics or {}),
                    "feature_list_json": json.dumps(feature_list or {}),
                    "parameters_json": json.dumps(parameters or {}),
                    "artifact_path": artifact_path,
                    "is_active": activate,
                },
            ).scalar()
        return int(run_id)

    def get_active_run(
        self, model_kind: str, model_name: str | None = None
    ) -> dict[str, Any] | None:
        """Fetch active model run for a kind (and optional model_name)."""
        query = """
            SELECT * FROM recruitment.model_runs
            WHERE model_kind = :model_kind AND is_active = TRUE
        """
        params: dict[str, Any] = {"model_kind": model_kind}
        if model_name is not None:
            query += " AND model_name = :model_name"
            params["model_name"] = model_name
        query += " ORDER BY training_date DESC LIMIT 1"

        with self.engine.connect() as conn:
            row = conn.execute(text(query), params).mappings().first()
        return dict(row) if row else None


class IntelligenceRepository:
    """Queries and persists player similarity neighbors and K-Means archetypes."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def save_player_similarity(self, rows: list[dict[str, Any]]) -> int:
        """Bulk upsert top-K player similarity rows into recruitment.player_similarity."""
        if not rows:
            return 0

        stmt = text("""
            INSERT INTO recruitment.player_similarity
                (player_id, similar_player_id, season, similarity_score,
                 rank, method, model_version)
            VALUES
                (:player_id, :similar_player_id, :season, :similarity_score,
                 :rank, :method, :model_version)
            ON CONFLICT (player_id, similar_player_id, season, method, model_version)
            DO UPDATE SET
                similarity_score = EXCLUDED.similarity_score,
                rank = EXCLUDED.rank,
                created_at = now()
            """)
        with self.engine.begin() as conn:
            # Clear existing rows for same (season, model_version, method) to guarantee rank uniqueness cleanly
            first = rows[0]
            conn.execute(
                text(
                    "DELETE FROM recruitment.player_similarity "
                    "WHERE season = :season AND model_version = :mv AND method = :method"
                ),
                {
                    "season": first["season"],
                    "mv": first["model_version"],
                    "method": first["method"],
                },
            )
            for i in range(0, len(rows), 1000):
                conn.execute(stmt, rows[i : i + 1000])
        return len(rows)

    def get_similar_players(
        self,
        player_id: int,
        season: str = "2024-25",
        model_version: str | None = None,
        limit: int = 25,
    ) -> pd.DataFrame:
        """Fetch stored similar players for an anchor player."""
        query = """
            SELECT
                psim.player_id,
                psim.similar_player_id,
                p.full_name,
                p.primary_position,
                p.nationality,
                c.club_name,
                l.league_name,
                ps.performance_score,
                ps.minutes_total,
                ps.confidence_level,
                psim.similarity_score,
                psim.rank,
                psim.method,
                psim.model_version
            FROM recruitment.player_similarity psim
            JOIN recruitment.model_runs mr
                 ON mr.model_version = psim.model_version
                AND mr.model_kind = 'similarity'
            JOIN recruitment.players p ON p.player_id = psim.similar_player_id
            LEFT JOIN recruitment.squad_membership sm
                   ON sm.player_id = p.player_id
                  AND sm.season = psim.season
                  AND sm.is_primary_club = TRUE
            LEFT JOIN recruitment.clubs c ON c.club_id = sm.club_id
            LEFT JOIN recruitment.leagues l ON l.league_id = c.league_id
            LEFT JOIN recruitment.player_scores ps
                   ON ps.player_id = p.player_id
                  AND ps.season = psim.season
            WHERE psim.player_id = :pid
              AND psim.season = :season
        """
        params: dict[str, Any] = {"pid": player_id, "season": season, "limit": limit}
        if model_version is not None:
            query += " AND psim.model_version = :mv"
            params["mv"] = model_version
        else:
            query += " AND mr.is_active = TRUE"

        query += " ORDER BY psim.rank ASC LIMIT :limit"

        with self.engine.connect() as conn:
            return pd.read_sql(text(query), conn, params=params)

    def save_player_clusters(self, rows: list[dict[str, Any]]) -> int:
        """Bulk upsert player cluster assignments into recruitment.player_clusters."""
        if not rows:
            return 0

        stmt = text("""
            INSERT INTO recruitment.player_clusters
                (player_id, season, position, cluster_label, cluster_name, model_version)
            VALUES
                (:player_id, :season, :position, :cluster_label, :cluster_name, :model_version)
            ON CONFLICT (player_id, season, model_version)
            DO UPDATE SET
                position = EXCLUDED.position,
                cluster_label = EXCLUDED.cluster_label,
                cluster_name = EXCLUDED.cluster_name,
                created_at = now()
            """)
        with self.engine.begin() as conn:
            for i in range(0, len(rows), 1000):
                conn.execute(stmt, rows[i : i + 1000])
        return len(rows)

    def get_player_clusters(
        self,
        season: str = "2024-25",
        model_version: str | None = None,
        position: str | None = None,
    ) -> pd.DataFrame:
        """Fetch stored cluster assignments joined with player details."""
        query = """
            SELECT
                pc.player_id,
                p.full_name,
                pc.season,
                pc.position,
                pc.cluster_label,
                pc.cluster_name,
                pc.model_version,
                c.club_name,
                l.league_name,
                ps.performance_score,
                ps.minutes_total
            FROM recruitment.player_clusters pc
            JOIN recruitment.model_runs mr
                 ON mr.model_version = pc.model_version
                AND mr.model_kind = 'clustering'
            JOIN recruitment.players p ON p.player_id = pc.player_id
            LEFT JOIN recruitment.squad_membership sm
                   ON sm.player_id = pc.player_id
                  AND sm.season = pc.season
                  AND sm.is_primary_club = TRUE
            LEFT JOIN recruitment.clubs c ON c.club_id = sm.club_id
            LEFT JOIN recruitment.leagues l ON l.league_id = c.league_id
            LEFT JOIN recruitment.player_scores ps
                   ON ps.player_id = pc.player_id
                  AND ps.season = pc.season
            WHERE pc.season = :season
        """
        params: dict[str, Any] = {"season": season}
        if model_version is not None:
            query += " AND pc.model_version = :mv"
            params["mv"] = model_version
        else:
            query += " AND mr.is_active = TRUE"

        if position is not None:
            query += " AND pc.position = :position"
            params["position"] = position

        query += " ORDER BY pc.position, pc.cluster_label, ps.performance_score DESC NULLS LAST"

        with self.engine.connect() as conn:
            return pd.read_sql(text(query), conn, params=params)


class RecruitmentRepository:
    """Queries candidate pools and persists decomposable recruitment scores."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def get_candidate_base_pool(
        self,
        season: str = "2024-25",
        config_version: str = "v1.0",
        feature_version: str = "v1.0",
        valuation_model_version: str | None = None,
        max_cost_staleness_days: int = 365,
    ) -> pd.DataFrame:
        """Fetch product-season candidate pool with scores, valuations, latest costs, and clusters."""
        query = """
            SELECT
                ps.player_id,
                p.full_name,
                p.primary_position,
                p.secondary_position,
                p.position_group,
                p.nationality,
                p.preferred_foot,
                p.date_of_birth,
                CASE
                    WHEN p.date_of_birth IS NOT NULL
                    THEN ROUND(((se.snapshot_date - p.date_of_birth)::NUMERIC / 365.25), 2)
                    ELSE NULL
                END AS age_at_snapshot,
                sm.club_id AS primary_club_id,
                c.club_name AS primary_club_name,
                l.league_id AS primary_league_id,
                l.league_name AS primary_league_name,
                ps.minutes_total,
                ps.is_low_sample,
                ps.performance_score,
                ps.league_relative_score,
                ps.data_completeness_score,
                ps.confidence_level,
                ps.undervalued_flag,
                vm.model_version AS valuation_model_version,
                vm.model_value_eur,
                vm.reference_value_eur,
                vm.reference_value_date,
                vm.value_delta_eur,
                vm.value_delta_pct,
                lmv.market_value_eur AS latest_market_value_eur,
                lmv.valuation_date AS latest_market_value_date,
                lmv.days_before_dataset_end AS cost_staleness_days,
                pc.cluster_label,
                pc.cluster_name
            FROM recruitment.player_scores ps
            JOIN recruitment.players p ON p.player_id = ps.player_id
            JOIN recruitment.seasons se ON se.season = ps.season
            JOIN recruitment.squad_membership sm
                 ON sm.player_id = ps.player_id
                AND sm.season = ps.season
                AND sm.is_primary_club = TRUE
            JOIN recruitment.clubs c ON c.club_id = sm.club_id
            JOIN recruitment.leagues l ON l.league_id = c.league_id
            JOIN recruitment.player_valuations_model vm
                 ON vm.player_id = ps.player_id
                AND vm.season = ps.season
            JOIN recruitment.model_runs mr
                 ON mr.model_version = vm.model_version
                AND mr.model_kind = 'valuation'
            LEFT JOIN recruitment.v_latest_market_value lmv
                   ON lmv.player_id = ps.player_id
                  AND lmv.days_before_dataset_end <= :max_cost_days
            LEFT JOIN recruitment.player_clusters pc
                   ON pc.player_id = ps.player_id
                  AND pc.season = ps.season
                  AND pc.model_version = (
                      SELECT model_version FROM recruitment.model_runs
                      WHERE model_kind = 'clustering' AND is_active = TRUE
                      ORDER BY training_date DESC LIMIT 1
                  )
            WHERE ps.season = :season
              AND ps.config_version = :config_version
              AND ps.feature_version = :feature_version
              AND ps.performance_score IS NOT NULL
        """
        params: dict[str, Any] = {
            "season": season,
            "config_version": config_version,
            "feature_version": feature_version,
            "max_cost_days": max_cost_staleness_days,
        }
        if valuation_model_version is not None:
            query += " AND vm.model_version = :vm_ver"
            params["vm_ver"] = valuation_model_version
        else:
            query += " AND mr.is_active = TRUE"

        with self.engine.connect() as conn:
            return pd.read_sql(text(query), conn, params=params)

    def get_club_roster_ids_by_club(self, season: str = "2024-25") -> dict[int, set[int]]:
        """Return {club_id: {player_id, ...}} for all squad_membership rows in season."""
        with self.engine.connect() as conn:
            rows = conn.execute(
                text("""
                    SELECT club_id, player_id
                    FROM recruitment.squad_membership
                    WHERE season = :season
                    """),
                {"season": season},
            ).fetchall()
        rosters: dict[int, set[int]] = {}
        for cid, pid in rows:
            rosters.setdefault(int(cid), set()).add(int(pid))
        return rosters

    def save_recruitment_scores(self, rows: list[dict[str, Any]]) -> int:
        """Bulk upsert batch recruitment_scores into recruitment.recruitment_scores."""
        if not rows:
            return 0

        stmt = text("""
            INSERT INTO recruitment.recruitment_scores
                (target_club_id, candidate_player_id, season,
                 performance_score, role_fit_score, similarity_score,
                 value_score, age_fit_score, need_score, overall_score,
                 confidence_level, config_version, weights_json, model_version)
            VALUES
                (:target_club_id, :candidate_player_id, :season,
                 :performance_score, :role_fit_score, :similarity_score,
                 :value_score, :age_fit_score, :need_score, :overall_score,
                 :confidence_level, :config_version, CAST(:weights_json AS JSONB), :model_version)
            ON CONFLICT (target_club_id, candidate_player_id, season, model_version, config_version)
            DO UPDATE SET
                performance_score = EXCLUDED.performance_score,
                role_fit_score = EXCLUDED.role_fit_score,
                similarity_score = EXCLUDED.similarity_score,
                value_score = EXCLUDED.value_score,
                age_fit_score = EXCLUDED.age_fit_score,
                need_score = EXCLUDED.need_score,
                overall_score = EXCLUDED.overall_score,
                confidence_level = EXCLUDED.confidence_level,
                weights_json = EXCLUDED.weights_json,
                scored_at = now()
            """)
        payload = []
        for r in rows:
            item = dict(r)
            if not isinstance(item.get("weights_json"), str):
                item["weights_json"] = json.dumps(item.get("weights_json") or {})
            payload.append(item)

        with self.engine.begin() as conn:
            for i in range(0, len(payload), 1000):
                conn.execute(stmt, payload[i : i + 1000])
        return len(payload)

    def get_recruitment_scores(
        self,
        target_club_id: int,
        season: str = "2024-25",
        config_version: str = "v1.0",
        model_version: str | None = None,
        limit: int = 50,
    ) -> pd.DataFrame:
        """Fetch persisted batch recruitment rankings for a PL club."""
        query = """
            SELECT
                rs.score_id,
                rs.target_club_id,
                rs.candidate_player_id,
                p.full_name,
                p.primary_position,
                p.position_group,
                p.nationality,
                c.club_name AS current_club,
                l.league_name AS current_league,
                ps.minutes_total,
                rs.performance_score,
                rs.role_fit_score,
                rs.similarity_score,
                rs.value_score,
                rs.age_fit_score,
                rs.need_score,
                rs.overall_score,
                rs.confidence_level,
                rs.weights_json,
                rs.model_version,
                vm.model_value_eur,
                vm.reference_value_eur,
                vm.value_delta_pct,
                lmv.market_value_eur AS latest_market_value_eur
            FROM recruitment.recruitment_scores rs
            JOIN recruitment.model_runs mr
                 ON mr.model_version = rs.model_version
                AND mr.model_kind = 'valuation'
            JOIN recruitment.players p ON p.player_id = rs.candidate_player_id
            LEFT JOIN recruitment.squad_membership sm
                   ON sm.player_id = p.player_id
                  AND sm.season = rs.season
                  AND sm.is_primary_club = TRUE
            LEFT JOIN recruitment.clubs c ON c.club_id = sm.club_id
            LEFT JOIN recruitment.leagues l ON l.league_id = c.league_id
            LEFT JOIN recruitment.player_scores ps
                   ON ps.player_id = p.player_id
                  AND ps.season = rs.season
                  AND ps.config_version = rs.config_version
            LEFT JOIN recruitment.player_valuations_model vm
                   ON vm.player_id = p.player_id
                  AND vm.season = rs.season
                  AND vm.model_version = rs.model_version
            LEFT JOIN recruitment.v_latest_market_value lmv
                   ON lmv.player_id = p.player_id
            WHERE rs.target_club_id = :club_id
              AND rs.season = :season
              AND rs.config_version = :config_version
        """
        params: dict[str, Any] = {
            "club_id": target_club_id,
            "season": season,
            "config_version": config_version,
            "limit": limit,
        }
        if model_version is not None:
            query += " AND rs.model_version = :mv"
            params["mv"] = model_version
        else:
            query += " AND mr.is_active = TRUE"

        query += " ORDER BY rs.overall_score DESC LIMIT :limit"

        with self.engine.connect() as conn:
            return pd.read_sql(text(query), conn, params=params)


class OptimizationRepository:
    """Persists and retrieves CP-SAT transfer optimization runs, plans, and selected players."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def save_optimization_run(
        self,
        target_club_id: int,
        budget_eur: float,
        constraints: dict[str, Any],
        status: str,
        config_version: str,
        model_version: str,
        random_seed: int,
        plans: list[dict[str, Any]],
    ) -> int:
        """Persist optimization run, plans (1..K), and selected players into DB."""
        with self.engine.begin() as conn:
            run_id = conn.execute(
                text("""
                    INSERT INTO recruitment.optimization_runs
                        (target_club_id, budget_eur, constraints, objective,
                         status, config_version, model_version, random_seed, completed_at)
                    VALUES
                        (:club_id, :budget_eur, CAST(:constraints AS JSONB), 'maximize_overall_score',
                         :status, :config_version, :model_version, :seed, now())
                    RETURNING run_id
                    """),
                {
                    "club_id": target_club_id,
                    "budget_eur": budget_eur,
                    "constraints": json.dumps(constraints),
                    "status": status,
                    "config_version": config_version,
                    "model_version": model_version,
                    "seed": random_seed,
                },
            ).scalar()

            for plan in plans:
                p_num = int(plan["plan_number"])
                conn.execute(
                    text("""
                        INSERT INTO recruitment.optimization_plans
                            (run_id, plan_number, solver_status, objective_value, total_cost_eur)
                        VALUES
                            (:run_id, :plan_number, :solver_status, :obj_val, :total_cost_eur)
                        """),
                    {
                        "run_id": run_id,
                        "plan_number": p_num,
                        "solver_status": str(plan.get("solver_status", status)),
                        "obj_val": plan.get("objective_value"),
                        "total_cost_eur": plan.get("total_cost_eur"),
                    },
                )

                for rank_i, cand in enumerate(plan.get("players", []), start=1):
                    conn.execute(
                        text("""
                            INSERT INTO recruitment.optimization_results
                                (run_id, plan_number, player_id, recommended,
                                 allocated_budget_eur, rank)
                            VALUES
                                (:run_id, :plan_number, :player_id, TRUE,
                                 :cost_eur, :rank)
                            """),
                        {
                            "run_id": run_id,
                            "plan_number": p_num,
                            "player_id": int(cand["player_id"]),
                            "cost_eur": float(cand["acquisition_cost_eur"]),
                            "rank": rank_i,
                        },
                    )
        return int(run_id)

    def get_recent_optimization_runs(
        self, club_id: int | None = None, limit: int = 20
    ) -> pd.DataFrame:
        """Fetch recent optimization runs joined with club and plan counts."""
        query = """
            SELECT
                r.run_id,
                r.target_club_id,
                c.club_name,
                r.budget_eur,
                r.status,
                r.config_version,
                r.model_version,
                r.random_seed,
                r.created_at,
                COUNT(p.plan_id) AS n_plans
            FROM recruitment.optimization_runs r
            JOIN recruitment.clubs c ON c.club_id = r.target_club_id
            LEFT JOIN recruitment.optimization_plans p ON p.run_id = r.run_id
        """
        params: dict[str, Any] = {"limit": limit}
        if club_id is not None:
            query += " WHERE r.target_club_id = :cid"
            params["cid"] = club_id
        query += " GROUP BY r.run_id, c.club_name ORDER BY r.created_at DESC LIMIT :limit"

        with self.engine.connect() as conn:
            return pd.read_sql(text(query), conn, params=params)
