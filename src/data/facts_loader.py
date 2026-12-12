"""
src/data/facts_loader.py
========================
Loads fact tables for accepted player mappings (Prompt 6 / P1.6).

Tables loaded:
1. `recruitment.player_season_stats` (outfield player-season stats)
2. `recruitment.player_season_gk_stats` (goalkeeper stats)
3. `recruitment.player_valuations_market` (Transfermarkt market values from 2023-01-01)
4. `recruitment.transfers` (Transfermarkt transfers with inferred types and club links)
5. `recruitment.data_ingestion_log` (audit trail of loaded batches)
"""

from __future__ import annotations

import datetime
import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.data.aliases import ClubAliasResolver
from src.data.stats_loader import generate_source_player_id

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_RAW_DATA_DIR = _PROJECT_ROOT / "data" / "raw"
_CHUNK_SIZE = 500


def _compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    if not file_path.exists():
        return ""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _val_int(v: Any) -> int | None:
    if pd.isna(v):
        return None
    try:
        return int(float(v))
    except (ValueError, TypeError):
        return None


def _val_float(v: Any, round_digits: int | None = None) -> float | None:
    if pd.isna(v):
        return None
    try:
        f = float(v)
        if np.isnan(f):
            return None
        return round(f, round_digits) if round_digits is not None else f
    except (ValueError, TypeError):
        return None


class FactsLoader:
    """Loads player stats, valuations, and transfers into PostgreSQL."""

    def __init__(self, engine: Engine, raw_data_dir: Path | None = None) -> None:
        self.engine = engine
        self.raw_dir = raw_data_dir or _RAW_DATA_DIR
        self.resolver = ClubAliasResolver()

    def _get_accepted_mappings(self) -> dict[tuple[str, str], int]:
        """Return {(source_player_id, season): player_id} for accepted mappings."""
        with self.engine.connect() as conn:
            rows = conn.execute(text("""
                    SELECT source_player_id, source_season, player_id
                    FROM recruitment.player_source_mapping
                    WHERE source_system = 'top5_merged'
                      AND review_status IN ('auto_accepted', 'manual_accepted')
                      AND player_id IS NOT NULL
                    """)).fetchall()
        return {(r[0], r[1]): r[2] for r in rows}

    def _get_club_league_map(self) -> dict[int, int]:
        """Return {club_id: league_id} for all seeded clubs."""
        with self.engine.connect() as conn:
            rows = conn.execute(text("SELECT club_id, league_id FROM recruitment.clubs")).fetchall()
        return {r[0]: r[1] for r in rows}

    def _get_player_position_map(self) -> dict[int, str]:
        """Return {player_id: primary_position} for all backbone players."""
        with self.engine.connect() as conn:
            rows = conn.execute(
                text("SELECT player_id, primary_position FROM recruitment.players")
            ).fetchall()
        return {r[0]: r[1] for r in rows}

    def _get_loaded_tm_players(self) -> dict[int, int]:
        """Return {tm_player_id: db_player_id} for loaded backbone players."""
        with self.engine.connect() as conn:
            rows = conn.execute(text("""
                    SELECT player_id, source_player_id
                    FROM recruitment.player_source_mapping
                    WHERE source_system = 'transfermarkt'
                    """)).fetchall()
        return {int(r[1]): r[0] for r in rows if r[1].isdigit()}

    def load_player_season_stats(self) -> dict[str, int]:
        """Load player_season_stats and player_season_gk_stats."""
        stats_path = self.raw_dir / "top5" / "data" / "master" / "player_seasons.csv"
        if not stats_path.exists():
            raise FileNotFoundError(f"Stats file not found: {stats_path}")

        started_at = datetime.datetime.now(datetime.UTC)
        logger.info("Loading player stats from %s...", stats_path)

        accepted_map = self._get_accepted_mappings()
        club_league_map = self._get_club_league_map()
        player_pos_map = self._get_player_position_map()

        df = pd.read_csv(stats_path, low_memory=False)

        outfield_rows: list[dict] = []
        gk_rows: list[dict] = []
        rejected_count = 0

        for _, row in df.iterrows():
            raw_name = str(row["player"]).strip()
            from src.data.normalizer import normalize_name

            norm_name = normalize_name(raw_name)
            raw_club = str(row["team"]).strip()
            season = str(row["season_label"]).strip().replace("/", "-")
            born = int(row["born"]) if pd.notna(row["born"]) else None
            age = float(row["age"]) if pd.notna(row["age"]) else None

            sid = generate_source_player_id(norm_name, raw_club, born, age)
            player_id = accepted_map.get((sid, season))

            if player_id is None:
                rejected_count += 1
                continue

            alias = self.resolver.resolve(raw_club, source_system="top5_merged")
            if not alias or not alias.source_club_id_tm:
                rejected_count += 1
                continue

            club_id = int(alias.source_club_id_tm)
            league_id = club_league_map.get(club_id)
            if league_id is None:
                rejected_count += 1
                continue

            pos_raw = str(row["pos"]).strip() if pd.notna(row["pos"]) else ""
            primary_pos = player_pos_map.get(player_id, "")

            is_gk = (pos_raw == "GK") or (primary_pos == "GK")

            if is_gk:
                # Goalkeeper stats: prefer FBref stint minutes/appearances over season-total ss_*
                mp = _val_int(row.get("playing_time_mp")) or _val_int(row.get("ss_appearances"))
                mins = _val_int(row.get("playing_time_min")) or _val_int(
                    row.get("ss_minutesPlayed")
                )
                gc = _val_int(row.get("ss_goalsConceded"))
                saves = _val_int(row.get("ss_saves"))
                save_pct = None
                if saves is not None and gc is not None and (saves + gc) > 0:
                    save_pct = round((saves / (saves + gc)) * 100.0, 2)
                cs = _val_int(row.get("ss_cleanSheet"))
                psxg_ga = _val_float(row.get("ss_goalsPrevented"), 3)
                pass_pct = _val_float(row.get("ss_accuratePassesPercentage"), 2)
                long_pass_pct = _val_float(row.get("ss_accurateLongBallsPercentage"), 2)
                swp_per90 = None
                swp_raw = _val_float(row.get("ss_successfulRunsOut"))
                if swp_raw is not None and mins is not None and mins > 0:
                    swp_per90 = round((swp_raw / mins) * 90.0, 2)

                gk_rows.append(
                    {
                        "player_id": player_id,
                        "club_id": club_id,
                        "league_id": league_id,
                        "season": season,
                        "matches_played": mp,
                        "minutes_played": mins,
                        "goals_conceded": gc,
                        "saves": saves,
                        "save_pct": save_pct,
                        "clean_sheets": cs,
                        "psxg": None,
                        "psxg_minus_ga": psxg_ga,
                        "gk_pass_completion_pct": pass_pct,
                        "gk_long_pass_pct": long_pass_pct,
                        "sweeper_actions_per90": swp_per90,
                    }
                )
            else:
                # Outfield stats: prefer FBref stint minutes/starts/appearances over season-total ss_*
                mp = _val_int(row.get("playing_time_mp")) or _val_int(row.get("ss_appearances"))
                ms = _val_int(row.get("playing_time_starts")) or _val_int(
                    row.get("ss_matchesStarted")
                )
                mins = _val_int(row.get("playing_time_min")) or _val_int(
                    row.get("ss_minutesPlayed")
                )
                nineties = (
                    round(mins / 90.0, 2)
                    if mins is not None
                    else _val_float(row.get("nineties"), 2)
                )

                goals = _val_int(row.get("fb_gls")) or _val_int(row.get("ss_goals")) or 0
                assists = _val_int(row.get("fb_ast")) or _val_int(row.get("ss_assists")) or 0
                np_goals = _val_int(row.get("us_np_goals")) or 0
                pen_goals = _val_int(row.get("ss_penaltyGoals")) or 0

                xg = _val_float(row.get("us_xg"), 3) or _val_float(row.get("ss_expectedGoals"), 3)
                npxg = _val_float(row.get("us_np_xg"), 3)
                xa = _val_float(row.get("us_xa"), 3) or _val_float(row.get("ss_expectedAssists"), 3)
                xg_chain = _val_float(row.get("us_xg_chain"), 3)
                xg_buildup = _val_float(row.get("us_xg_buildup"), 3)

                sh = _val_int(row.get("fb_sh")) or _val_int(row.get("us_shots"))
                sot = _val_int(row.get("fb_sot")) or _val_int(row.get("ss_shotsOnTarget"))

                kp = _val_int(row.get("us_key_passes")) or _val_int(row.get("ss_keyPasses"))
                p_comp = _val_int(row.get("ss_accuratePasses"))
                p_att = _val_int(row.get("ss_totalPasses"))
                p_final3 = _val_int(row.get("ss_accurateFinalThirdPasses"))

                cr_att = _val_int(row.get("ss_totalCross"))
                cr_comp = _val_int(row.get("ss_accurateCrosses"))

                dr_att = _val_int(row.get("ss_totalContest"))
                dr_comp = _val_int(row.get("ss_successfulDribbles"))
                disp = _val_int(row.get("ss_dispossessed"))

                tackles = _val_int(row.get("ss_tackles"))
                tackles_won = _val_int(row.get("ss_tacklesWon"))
                interceptions = _val_int(row.get("ss_interceptions"))
                clearances = _val_int(row.get("ss_clearances"))
                blocks = _val_int(row.get("ss_blockedShots")) or _val_int(
                    row.get("ss_outfielderBlocks")
                )

                ad_won = _val_int(row.get("ss_aerialDuelsWon"))
                ad_lost = _val_int(row.get("ss_aerialLost"))
                ad_total = (
                    (ad_won + ad_lost) if (ad_won is not None and ad_lost is not None) else None
                )

                ball_rec = _val_int(row.get("ss_ballRecovery"))
                err_shot = _val_int(row.get("ss_errorLeadToShot"))

                fouls_c = _val_int(row.get("ss_fouls")) or 0
                fouls_w = _val_int(row.get("ss_wasFouled")) or 0
                yc = _val_int(row.get("fb_crdy")) or _val_int(row.get("ss_yellowCards")) or 0
                rc = _val_int(row.get("fb_crdr")) or _val_int(row.get("ss_redCards")) or 0

                touches = _val_int(row.get("ss_touches"))
                speed = _val_float(row.get("ss_topSpeed"), 2)
                dist = _val_float(row.get("ss_kilometersCovered"), 2)
                sprints = _val_int(row.get("ss_numberOfSprints"))

                outfield_rows.append(
                    {
                        "player_id": player_id,
                        "club_id": club_id,
                        "league_id": league_id,
                        "season": season,
                        "matches_played": mp,
                        "matches_started": ms,
                        "minutes_played": mins,
                        "nineties": nineties,
                        "goals": goals,
                        "assists": assists,
                        "non_penalty_goals": np_goals,
                        "penalty_goals": pen_goals,
                        "xg": xg,
                        "npxg": npxg,
                        "xa": xa,
                        "xg_chain": xg_chain,
                        "xg_buildup": xg_buildup,
                        "shots_total": sh,
                        "shots_on_target": sot,
                        "key_passes": kp,
                        "passes_completed": p_comp,
                        "passes_attempted": p_att,
                        "progressive_passes": None,
                        "progressive_carries": None,
                        "passes_final_third": p_final3,
                        "crosses_attempted": cr_att,
                        "crosses_completed": cr_comp,
                        "dribbles_attempted": dr_att,
                        "dribbles_completed": dr_comp,
                        "dispossessed": disp,
                        "tackles": tackles,
                        "tackles_won": tackles_won,
                        "interceptions": interceptions,
                        "clearances": clearances,
                        "blocks": blocks,
                        "aerial_duels_won": ad_won,
                        "aerial_duels_total": ad_total,
                        "ball_recoveries": ball_rec,
                        "errors_leading_to_shot": err_shot,
                        "fouls_committed": fouls_c,
                        "fouls_won": fouls_w,
                        "yellow_cards": yc,
                        "red_cards": rc,
                        "touches": touches,
                        "touches_att_third": None,
                        "touches_def_third": None,
                        "touches_box": None,
                        "top_speed_kmh": speed,
                        "distance_covered_km": dist,
                        "sprints": sprints,
                        "source_system": "top5_merged",
                        "position_in_season": None,
                    }
                )

        # Batch insert into Postgres
        logger.info(
            "Persisting %d outfield rows and %d goalkeeper rows...",
            len(outfield_rows),
            len(gk_rows),
        )

        with self.engine.begin() as conn:
            # Outfield stats bulk
            stmt_outfield = text("""
                INSERT INTO recruitment.player_season_stats
                    (player_id, club_id, league_id, season,
                     matches_played, matches_started, minutes_played, nineties,
                     goals, assists, non_penalty_goals, penalty_goals,
                     xg, npxg, xa, xg_chain, xg_buildup,
                     shots_total, shots_on_target, key_passes,
                     passes_completed, passes_attempted,
                     progressive_passes, progressive_carries,
                     passes_final_third, crosses_attempted, crosses_completed,
                     dribbles_attempted, dribbles_completed, dispossessed,
                     tackles, tackles_won, interceptions, clearances, blocks,
                     aerial_duels_won, aerial_duels_total, ball_recoveries,
                     errors_leading_to_shot, fouls_committed, fouls_won,
                     yellow_cards, red_cards, touches,
                     touches_att_third, touches_def_third, touches_box,
                     top_speed_kmh, distance_covered_km, sprints,
                     source_system, position_in_season)
                VALUES
                    (:player_id, :club_id, :league_id, :season,
                     :matches_played, :matches_started, :minutes_played, :nineties,
                     :goals, :assists, :non_penalty_goals, :penalty_goals,
                     :xg, :npxg, :xa, :xg_chain, :xg_buildup,
                     :shots_total, :shots_on_target, :key_passes,
                     :passes_completed, :passes_attempted,
                     :progressive_passes, :progressive_carries,
                     :passes_final_third, :crosses_attempted, :crosses_completed,
                     :dribbles_attempted, :dribbles_completed, :dispossessed,
                     :tackles, :tackles_won, :interceptions, :clearances, :blocks,
                     :aerial_duels_won, :aerial_duels_total, :ball_recoveries,
                     :errors_leading_to_shot, :fouls_committed, :fouls_won,
                     :yellow_cards, :red_cards, :touches,
                     :touches_att_third, :touches_def_third, :touches_box,
                     :top_speed_kmh, :distance_covered_km, :sprints,
                     :source_system, :position_in_season)
                ON CONFLICT (player_id, season, club_id)
                DO UPDATE SET
                    matches_played = EXCLUDED.matches_played,
                    matches_started = EXCLUDED.matches_started,
                    minutes_played = EXCLUDED.minutes_played,
                    nineties = EXCLUDED.nineties,
                    goals = EXCLUDED.goals,
                    assists = EXCLUDED.assists,
                    non_penalty_goals = EXCLUDED.non_penalty_goals,
                    penalty_goals = EXCLUDED.penalty_goals,
                    xg = EXCLUDED.xg,
                    npxg = EXCLUDED.npxg,
                    xa = EXCLUDED.xa,
                    xg_chain = EXCLUDED.xg_chain,
                    xg_buildup = EXCLUDED.xg_buildup,
                    shots_total = EXCLUDED.shots_total,
                    shots_on_target = EXCLUDED.shots_on_target,
                    key_passes = EXCLUDED.key_passes,
                    passes_completed = EXCLUDED.passes_completed,
                    passes_attempted = EXCLUDED.passes_attempted,
                    passes_final_third = EXCLUDED.passes_final_third,
                    crosses_attempted = EXCLUDED.crosses_attempted,
                    crosses_completed = EXCLUDED.crosses_completed,
                    dribbles_attempted = EXCLUDED.dribbles_attempted,
                    dribbles_completed = EXCLUDED.dribbles_completed,
                    dispossessed = EXCLUDED.dispossessed,
                    tackles = EXCLUDED.tackles,
                    tackles_won = EXCLUDED.tackles_won,
                    interceptions = EXCLUDED.interceptions,
                    clearances = EXCLUDED.clearances,
                    blocks = EXCLUDED.blocks,
                    aerial_duels_won = EXCLUDED.aerial_duels_won,
                    aerial_duels_total = EXCLUDED.aerial_duels_total,
                    ball_recoveries = EXCLUDED.ball_recoveries,
                    errors_leading_to_shot = EXCLUDED.errors_leading_to_shot,
                    fouls_committed = EXCLUDED.fouls_committed,
                    fouls_won = EXCLUDED.fouls_won,
                    yellow_cards = EXCLUDED.yellow_cards,
                    red_cards = EXCLUDED.red_cards,
                    touches = EXCLUDED.touches,
                    top_speed_kmh = EXCLUDED.top_speed_kmh,
                    distance_covered_km = EXCLUDED.distance_covered_km,
                    sprints = EXCLUDED.sprints
                """)
            for i in range(0, len(outfield_rows), 1000):
                chunk = outfield_rows[i : i + 1000]
                conn.execute(stmt_outfield, chunk)

            # GK stats bulk
            stmt_gk = text("""
                INSERT INTO recruitment.player_season_gk_stats
                    (player_id, club_id, league_id, season,
                     matches_played, minutes_played, goals_conceded,
                     saves, save_pct, clean_sheets,
                     psxg, psxg_minus_ga, gk_pass_completion_pct,
                     gk_long_pass_pct, sweeper_actions_per90)
                VALUES
                    (:player_id, :club_id, :league_id, :season,
                     :matches_played, :minutes_played, :goals_conceded,
                     :saves, :save_pct, :clean_sheets,
                     :psxg, :psxg_minus_ga, :gk_pass_completion_pct,
                     :gk_long_pass_pct, :sweeper_actions_per90)
                ON CONFLICT (player_id, season, club_id)
                DO UPDATE SET
                    matches_played = EXCLUDED.matches_played,
                    minutes_played = EXCLUDED.minutes_played,
                    goals_conceded = EXCLUDED.goals_conceded,
                    saves = EXCLUDED.saves,
                    save_pct = EXCLUDED.save_pct,
                    clean_sheets = EXCLUDED.clean_sheets,
                    psxg_minus_ga = EXCLUDED.psxg_minus_ga,
                    gk_pass_completion_pct = EXCLUDED.gk_pass_completion_pct,
                    gk_long_pass_pct = EXCLUDED.gk_long_pass_pct,
                    sweeper_actions_per90 = EXCLUDED.sweeper_actions_per90
                """)
            for i in range(0, len(gk_rows), 1000):
                chunk = gk_rows[i : i + 1000]
                conn.execute(stmt_gk, chunk)

        completed_at = datetime.datetime.now(datetime.UTC)
        total_ingested = len(outfield_rows) + len(gk_rows)

        # Log ingestion
        self._record_log(
            source_system="top5_merged",
            file_name="player_seasons.csv",
            file_path=stats_path,
            rows_ingested=total_ingested,
            rows_rejected=rejected_count,
            started_at=started_at,
            completed_at=completed_at,
            notes=f"Loaded {len(outfield_rows)} outfield and {len(gk_rows)} GK records.",
        )

        return {
            "outfield_loaded": len(outfield_rows),
            "gk_loaded": len(gk_rows),
            "rejected": rejected_count,
        }

    def load_market_valuations(self, min_date: str = "2023-01-01") -> int:
        """Load player valuations from Transfermarkt from min_date onwards."""
        val_path = self.raw_dir / "transfermarkt" / "player_valuations.csv"
        if not val_path.exists():
            raise FileNotFoundError(f"Valuations file not found: {val_path}")

        started_at = datetime.datetime.now(datetime.UTC)
        logger.info("Loading valuations from %s (min_date=%s)...", val_path, min_date)

        tm_players = self._get_loaded_tm_players()
        min_dt = pd.Timestamp(min_date)

        df = pd.read_csv(
            val_path,
            usecols=["player_id", "date", "market_value_in_eur"],
            parse_dates=["date"],
        )

        df = df[df["player_id"].isin(tm_players.keys()) & (df["date"] >= min_dt)].copy()
        df = df[df["market_value_in_eur"].notna() & (df["market_value_in_eur"] >= 0)]

        rows_to_insert: list[dict] = []
        for _, row in df.iterrows():
            tm_pid = int(row["player_id"])
            db_pid = tm_players[tm_pid]
            val_date = row["date"].date()
            val_eur = float(row["market_value_in_eur"])
            rows_to_insert.append(
                {
                    "player_id": db_pid,
                    "val_date": val_date,
                    "val_eur": val_eur,
                }
            )

        logger.info("Persisting %d market valuation records...", len(rows_to_insert))

        stmt_val = text("""
            INSERT INTO recruitment.player_valuations_market
                (player_id, valuation_date, market_value_eur, source)
            VALUES
                (:player_id, :val_date, :val_eur, 'transfermarkt')
            ON CONFLICT (player_id, valuation_date, source)
            DO NOTHING
            """)

        with self.engine.begin() as conn:
            for i in range(0, len(rows_to_insert), 1000):
                chunk = rows_to_insert[i : i + 1000]
                conn.execute(stmt_val, chunk)

        completed_at = datetime.datetime.now(datetime.UTC)
        self._record_log(
            source_system="transfermarkt",
            file_name="player_valuations.csv",
            file_path=val_path,
            rows_ingested=len(rows_to_insert),
            rows_rejected=0,
            started_at=started_at,
            completed_at=completed_at,
            notes=f"Filtered >= {min_date} for {len(tm_players)} loaded players.",
        )

        return len(rows_to_insert)

    def load_transfers(self) -> int:
        """Load player transfers from Transfermarkt."""
        transfers_path = self.raw_dir / "transfermarkt" / "transfers.csv"
        if not transfers_path.exists():
            raise FileNotFoundError(f"Transfers file not found: {transfers_path}")

        started_at = datetime.datetime.now(datetime.UTC)
        logger.info("Loading transfers from %s...", transfers_path)

        tm_players = self._get_loaded_tm_players()
        seeded_clubs = set(self._get_club_league_map().keys())

        df = pd.read_csv(
            transfers_path,
            usecols=[
                "player_id",
                "transfer_date",
                "transfer_season",
                "from_club_id",
                "to_club_id",
                "from_club_name",
                "to_club_name",
                "transfer_fee",
                "market_value_in_eur",
            ],
            parse_dates=["transfer_date"],
        )

        df = df[df["player_id"].isin(tm_players.keys())].copy()

        def clean_season(s: Any) -> str | None:
            if pd.isna(s):
                return None
            s_str = str(s).strip()
            if "/" in s_str:
                parts = s_str.split("/")
                if len(parts) == 2 and len(parts[0]) == 2:
                    y1 = 2000 + int(parts[0]) if int(parts[0]) < 50 else 1900 + int(parts[0])
                    return f"{y1}-{parts[1]}"
            return None

        df["clean_season"] = df["transfer_season"].apply(clean_season)

        def infer_type(fee: Any) -> str:
            if pd.isna(fee):
                return "unknown"
            f = float(fee)
            if f == 0.0:
                return "free"
            if f > 0.0:
                return "permanent"
            return "unknown"

        df["transfer_type"] = df["transfer_fee"].apply(infer_type)

        rows_to_insert: list[dict] = []
        for _, row in df.iterrows():
            tm_pid = int(row["player_id"])
            db_pid = tm_players[tm_pid]

            t_date = row["transfer_date"].date() if pd.notna(row["transfer_date"]) else None
            season = row["clean_season"]
            fee = float(row["transfer_fee"]) if pd.notna(row["transfer_fee"]) else None
            mv = float(row["market_value_in_eur"]) if pd.notna(row["market_value_in_eur"]) else None
            ttype = row["transfer_type"]

            from_tm_id = str(int(row["from_club_id"])) if pd.notna(row["from_club_id"]) else None
            to_tm_id = str(int(row["to_club_id"])) if pd.notna(row["to_club_id"]) else None

            from_raw = str(row["from_club_name"]) if pd.notna(row["from_club_name"]) else None
            to_raw = str(row["to_club_name"]) if pd.notna(row["to_club_name"]) else None

            from_cid = int(from_tm_id) if (from_tm_id and int(from_tm_id) in seeded_clubs) else None
            to_cid = int(to_tm_id) if (to_tm_id and int(to_tm_id) in seeded_clubs) else None

            rows_to_insert.append(
                {
                    "player_id": db_pid,
                    "from_club_id": from_cid,
                    "to_club_id": to_cid,
                    "transfer_date": t_date,
                    "season": season,
                    "transfer_fee_eur": fee,
                    "mv_transfer_eur": mv,
                    "transfer_type": ttype,
                    "from_tm_id": from_tm_id,
                    "to_tm_id": to_tm_id,
                    "from_raw": from_raw,
                    "to_raw": to_raw,
                }
            )

        logger.info("Persisting %d transfer records...", len(rows_to_insert))

        stmt_transfer = text("""
            INSERT INTO recruitment.transfers
                (player_id, from_club_id, to_club_id,
                 transfer_date, season, transfer_fee_eur,
                 market_value_at_transfer_eur, transfer_type,
                 from_club_tm_id, to_club_tm_id,
                 from_club_name_raw, to_club_name_raw)
            VALUES
                (:player_id, :from_club_id, :to_club_id,
                 :transfer_date, :season, :transfer_fee_eur,
                 :mv_transfer_eur, :transfer_type,
                 :from_tm_id, :to_tm_id,
                 :from_raw, :to_raw)
            ON CONFLICT (player_id, COALESCE(transfer_date, DATE '0001-01-01'),
                         COALESCE(from_club_tm_id, ''), COALESCE(to_club_tm_id, ''))
            DO NOTHING
            """)

        with self.engine.begin() as conn:
            for i in range(0, len(rows_to_insert), 1000):
                chunk = rows_to_insert[i : i + 1000]
                conn.execute(stmt_transfer, chunk)

        completed_at = datetime.datetime.now(datetime.UTC)
        self._record_log(
            source_system="transfermarkt",
            file_name="transfers.csv",
            file_path=transfers_path,
            rows_ingested=len(rows_to_insert),
            rows_rejected=0,
            started_at=started_at,
            completed_at=completed_at,
            notes=f"Loaded {len(rows_to_insert)} transfers for loaded players.",
        )

        return len(rows_to_insert)

    def _record_log(
        self,
        source_system: str,
        file_name: str,
        file_path: Path,
        rows_ingested: int,
        rows_rejected: int,
        started_at: datetime.datetime,
        completed_at: datetime.datetime,
        notes: str,
    ) -> None:
        """Insert a row into recruitment.data_ingestion_log."""
        sha256 = _compute_sha256(file_path)
        with self.engine.begin() as conn:
            conn.execute(
                text("""
                    INSERT INTO recruitment.data_ingestion_log
                        (source_system, file_name, file_sha256,
                         rows_ingested, rows_rejected,
                         ingestion_started_at, ingestion_completed_at,
                         status, notes)
                    VALUES
                        (:src, :fname, :sha,
                         :ingested, :rejected,
                         :started, :completed,
                         'success', :notes)
                    """),
                {
                    "src": source_system,
                    "fname": file_name,
                    "sha": sha256,
                    "ingested": rows_ingested,
                    "rejected": rows_rejected,
                    "started": started_at,
                    "completed": completed_at,
                    "notes": notes,
                },
            )
