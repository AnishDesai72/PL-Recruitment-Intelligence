"""
src/data/backbone.py
=====================
Prompt 4 — Player Backbone & Squad Staging (Section 7.1, steps 3-4).

This module loads TM players that played for tracked clubs in 2024-25 or
2025-26 into the ``players`` and ``squad_membership`` tables, and writes
their Transfermarkt source-mapping into ``player_source_mapping``.

Pipeline overview
-----------------
1.  Discover which TM club_ids belong to seeded clubs (via ``clubs.source_club_id_tm``).
2.  Scan ``appearances.csv`` and ``player_valuations.csv`` to find the set of
    (tm_player_id, tm_club_id, season) triples that belong to tracked clubs.
3.  Determine the season for each appearances row by parsing the date column
    (Jul-Jun year boundary → season label).
4.  For each player in the tracked set, insert into ``players`` (idempotent via
    ON CONFLICT DO NOTHING on the TM source mapping index).
5.  Build ``squad_membership`` rows for 2024-25 and 2025-26.
6.  Set ``is_primary_club`` = True for the club with the most minutes per
    player per season (ties broken by club that appears later in the season
    = highest club_id among tied clubs as a deterministic proxy).

Idempotency
-----------
Run twice → same row counts.  Achieved via:
- ``players``: insert via ``player_source_mapping`` check; if mapping already
  exists, skip that player (ON CONFLICT on idx_mapping_source).
- ``squad_membership``: ON CONFLICT (player_id, season, club_id) DO UPDATE
  to refresh appearances/minutes if re-run with the same data.
- ``is_primary_club`` refresh: recalculated and written every run via a
  two-pass update (clear all, set winner).

Performance note
----------------
The TM datasets are large (appearances ≈ 1.9 M rows, valuations ≈ 656 k rows).
We use pandas for the initial groupby aggregations and push the result to
Postgres in bulk with ``execute_many`` / ``copy_from``-equivalent chunks.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import NamedTuple

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.data.normalizer import normalize_name
from src.data.position_mapper import PositionMapper

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SEASONS = ["2024-25", "2025-26"]

# Jul 1 of the first year → Jun 30 of the second year
# A match date in that window belongs to that season.
_SEASON_BOUNDARIES = {
    "2024-25": (pd.Timestamp("2024-07-01"), pd.Timestamp("2025-06-30")),
    "2025-26": (pd.Timestamp("2025-07-01"), pd.Timestamp("2026-06-30")),
}

_CHUNK = 500  # rows per INSERT chunk


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def load_players_backbone(engine: Engine, raw_data_dir: str | Path) -> dict:
    """Load TM player backbone and squad membership into the database.

    Parameters
    ----------
    engine:
        SQLAlchemy engine connected to ``recruitment_db``.
    raw_data_dir:
        Path to the ``data/raw/`` directory containing
        ``transfermarkt/players.csv``,
        ``transfermarkt/appearances.csv``, and
        ``transfermarkt/player_valuations.csv``.

    Returns
    -------
    dict
        Summary counts: players_inserted, mappings_inserted,
        squad_rows_2024_25, squad_rows_2025_26.
    """
    raw = Path(raw_data_dir)
    mapper = PositionMapper()

    logger.info("Step 1 — load tracked TM club IDs from DB")
    tracked_tm_ids = _get_tracked_tm_club_ids(engine)
    logger.info("  tracked TM club ids: %d", len(tracked_tm_ids))

    logger.info("Step 2 — scan appearances for tracked clubs")
    app_df = _load_appearances(raw, tracked_tm_ids)
    logger.info("  appearances rows: %d", len(app_df))

    logger.info("Step 3 — scan valuations for tracked clubs")
    val_df = _load_valuations(raw, tracked_tm_ids)
    logger.info("  valuation rows (player-club-season): %d", len(val_df))

    logger.info("Step 4 — determine universe of tracked players")
    tracked_player_ids = _tracked_player_ids(app_df, val_df)
    logger.info("  unique tracked player ids: %d", len(tracked_player_ids))

    logger.info("Step 5 — load TM players.csv for tracked players")
    players_df = _load_players_csv(raw, tracked_player_ids, mapper)
    logger.info("  players to insert: %d", len(players_df))

    logger.info("Step 6 — insert players + source mapping (idempotent)")
    player_id_map = _upsert_players(engine, players_df)
    logger.info("  player_id_map size: %d", len(player_id_map))

    logger.info("Step 7 — build squad_membership rows")
    squad_df = _build_squad_membership(app_df, val_df, player_id_map, engine)
    logger.info("  total squad rows: %d", len(squad_df))

    logger.info("Step 8 — upsert squad_membership")
    counts = _upsert_squad_membership(engine, squad_df)
    logger.info("  upserted: %s", counts)

    logger.info("Step 9 — set is_primary_club flags")
    _set_primary_club_flags(engine)

    # Count outcomes
    with engine.connect() as conn:
        n_players = conn.execute(text("SELECT COUNT(*) FROM recruitment.players")).scalar()
        n_mappings = conn.execute(
            text(
                "SELECT COUNT(*) FROM recruitment.player_source_mapping "
                "WHERE source_system = 'transfermarkt'"
            )
        ).scalar()
        n_2425 = conn.execute(
            text("SELECT COUNT(*) FROM recruitment.squad_membership " "WHERE season = '2024-25'")
        ).scalar()
        n_2526 = conn.execute(
            text("SELECT COUNT(*) FROM recruitment.squad_membership " "WHERE season = '2025-26'")
        ).scalar()

    summary = {
        "players_in_db": n_players,
        "tm_mappings_in_db": n_mappings,
        "squad_rows_2024_25": n_2425,
        "squad_rows_2025_26": n_2526,
    }
    logger.info("Done. Summary: %s", summary)
    return summary


# ---------------------------------------------------------------------------
# Step helpers
# ---------------------------------------------------------------------------


def _get_tracked_tm_club_ids(engine: Engine) -> dict[str, int]:
    """Return {tm_club_id_str: db_club_id} for all seeded clubs that have a TM id."""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT source_club_id_tm, club_id "
                "FROM recruitment.clubs "
                "WHERE source_club_id_tm IS NOT NULL"
            )
        ).fetchall()
    return {r[0]: r[1] for r in rows}


def _infer_season(date_series: pd.Series) -> pd.Series:
    """Map a Series of dates to season strings (2024-25 or 2025-26).

    Rows outside both windows are labelled NaN.
    """
    out = pd.Series(pd.NA, index=date_series.index, dtype="object")
    for season, (lo, hi) in _SEASON_BOUNDARIES.items():
        mask = (date_series >= lo) & (date_series <= hi)
        out.loc[mask] = season
    return out


def _load_appearances(raw: Path, tracked_tm_ids: dict[str, int]) -> pd.DataFrame:
    """Load appearances for tracked clubs, infer season, aggregate per player-club-season."""
    app_path = raw / "transfermarkt" / "appearances.csv"
    logger.info("  reading %s", app_path)

    # Read in chunks to handle 1.9M rows without blowing memory
    chunks = []
    for chunk in pd.read_csv(
        app_path,
        usecols=[
            "player_id",
            "player_club_id",
            "date",
            "minutes_played",
            "goals",
            "assists",
            "yellow_cards",
            "red_cards",
        ],
        dtype={
            "player_id": "Int64",
            "player_club_id": "Int64",
            "minutes_played": "Int64",
            "goals": "Int64",
            "assists": "Int64",
            "yellow_cards": "Int64",
            "red_cards": "Int64",
        },
        parse_dates=["date"],
        chunksize=100_000,
    ):
        # Filter to tracked clubs only
        chunk = chunk[chunk["player_club_id"].astype(str).isin(tracked_tm_ids)].copy()
        if not chunk.empty:
            chunks.append(chunk)

    if not chunks:
        logger.warning("No appearances found for tracked clubs!")
        return pd.DataFrame(
            columns=[
                "player_id",
                "player_club_id",
                "season",
                "appearances",
                "minutes_played",
            ]
        )

    df = pd.concat(chunks, ignore_index=True)
    df["season"] = _infer_season(df["date"])
    df = df[df["season"].notna() & df["season"].isin(_SEASONS)]

    # Aggregate: count appearances, sum minutes per (player, club, season)
    agg = (
        df.groupby(["player_id", "player_club_id", "season"], dropna=True)
        .agg(
            appearances=("player_id", "count"),
            minutes_played=("minutes_played", "sum"),
        )
        .reset_index()
    )
    agg["player_id"] = agg["player_id"].astype(int)
    agg["player_club_id"] = agg["player_club_id"].astype(int)
    agg["minutes_played"] = agg["minutes_played"].fillna(0).astype(int)
    agg["source"] = "appearances"
    return agg


def _load_valuations(raw: Path, tracked_tm_ids: dict[str, int]) -> pd.DataFrame:
    """Load valuation records for tracked clubs, snap to nearest season."""
    val_path = raw / "transfermarkt" / "player_valuations.csv"
    logger.info("  reading %s", val_path)

    df = pd.read_csv(
        val_path,
        usecols=["player_id", "date", "current_club_id"],
        dtype={"player_id": "Int64", "current_club_id": "Int64"},
        parse_dates=["date"],
    )

    df = df[df["current_club_id"].astype(str).isin(tracked_tm_ids)].copy()
    df["season"] = _infer_season(df["date"])
    df = df[df["season"].notna() & df["season"].isin(_SEASONS)]

    # Deduplicate: one row per (player, club, season)
    agg = (
        df.groupby(["player_id", "current_club_id", "season"], dropna=True)
        .size()
        .reset_index(name="val_count")
    )
    agg = agg.rename(columns={"current_club_id": "player_club_id"})
    agg["player_id"] = agg["player_id"].astype(int)
    agg["player_club_id"] = agg["player_club_id"].astype(int)
    agg["source"] = "valuation_record"
    return agg


def _tracked_player_ids(app_df: pd.DataFrame, val_df: pd.DataFrame) -> set[int]:
    """Union of player IDs from appearances and valuations."""
    ids: set[int] = set()
    if not app_df.empty:
        ids.update(app_df["player_id"].unique().tolist())
    if not val_df.empty:
        ids.update(val_df["player_id"].unique().tolist())
    return ids


def _load_players_csv(raw: Path, tracked_ids: set[int], mapper: PositionMapper) -> pd.DataFrame:
    """Load TM players.csv rows for tracked_ids, map positions, normalise names."""
    players_path = raw / "transfermarkt" / "players.csv"
    logger.info("  reading %s", players_path)

    df = pd.read_csv(
        players_path,
        usecols=[
            "player_id",
            "name",
            "first_name",
            "last_name",
            "date_of_birth",
            "country_of_citizenship",
            "sub_position",
            "position",
            "foot",
            "height_in_cm",
        ],
        dtype={"player_id": "Int64"},
        parse_dates=["date_of_birth"],
    )

    df = df[df["player_id"].isin(tracked_ids)].copy()
    df["player_id"] = df["player_id"].astype(int)

    # Map primary position from sub_position
    df["primary_position"] = df["sub_position"].map(mapper.map)

    # Map secondary position: use `position` column (the broader TM position)
    # if it differs from the mapped sub_position result
    df["secondary_position"] = df["position"].map(mapper.map)
    # Set secondary to None when it equals primary (no extra info)
    same_mask = df["secondary_position"] == df["primary_position"]
    df.loc[same_mask, "secondary_position"] = None

    # Drop rows with no primary position mapping (e.g. Goalkeeper sub_position=null)
    missing_pos = df["primary_position"].isna()
    if missing_pos.any():
        logger.warning(
            "  %d players have unmapped sub_position — excluded: %s",
            missing_pos.sum(),
            df.loc[missing_pos, "sub_position"].value_counts().to_dict(),
        )
        df = df[~missing_pos].copy()

    # Normalise name
    df["name_normalized"] = df["name"].apply(normalize_name)

    # Clean foot column to match schema CHECK constraint
    foot_map = {"right": "right", "left": "left", "both": "both"}
    df["preferred_foot"] = df["foot"].str.lower().map(foot_map)

    # height: cast to nullable int
    df["height_cm"] = pd.to_numeric(df["height_in_cm"], errors="coerce")

    # date_of_birth: NaT → None for SQL
    df["date_of_birth"] = df["date_of_birth"].where(df["date_of_birth"].notna(), None)

    return df[
        [
            "player_id",
            "name",
            "name_normalized",
            "date_of_birth",
            "country_of_citizenship",
            "primary_position",
            "secondary_position",
            "preferred_foot",
            "height_cm",
        ]
    ]


# ---------------------------------------------------------------------------
# DB upserts
# ---------------------------------------------------------------------------


class _PlayerRow(NamedTuple):
    full_name: str
    name_normalized: str
    date_of_birth: object  # date | None
    nationality: str | None
    primary_position: str
    secondary_position: str | None
    preferred_foot: str | None
    height_cm: int | None


def _upsert_players(engine: Engine, players_df: pd.DataFrame) -> dict[int, int]:
    """Insert players + TM source mapping.  Returns {tm_player_id: db_player_id}."""
    id_map: dict[int, int] = {}

    with engine.begin() as conn:
        for _, row in players_df.iterrows():
            tm_id = int(row["player_id"])
            source_id_str = str(tm_id)

            # Check if TM mapping already exists
            existing = conn.execute(
                text(
                    "SELECT player_id FROM recruitment.player_source_mapping "
                    "WHERE source_system = 'transfermarkt' "
                    "AND source_player_id = :sid "
                    "AND COALESCE(source_season, '') = ''"
                ),
                {"sid": source_id_str},
            ).scalar()

            if existing is not None:
                id_map[tm_id] = existing
                continue

            # Insert player
            dob = row["date_of_birth"]
            if dob is not None and pd.isna(dob):
                dob = None
            elif dob is not None:
                dob = dob.date() if hasattr(dob, "date") else dob

            height = row["height_cm"]
            if height is not None and pd.isna(height):
                height = None
            else:
                height = int(height) if height is not None else None

            foot = row["preferred_foot"] if pd.notna(row["preferred_foot"]) else None
            nationality = (
                row["country_of_citizenship"] if pd.notna(row["country_of_citizenship"]) else None
            )
            sec_pos = (
                row["secondary_position"]
                if pd.notna(row.get("secondary_position")) and row["secondary_position"]
                else None
            )

            db_player_id = conn.execute(
                text("""
                    INSERT INTO recruitment.players
                        (full_name, name_normalized, date_of_birth, nationality,
                         primary_position, secondary_position,
                         preferred_foot, height_cm)
                    VALUES
                        (:full_name, :name_normalized, :dob, :nationality,
                         :primary_position, :secondary_position,
                         :preferred_foot, :height_cm)
                    RETURNING player_id
                    """),
                {
                    "full_name": str(row["name"]),
                    "name_normalized": str(row["name_normalized"]),
                    "dob": dob,
                    "nationality": nationality,
                    "primary_position": row["primary_position"],
                    "secondary_position": sec_pos,
                    "preferred_foot": foot,
                    "height_cm": height,
                },
            ).scalar()

            # Insert TM source mapping
            conn.execute(
                text("""
                    INSERT INTO recruitment.player_source_mapping
                        (player_id, source_system, source_player_id,
                         source_name_raw, source_name_norm,
                         match_confidence, match_method, match_rule,
                         review_status)
                    VALUES
                        (:player_id, 'transfermarkt', :source_id,
                         :name_raw, :name_norm,
                         1.0, 'exact_name', 'A',
                         'auto_accepted')
                    ON CONFLICT (source_system, source_player_id,
                                 COALESCE(source_season, ''))
                    DO NOTHING
                    """),
                {
                    "player_id": db_player_id,
                    "source_id": source_id_str,
                    "name_raw": str(row["name"]),
                    "name_norm": str(row["name_normalized"]),
                },
            )

            id_map[tm_id] = db_player_id

    logger.info("  upsert_players done: %d in id_map", len(id_map))
    return id_map


def _build_squad_membership(
    app_df: pd.DataFrame,
    val_df: pd.DataFrame,
    player_id_map: dict[int, int],
    engine: Engine,
) -> pd.DataFrame:
    """Merge appearances + valuation records into a single squad_membership frame.

    Strategy (D009):
    - appearances rows are authoritative (source='appearances')
    - valuation-only rows fill gaps (source='valuation_record', appearances=0, minutes=0)
    - merge on (player_id, club_id, season); prefer appearances when both exist
    """
    # Map TM club_id → db club_id
    tracked_tm_ids = _get_tracked_tm_club_ids(engine)

    rows: list[dict] = []

    for season in _SEASONS:
        # --- Appearances rows ---
        s_app = app_df[app_df["season"] == season].copy() if not app_df.empty else pd.DataFrame()

        # --- Valuation rows ---
        s_val = val_df[val_df["season"] == season].copy() if not val_df.empty else pd.DataFrame()

        # Build a set of (player_id, club_id) already covered by appearances
        covered: set[tuple[int, int]] = set()
        for _, r in s_app.iterrows():
            tm_pid = int(r["player_id"])
            tm_cid = int(r["player_club_id"])
            db_pid = player_id_map.get(tm_pid)
            db_cid = tracked_tm_ids.get(str(tm_cid))
            if db_pid is None or db_cid is None:
                continue
            covered.add((tm_pid, tm_cid))
            rows.append(
                {
                    "player_id": db_pid,
                    "club_id": db_cid,
                    "season": season,
                    "appearances": int(r["appearances"]),
                    "minutes_played": int(r["minutes_played"]),
                    "membership_source": "appearances",
                }
            )

        # Valuation-only rows
        for _, r in s_val.iterrows():
            tm_pid = int(r["player_id"])
            tm_cid = int(r["player_club_id"])
            if (tm_pid, tm_cid) in covered:
                continue  # already from appearances
            db_pid = player_id_map.get(tm_pid)
            db_cid = tracked_tm_ids.get(str(tm_cid))
            if db_pid is None or db_cid is None:
                continue
            rows.append(
                {
                    "player_id": db_pid,
                    "club_id": db_cid,
                    "season": season,
                    "appearances": 0,
                    "minutes_played": 0,
                    "membership_source": "valuation_record",
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=[
                "player_id",
                "club_id",
                "season",
                "appearances",
                "minutes_played",
                "membership_source",
            ]
        )

    df = pd.DataFrame(rows)
    # Deduplicate: if the same (player, club, season) appears twice (shouldn't
    # happen given the covered-set logic, but be safe), keep appearances over
    # valuation_record and sum minutes.
    df = (
        df.sort_values(
            "membership_source",
            key=lambda s: s.map({"appearances": 0, "valuation_record": 1}),
        )
        .drop_duplicates(subset=["player_id", "club_id", "season"], keep="first")
        .reset_index(drop=True)
    )
    return df


def _upsert_squad_membership(engine: Engine, squad_df: pd.DataFrame) -> dict:
    """Upsert rows into squad_membership.  Returns row counts per season."""
    if squad_df.empty:
        return {"2024-25": 0, "2025-26": 0}

    counts: dict[str, int] = {}
    with engine.begin() as conn:
        for i in range(0, len(squad_df), _CHUNK):
            chunk = squad_df.iloc[i : i + _CHUNK]
            for _, row in chunk.iterrows():
                conn.execute(
                    text("""
                        INSERT INTO recruitment.squad_membership
                            (player_id, club_id, season,
                             appearances, minutes_played,
                             membership_source, is_primary_club)
                        VALUES
                            (:player_id, :club_id, :season,
                             :appearances, :minutes_played,
                             :membership_source, FALSE)
                        ON CONFLICT (player_id, season, club_id)
                        DO UPDATE SET
                            appearances = EXCLUDED.appearances,
                            minutes_played = EXCLUDED.minutes_played,
                            membership_source = EXCLUDED.membership_source
                        """),
                    {
                        "player_id": int(row["player_id"]),
                        "club_id": int(row["club_id"]),
                        "season": row["season"],
                        "appearances": int(row["appearances"]),
                        "minutes_played": int(row["minutes_played"]),
                        "membership_source": row["membership_source"],
                    },
                )

    with engine.connect() as conn:
        for season in _SEASONS:
            cnt = conn.execute(
                text("SELECT COUNT(*) FROM recruitment.squad_membership " "WHERE season = :s"),
                {"s": season},
            ).scalar()
            counts[season] = cnt

    return counts


def _set_primary_club_flags(engine: Engine) -> None:
    """Recompute is_primary_club for every player-season.

    Rules (D009):
    - Exactly one club per (player, season) gets is_primary_club = TRUE.
    - Winner = club with the most minutes_played.
    - Tie-break = highest club_id (deterministic proxy; higher id means later
      in the seeding run, which corresponds to a later club alphabetically
      within the league).
    """
    with engine.begin() as conn:
        # Clear all flags first
        conn.execute(text("UPDATE recruitment.squad_membership SET is_primary_club = FALSE"))

        # Set winner via window function
        conn.execute(text("""
                UPDATE recruitment.squad_membership sm
                SET is_primary_club = TRUE
                FROM (
                    SELECT membership_id
                    FROM (
                        SELECT
                            membership_id,
                            ROW_NUMBER() OVER (
                                PARTITION BY player_id, season
                                ORDER BY minutes_played DESC, club_id DESC
                            ) AS rn
                        FROM recruitment.squad_membership
                    ) ranked
                    WHERE rn = 1
                ) winners
                WHERE sm.membership_id = winners.membership_id
                """))
