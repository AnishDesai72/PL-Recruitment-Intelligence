"""
src/data/stats_loader.py
========================
Loads and standardises player season statistics from the top-5 merged dataset.

Reads `data/raw/top5/data/master/player_seasons.csv`, normalises player names,
resolves raw club names to canonical Transfermarkt club IDs, and produces
deterministic unique keys per stats row for cross-source matching.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.data.aliases import ClubAliasResolver
from src.data.normalizer import normalize_name

logger = logging.getLogger(__name__)

_DEFAULT_STATS_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "data"
    / "raw"
    / "top5"
    / "data"
    / "master"
    / "player_seasons.csv"
)


@dataclass(frozen=True)
class StatsPlayerRow:
    """Standardised representation of a row from player_seasons.csv."""

    source_player_id: str
    source_name_raw: str
    source_name_norm: str
    source_club_raw: str
    source_league_raw: str
    season: str
    db_club_id: int | None
    age: float | None
    born: int | None
    pos_raw: str | None
    minutes_played: int
    goals: int
    assists: int


def generate_source_player_id(
    norm_name: str, raw_club: str, born: int | None, age: float | None
) -> str:
    """Generate a deterministic, unique source_player_id for a top-5 stats row.

    Uses SHA-256 of normalized name, raw club, and birth year (or age fallback).
    """
    club_part = raw_club.strip().lower()
    age_part = str(born) if born is not None else (str(int(age)) if age is not None else "na")
    raw_key = f"{norm_name}:{club_part}:{age_part}"
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16]
    return f"top5_{digest}"


def load_stats_rows(
    csv_path: str | Path | None = None,
    alias_resolver: ClubAliasResolver | None = None,
) -> list[StatsPlayerRow]:
    """Load and standardise all player rows from player_seasons.csv.

    Parameters
    ----------
    csv_path:
        Path to `player_seasons.csv`. Defaults to project master file.
    alias_resolver:
        Optional `ClubAliasResolver`. If None, a new instance is created.

    Returns
    -------
    list[StatsPlayerRow]
        List of standardised stats rows ready for the matching engine.
    """
    path = Path(csv_path) if csv_path else _DEFAULT_STATS_PATH
    if not path.exists():
        raise FileNotFoundError(f"Stats file not found: {path}")

    if alias_resolver is None:
        alias_resolver = ClubAliasResolver()

    logger.info("Loading stats from %s", path)
    df = pd.read_csv(
        path,
        usecols=[
            "player",
            "team",
            "league",
            "season_label",
            "age",
            "born",
            "pos",
            "playing_time_min",
            "ss_minutesPlayed",
            "fb_gls",
            "ss_goals",
            "fb_ast",
            "ss_assists",
        ],
        dtype={
            "player": "str",
            "team": "str",
            "league": "str",
            "season_label": "str",
            "age": "float64",
            "born": "float64",
            "pos": "str",
            "playing_time_min": "float64",
            "ss_minutesPlayed": "float64",
            "fb_gls": "float64",
            "ss_goals": "float64",
            "fb_ast": "float64",
            "ss_assists": "float64",
        },
    )

    rows: list[StatsPlayerRow] = []
    for _, item in df.iterrows():
        raw_name = str(item["player"]).strip()
        norm_name = normalize_name(raw_name)
        raw_club = str(item["team"]).strip()
        raw_league = str(item["league"]).strip() if pd.notna(item["league"]) else "Unknown"

        # Standardise season format: '2024/25' -> '2024-25'
        raw_season = str(item["season_label"]).strip()
        season = raw_season.replace("/", "-")

        born_val = int(item["born"]) if pd.notna(item["born"]) else None
        age_val = float(item["age"]) if pd.notna(item["age"]) else None

        # Resolve club
        alias = alias_resolver.resolve(raw_club, source_system="top5_merged")
        db_club_id = int(alias.source_club_id_tm) if alias else None

        # Minutes: prefer FBref club-stint minutes over season-total ss_minutesPlayed
        if pd.notna(item["playing_time_min"]):
            minutes = int(item["playing_time_min"])
        elif pd.notna(item["ss_minutesPlayed"]):
            minutes = int(item["ss_minutesPlayed"])
        else:
            minutes = 0

        # Goals
        if pd.notna(item["fb_gls"]):
            goals = int(item["fb_gls"])
        elif pd.notna(item["ss_goals"]):
            goals = int(item["ss_goals"])
        else:
            goals = 0

        # Assists
        if pd.notna(item["fb_ast"]):
            assists = int(item["fb_ast"])
        elif pd.notna(item["ss_assists"]):
            assists = int(item["ss_assists"])
        else:
            assists = 0

        source_id = generate_source_player_id(norm_name, raw_club, born_val, age_val)

        pos_val = str(item["pos"]).strip() if pd.notna(item["pos"]) else None

        rows.append(
            StatsPlayerRow(
                source_player_id=source_id,
                source_name_raw=raw_name,
                source_name_norm=norm_name,
                source_club_raw=raw_club,
                source_league_raw=raw_league,
                season=season,
                db_club_id=db_club_id,
                age=age_val,
                born=born_val,
                pos_raw=pos_val,
                minutes_played=minutes,
                goals=goals,
                assists=assists,
            )
        )

    logger.info("Loaded %d stats rows successfully.", len(rows))
    return rows
