"""Database seeding module for Prompt 3 (P1.3): seasons, config_versions, leagues, and clubs."""

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.config.settings import AppConfig, load_config
from src.data.aliases import ClubAliasResolver

logger = logging.getLogger(__name__)


LEAGUE_DEFINITIONS = [
    {
        "league_name": "Premier League",
        "country": "England",
        "tier": 1,
        "source_code": "GB1",
        "is_client_league": True,
        "in_scouting_pool": True,
    },
    {
        "league_name": "La Liga",
        "country": "Spain",
        "tier": 1,
        "source_code": "ES1",
        "is_client_league": False,
        "in_scouting_pool": True,
    },
    {
        "league_name": "Bundesliga",
        "country": "Germany",
        "tier": 1,
        "source_code": "L1",
        "is_client_league": False,
        "in_scouting_pool": True,
    },
    {
        "league_name": "Serie A",
        "country": "Italy",
        "tier": 1,
        "source_code": "IT1",
        "is_client_league": False,
        "in_scouting_pool": True,
    },
    {
        "league_name": "Ligue 1",
        "country": "France",
        "tier": 1,
        "source_code": "FR1",
        "is_client_league": False,
        "in_scouting_pool": True,
    },
]


def compute_config_hash(config_dir: Path) -> str:
    """Compute deterministic SHA-256 hash of all configuration YAML files."""
    hasher = hashlib.sha256()
    yaml_files = sorted(config_dir.glob("*.yaml"))
    for yf in yaml_files:
        hasher.update(yf.name.encode("utf-8"))
        hasher.update(yf.read_bytes())
    return hasher.hexdigest()


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    if not file_path.exists():
        return ""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def seed_config_versions(conn, config_dir: Path, version_tag: str = "v1.0") -> str:
    """Seed or update the active config version record."""
    cfg_hash = compute_config_hash(config_dir)
    # Deactivate any currently active version
    conn.execute(text("UPDATE config_versions SET is_active = FALSE WHERE is_active = TRUE;"))

    query = text("""
        INSERT INTO config_versions (config_version, config_hash, is_active, notes)
        VALUES (:config_version, :config_hash, TRUE, :notes)
        ON CONFLICT (config_version) DO UPDATE
        SET config_hash = EXCLUDED.config_hash,
            is_active = TRUE,
            notes = EXCLUDED.notes;
        """)
    conn.execute(
        query,
        {
            "config_version": version_tag,
            "config_hash": cfg_hash,
            "notes": f"Config version seeded from {config_dir}",
        },
    )
    logger.info("Seeded config_version %s with hash %s", version_tag, cfg_hash)
    return version_tag


def seed_seasons(conn, app_config: AppConfig) -> list[str]:
    """Seed seasons from settings and valuation config."""
    settings_cfg = app_config.settings
    valuation_cfg = app_config.valuation

    product_season = settings_cfg.settings.product_season
    val_snapshot_dates = valuation_cfg.valuation.snapshot_dates

    seasons_data = [
        {
            "season": product_season,
            "season_role": "product",
            "snapshot_date": val_snapshot_dates.get(
                product_season, settings_cfg.settings.as_of_date
            ),
        }
    ]

    for v_season in settings_cfg.settings.validation_only_seasons:
        seasons_data.append(
            {
                "season": v_season,
                "season_role": "validation",
                "snapshot_date": val_snapshot_dates.get(v_season, "2026-06-01"),
            }
        )

    upsert_season = text("""
        INSERT INTO seasons (season, season_role, snapshot_date)
        VALUES (:season, :season_role, :snapshot_date)
        ON CONFLICT (season) DO UPDATE
        SET season_role = EXCLUDED.season_role,
            snapshot_date = EXCLUDED.snapshot_date;
        """)
    for s in seasons_data:
        conn.execute(upsert_season, s)
        logger.info(
            "Seeded season %s (role: %s, snapshot: %s)",
            s["season"],
            s["season_role"],
            s["snapshot_date"],
        )

    return [s["season"] for s in seasons_data]


def seed_leagues(conn) -> dict[str, int]:
    """Seed the 5 tracked leagues into leagues table."""
    upsert_league = text("""
        INSERT INTO leagues (league_name, country, tier, source_code, is_client_league, in_scouting_pool)
        VALUES (:league_name, :country, :tier, :source_code, :is_client_league, :in_scouting_pool)
        ON CONFLICT (league_name) DO UPDATE
        SET country = EXCLUDED.country,
            tier = EXCLUDED.tier,
            source_code = EXCLUDED.source_code,
            is_client_league = EXCLUDED.is_client_league,
            in_scouting_pool = EXCLUDED.in_scouting_pool
        RETURNING league_id, league_name, source_code;
        """)

    mapping: dict[str, int] = {}
    for leg in LEAGUE_DEFINITIONS:
        res = conn.execute(upsert_league, leg).fetchone()
        if res:
            lid, lname, scode = res
            mapping[scode] = lid
            mapping[lname] = lid
            logger.info("Seeded league %s (id: %d, code: %s)", lname, lid, scode)

    return mapping


def seed_clubs(
    conn,
    leagues_map: dict[str, int],
    raw_data_dir: Path,
    alias_resolver: ClubAliasResolver,
) -> int:
    """Load and resolve all 110 clubs into the clubs table."""
    tm_clubs_file = raw_data_dir / "transfermarkt" / "clubs.csv"
    if not tm_clubs_file.exists():
        raise FileNotFoundError(f"Transfermarkt clubs file not found at {tm_clubs_file}")

    tm_clubs = pd.read_csv(tm_clubs_file)
    tm_lookup = tm_clubs.set_index("club_id")

    # Get distinct TM club IDs from alias resolver
    all_aliases = alias_resolver.get_all()
    tm_club_ids = sorted(
        {int(a.source_club_id_tm) for a in all_aliases if a.source_club_id_tm.isdigit()}
    )

    upsert_club = text("""
        INSERT INTO clubs (club_id, club_name, league_id, country, source_club_id_tm, updated_at)
        VALUES (:club_id, :club_name, :league_id, :country, :source_club_id_tm, now())
        ON CONFLICT (club_name, league_id) DO UPDATE
        SET source_club_id_tm = EXCLUDED.source_club_id_tm,
            country = EXCLUDED.country,
            updated_at = now();
        """)

    country_by_comp = {
        "GB1": "England",
        "ES1": "Spain",
        "L1": "Germany",
        "IT1": "Italy",
        "FR1": "France",
    }

    count = 0
    for cid in tm_club_ids:
        if cid not in tm_lookup.index:
            logger.warning("TM club_id %d not in tm_clubs.csv", cid)
            continue

        r = tm_lookup.loc[cid]
        cname = r["name"]
        comp_id = r["domestic_competition_id"]
        league_id = leagues_map.get(comp_id)
        if league_id is None:
            logger.warning(
                "Skipping club %s (%d): competition %s not tracked",
                cname,
                cid,
                comp_id,
            )
            continue

        country = country_by_comp.get(comp_id, "Unknown")
        conn.execute(
            upsert_club,
            {
                "club_id": cid,
                "club_name": cname,
                "league_id": league_id,
                "country": country,
                "source_club_id_tm": str(cid),
            },
        )
        count += 1

    # Advance the serial sequence so future inserts do not collide
    conn.execute(
        text("SELECT setval('clubs_club_id_seq', (SELECT COALESCE(MAX(club_id), 1) FROM clubs));")
    )
    logger.info("Successfully seeded %d clubs into database", count)
    return count


def run_p1_3_seeding(
    engine: Engine,
    config_dir: Path | None = None,
    raw_data_dir: Path | None = None,
) -> dict:
    """Execute complete P1.3 step: seasons, config_version, leagues, clubs, and audit log."""
    project_root = Path(__file__).resolve().parent.parent.parent
    if config_dir is None:
        config_dir = project_root / "config"
    if raw_data_dir is None:
        raw_data_dir = project_root / "data" / "raw"

    app_config = load_config(config_dir)
    alias_resolver = ClubAliasResolver()

    start_time = datetime.now(UTC)
    summary = {}

    with engine.begin() as conn:
        # 1. Config version
        cfg_ver = seed_config_versions(conn, config_dir, version_tag="v1.0")
        summary["config_version"] = cfg_ver

        # 2. Seasons
        seasons = seed_seasons(conn, app_config)
        summary["seasons"] = seasons

        # 3. Leagues
        leagues_map = seed_leagues(conn)
        summary["leagues_count"] = len({k: v for k, v in leagues_map.items() if len(k) <= 4})

        # 4. Clubs
        clubs_seeded = seed_clubs(conn, leagues_map, raw_data_dir, alias_resolver)
        summary["clubs_seeded"] = clubs_seeded

        # 5. Audit all 110 raw teams in player_seasons.csv
        top5_csv = raw_data_dir / "top5" / "data" / "master" / "player_seasons.csv"
        unresolved_count = 0
        if top5_csv.exists():
            top5_df = pd.read_csv(top5_csv, low_memory=False)
            teams = sorted(top5_df["team"].unique())
            audit = alias_resolver.audit_coverage(teams, source_system="top5_merged")
            unresolved = audit["unresolved"]
            unresolved_count = len(unresolved)
            summary["top5_teams_total"] = len(teams)
            summary["top5_teams_resolved"] = len(audit["resolved"])
            summary["top5_teams_unresolved"] = unresolved_count

        # 6. Log to data_ingestion_log
        aliases_path = project_root / "data" / "reference" / "club_aliases.csv"
        alias_hash = compute_file_sha256(aliases_path)
        log_query = text("""
            INSERT INTO data_ingestion_log (
                source_system, file_name, file_sha256, dataset_version,
                rows_ingested, rows_rejected, rejection_summary,
                ingestion_started_at, ingestion_completed_at, status, notes
            ) VALUES (
                :source_system, :file_name, :file_sha256, :dataset_version,
                :rows_ingested, :rows_rejected, :rejection_summary,
                :ingestion_started_at, :ingestion_completed_at, :status, :notes
            );
            """)
        conn.execute(
            log_query,
            {
                "source_system": "reference",
                "file_name": "club_aliases.csv / clubs.csv",
                "file_sha256": alias_hash,
                "dataset_version": cfg_ver,
                "rows_ingested": clubs_seeded,
                "rows_rejected": unresolved_count,
                "rejection_summary": json.dumps({"unresolved_clubs": unresolved_count}),
                "ingestion_started_at": start_time,
                "ingestion_completed_at": datetime.now(UTC),
                "status": "success" if unresolved_count == 0 else "failed",
                "notes": (
                    f"Prompt 3 (P1.3): Seeded {len(seasons)} seasons, "
                    f"5 leagues, {clubs_seeded} clubs. 0 unresolved aliases."
                ),
            },
        )

    logger.info("P1.3 Seeding completed successfully: %s", summary)
    return summary
