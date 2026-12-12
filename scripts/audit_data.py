"""
Data audit script for Premier League Recruitment Intelligence Platform.
Analyzes m-mahadi/top5-football-dataset and dcaribou/transfermarkt-datasets.
Outputs audit metrics and data/raw/MANIFEST.json.
"""

import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
TOP5_DIR = RAW_DIR / "top5"
TM_DIR = RAW_DIR / "transfermarkt"
MANIFEST_FILE = RAW_DIR / "MANIFEST.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_manifest():
    print("Generating MANIFEST.json...")
    manifest = {
        "generated_at": datetime.now().isoformat(),
        "sources": {
            "m-mahadi/top5-football-dataset": {
                "url": "https://github.com/m-mahadi/top5-football-dataset",
                "files": {},
            },
            "dcaribou/transfermarkt-datasets": {
                "url": "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/transfermarkt-datasets.zip",
                "files": {},
            },
        },
    }

    # Top-5 master files
    master_dir = TOP5_DIR / "data" / "master"
    if master_dir.exists():
        for f in master_dir.glob("*.*"):
            manifest["sources"]["m-mahadi/top5-football-dataset"]["files"][f.name] = {
                "size_bytes": f.stat().st_size,
                "sha256": sha256_file(f),
            }

    # Transfermarkt files
    if TM_DIR.exists():
        for f in TM_DIR.glob("*.csv"):
            manifest["sources"]["dcaribou/transfermarkt-datasets"]["files"][f.name] = {
                "size_bytes": f.stat().st_size,
                "sha256": sha256_file(f),
            }

    with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Manifest written to {MANIFEST_FILE}")


def run_audit():
    print("Running data audit...")
    audit_results = {}

    # 1. Top 5 Dataset Audit
    p_seasons_path = TOP5_DIR / "data" / "master" / "player_seasons.csv"
    p_seasons_adj_path = TOP5_DIR / "data" / "master" / "player_seasons_adj.csv"

    print(f"Reading {p_seasons_path.name}...")
    df_ps = pd.read_csv(p_seasons_path, low_memory=False)
    audit_results["player_seasons_shape"] = df_ps.shape
    print(f"player_seasons.csv: {df_ps.shape[0]} rows x {df_ps.shape[1]} cols")

    if p_seasons_adj_path.exists():
        df_ps_adj = pd.read_csv(p_seasons_adj_path, low_memory=False, nrows=5)
        audit_results["player_seasons_adj_cols"] = df_ps_adj.shape[1]
        print(f"player_seasons_adj.csv cols: {df_ps_adj.shape[1]}")

    # Inspect columns and prefixes
    cols = list(df_ps.columns)
    prefixes = set()
    for c in cols:
        if "_" in c:
            prefixes.add(c.split("_")[0])
    audit_results["column_prefixes"] = list(prefixes)
    print("Column prefixes found:", sorted(prefixes))

    # Seasons in top-5
    season_col = [c for c in cols if "season" in c.lower()][0]
    audit_results["season_column"] = season_col
    audit_results["seasons_counts"] = df_ps[season_col].value_counts().to_dict()
    print("Seasons present:", audit_results["seasons_counts"])

    # Leagues in top-5
    league_col = [c for c in ["competition", "league", "comp"] if c in cols]
    if league_col:
        audit_results["leagues_counts"] = df_ps[league_col[0]].value_counts().to_dict()
        print("Leagues present:", audit_results["leagues_counts"])

    # Identity columns
    player_col = [c for c in ["player_name", "player", "name"] if c in cols][0]
    team_col = [c for c in ["team", "team_name", "club", "squad"] if c in cols][0]
    pos_col = [c for c in ["pos", "position", "sub_position"] if c in cols][0]
    print(f"Identity columns: player={player_col}, team={team_col}, pos={pos_col}")

    # Check uniqueness of (player, season)
    dup_mask = df_ps.duplicated(subset=[player_col, season_col], keep=False)
    multi_club_count = df_ps[dup_mask][player_col].nunique()
    audit_results["multi_club_players_count"] = multi_club_count
    print(f"Players with >1 club in a season: {multi_club_count}")

    # Outfield players with 450+ minutes (nineties >= 5.0)
    min_col = [c for c in ["minutes", "min", "nineties"] if c in cols]
    print(f"Minutes/nineties columns: {min_col}")

    # 2. At-risk columns audit
    at_risk_candidates = [
        # SCA/GCA
        "fb_sca_p90",
        "fb_gca_p90",
        "us_xa_p90",
        "us_key_passes_p90",
        # Touches
        "fb_touches_att_3rd_p90",
        "fb_touches_def_3rd_p90",
        "fb_touches_att_pen_p90",
        "fb_touches_p90",
        # Pressures
        "fb_pressures_p90",
        "fb_pressures",
        # Progression
        "fb_prgp_p90",
        "fb_prgc_p90",
        "fb_progressive_passes",
        "fb_progressive_carries",
        # Physical
        "ss_topSpeed",
        "ss_kilometersCovered",
        "ss_numberOfSprints",
    ]
    present_at_risk = [c for c in at_risk_candidates if c in cols]
    print(f"Present at-risk columns: {present_at_risk}")

    # Check null rates by season for 450+ minutes outfield
    if "nineties" in cols:
        mask_min = df_ps["nineties"] >= 5.0
    elif "minutes" in cols:
        mask_min = df_ps["minutes"] >= 450
    else:
        mask_min = pd.Series(True, index=df_ps.index)

    mask_outfield = ~df_ps[pos_col].astype(str).str.contains("GK", case=False, na=False)
    df_sample = df_ps[mask_min & mask_outfield]

    at_risk_audit = {}
    for c in present_at_risk:
        by_season = (
            df_sample.groupby(season_col)[c]
            .agg(null_pct=lambda s: s.isna().mean() * 100, mean_val=lambda s: s.mean())
            .to_dict(orient="index")
        )
        at_risk_audit[c] = by_season
    audit_results["at_risk_columns"] = at_risk_audit

    # 3. Transfermarkt Audit
    print("\nAuditing Transfermarkt tables...")
    df_players = pd.read_csv(TM_DIR / "players.csv", low_memory=False)
    df_clubs = pd.read_csv(TM_DIR / "clubs.csv", low_memory=False)
    df_comps = pd.read_csv(TM_DIR / "competitions.csv", low_memory=False)
    df_vals = pd.read_csv(TM_DIR / "player_valuations.csv", low_memory=False)
    df_apps = pd.read_csv(TM_DIR / "appearances.csv", low_memory=False)

    audit_results["tm_players_count"] = len(df_players)
    audit_results["tm_clubs_count"] = len(df_clubs)
    audit_results["tm_competitions"] = df_comps[
        ["competition_id", "name", "country_name", "sub_type"]
    ].to_dict(orient="records")

    print(f"TM Players: {len(df_players):,}")
    print(
        f"TM Valuations: {len(df_vals):,}, date range: {df_vals['date'].min()} to {df_vals['date'].max()}"
    )
    print(
        f"TM Appearances: {len(df_apps):,}, date range: {df_apps['date'].min()} to {df_apps['date'].max()}"
    )

    # PL Clubs and 2024-25 squad reconstruction
    pl_comp_id = "GB1"
    # Find clubs in GB1
    pl_clubs = df_clubs[df_clubs["domestic_competition_id"] == pl_comp_id]
    audit_results["pl_clubs_count"] = len(pl_clubs)
    print(f"PL Clubs in TM: {len(pl_clubs)}")

    # Appearances in 2024-25 for PL (competition_id == 'GB1' and date between 2024-08-01 and 2025-06-01)
    df_apps_pl_2425 = df_apps[
        (df_apps["competition_id"] == "GB1")
        & (df_apps["date"] >= "2024-08-01")
        & (df_apps["date"] <= "2025-06-01")
    ]
    squad_sizes_apps = df_apps_pl_2425.groupby("player_club_id")["player_id"].nunique().to_dict()
    # Map to club names
    club_name_map = dict(zip(df_clubs["club_id"], df_clubs["name"]))
    reconstructed_squads = {
        club_name_map.get(cid, f"Club_{cid}"): count for cid, count in squad_sizes_apps.items()
    }
    audit_results["pl_2425_reconstructed_squad_sizes"] = reconstructed_squads
    print(
        "Reconstructed PL 2024-25 squad sizes via appearances (first 5):",
        list(reconstructed_squads.items())[:5],
    )

    # Valuations coverage for 2024-25 snapshot (2025-06-01)
    # Check within 270 days: 2024-09-04 to 2025-06-01
    val_2425_sub = df_vals[(df_vals["date"] <= "2025-06-01") & (df_vals["date"] >= "2024-09-04")]
    val_players_2425 = set(val_2425_sub["player_id"])
    print(f"Distinct players with 2024-25 snapshot valuation: {len(val_players_2425):,}")

    # Position vocabularies
    audit_results["top5_positions"] = df_ps[pos_col].value_counts().to_dict()
    audit_results["tm_sub_positions"] = df_players["sub_position"].value_counts().to_dict()
    audit_results["tm_positions"] = df_players["position"].value_counts().to_dict()

    print("\nTop 5 positions:", audit_results["top5_positions"])
    print("TM sub_positions:", audit_results["tm_sub_positions"])

    # Output audit results to json
    with open(RAW_DIR / "audit_metrics.json", "w", encoding="utf-8") as f:
        json.dump(audit_results, f, indent=2, default=str)
    print("\nAudit metrics saved to data/raw/audit_metrics.json")


if __name__ == "__main__":
    generate_manifest()
    run_audit()
