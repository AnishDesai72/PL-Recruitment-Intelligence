"""
Deep data audit script to calculate all numbers required for docs/data_audit.md.
"""

import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
TOP5_DIR = RAW_DIR / "top5"
TM_DIR = RAW_DIR / "transfermarkt"

# Load datasets
print("Loading player_seasons.csv...")
df_ps = pd.read_csv(TOP5_DIR / "data" / "master" / "player_seasons.csv", low_memory=False)

print("Loading Transfermarkt tables...")
df_tm_players = pd.read_csv(TM_DIR / "players.csv", low_memory=False)
df_tm_clubs = pd.read_csv(TM_DIR / "clubs.csv", low_memory=False)
df_tm_comps = pd.read_csv(TM_DIR / "competitions.csv", low_memory=False)
df_tm_vals = pd.read_csv(TM_DIR / "player_valuations.csv", low_memory=False)
df_tm_apps = pd.read_csv(TM_DIR / "appearances.csv", low_memory=False)
df_tm_transfers = pd.read_csv(TM_DIR / "transfers.csv", low_memory=False)

report = {}

# 2a. Uniqueness of (player, season_label) and multi-club rows
report["total_rows"] = len(df_ps)
report["total_cols"] = len(df_ps.columns)
dup_rows = df_ps.duplicated(subset=["player", "season_label"], keep=False)
multi_club_players = df_ps[dup_rows]["player"].nunique()
multi_club_total_rows = dup_rows.sum()
report["multi_club_players_count"] = int(multi_club_players)
report["multi_club_rows_count"] = int(multi_club_total_rows)

# 2b & 2c. At-risk columns null rate and mean per-90 by season and league for 450+ minutes (nineties >= 5.0) outfield
mask_450 = df_ps["nineties"] >= 5.0
mask_outfield = ~df_ps["pos"].astype(str).str.contains("GK", case=False, na=False)
df_sample = df_ps[mask_450 & mask_outfield].copy()
report["sample_450_outfield_count"] = len(df_sample)
report["sample_by_season"] = df_sample["season_label"].value_counts().to_dict()

# SofaScore per-90 computation where needed
cols_to_check = [
    "ss_topSpeed",
    "ss_kilometersCovered",
    "ss_numberOfSprints",
    "ss_accurateFinalThirdPasses",
    "ss_ballRecovery",
    "ss_tacklesWon",
    "ss_aerialDuelsWon",
    "ss_clearances",
    "ss_successfulDribbles",
    "ss_interceptions",
    "us_xg",
    "us_xa",
    "us_key_passes",
]

at_risk_summary = {}
for col in cols_to_check:
    # compute null rate by season
    null_rate = (
        df_sample.groupby("season_label")[col].apply(lambda s: s.isna().mean() * 100).to_dict()
    )
    # compute mean per 90 (if counting stat, divide by nineties)
    if col.startswith("ss_") and col not in [
        "ss_topSpeed",
        "ss_kilometersCovered",
        "ss_numberOfSprints",
    ]:
        rate_series = df_sample[col] / df_sample["nineties"]
    else:
        rate_series = df_sample[col]

    mean_val = (
        df_sample.groupby("season_label")
        .apply(lambda g: (rate_series.loc[g.index]).mean())
        .to_dict()
    )
    at_risk_summary[col] = {"null_rate_pct": null_rate, "mean_value": mean_val}
report["at_risk_summary"] = at_risk_summary

# 2e. Transfermarkt Competitions, 2nd tiers, PL club squad sizes, valuations
report["competitions"] = df_tm_comps[
    ["competition_id", "name", "country_name", "sub_type"]
].to_dict(orient="records")
# Top 5 league IDs in TM
# Premier League: GB1, La Liga: ES1, Bundesliga: L1, Serie A: IT1, Ligue 1: FR1
top5_ids = ["GB1", "ES1", "L1", "IT1", "FR1"]
second_tiers = df_tm_comps[
    df_tm_comps["sub_type"].str.contains("second_tier", case=False, na=False)
]["competition_id"].tolist()
report["second_tiers_present"] = second_tiers

# PL 2024-25 clubs and squad sizes from domestic appearances
pl_apps_2425 = df_tm_apps[
    (df_tm_apps["competition_id"] == "GB1")
    & (df_tm_apps["date"] >= "2024-08-01")
    & (df_tm_apps["date"] <= "2025-06-01")
]
pl_clubs = df_tm_clubs[df_tm_clubs["domestic_competition_id"] == "GB1"]
club_name_map = dict(zip(df_tm_clubs["club_id"], df_tm_clubs["name"]))

squad_sizes = {}
for cid in pl_apps_2425["player_club_id"].unique():
    cname = club_name_map.get(cid, str(cid))
    count = pl_apps_2425[pl_apps_2425["player_club_id"] == cid]["player_id"].nunique()
    squad_sizes[cname] = int(count)
report["pl_squad_sizes_from_appearances"] = squad_sizes

# Share of 450+ minute player-seasons with valuation within 270 days of 2025-06-01
# Snapshot 1: 2025-06-01 -> window 2024-09-04 to 2025-06-01
val_2025 = df_tm_vals[(df_tm_vals["date"] <= "2025-06-01") & (df_tm_vals["date"] >= "2024-09-04")]
val_2026 = df_tm_vals[(df_tm_vals["date"] <= "2026-06-01") & (df_tm_vals["date"] >= "2025-09-05")]
report["players_with_val_2025"] = int(val_2025["player_id"].nunique())
report["players_with_val_2026"] = int(val_2026["player_id"].nunique())

# 2f. Position mapping vocabularies
report["top5_positions_raw"] = df_ps["pos"].value_counts().to_dict()
report["tm_sub_positions_raw"] = df_tm_players["sub_position"].value_counts().to_dict()


# 2h. 30 hard-to-match names
def normalize_name(name):
    if not isinstance(name, str):
        return ""
    n = unicodedata.normalize("NFKD", name)
    n = "".join(c for c in n if not unicodedata.combining(c))
    n = n.lower()
    n = re.sub(r"[\'\.\-]", " ", n)
    n = re.sub(r"\s+(jr|sr|ii|iii)\b", "", n)
    n = re.sub(r"\s+", " ", n).strip()
    return n


sample_30 = [
    "Son Heung-min",
    "Hwang Hee-chan",
    "Kim Min-jae",
    "Rodri",
    "Gavi",
    "Pedri",
    "Vinicius Junior",
    "Gabriel Jesus",
    "Bruno Guimaraes",
    "Lucas Paqueta",
    "Martin Odegaard",
    "Erling Haaland",
    "Kevin De Bruyne",
    "Virgil van Dijk",
    "Trent Alexander-Arnold",
    "Alexis Mac Allister",
    "Dominik Szoboszlai",
    "Mohamed Salah",
    "Bukayo Saka",
    "Kaoru Mitoma",
    "Takehiro Tomiyasu",
    "Wataru Endo",
    "Benoit Badiashile",
    "Enzo Fernandez",
    "Moises Caicedo",
    "Khvicha Kvaratskhelia",
    "Joao Felix",
    "Joao Cancelo",
    "Diogo Jota",
    "Ruben Dias",
]

tm_names = df_tm_players["name"].dropna().tolist()
norm_tm_map = {normalize_name(name): name for name in tm_names}
norm_tm_keys = list(norm_tm_map.keys())

name_matches = []
for orig in sample_30:
    norm = normalize_name(orig)
    match, score, _ = process.extractOne(norm, norm_tm_keys, scorer=fuzz.token_sort_ratio)
    matched_orig = norm_tm_map[match]
    name_matches.append(
        {"source_name": orig, "tm_candidate": matched_orig, "token_sort_score": float(score)}
    )
report["name_matching_sample"] = name_matches

with open(RAW_DIR / "deep_audit.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

print("Deep audit complete! Saved to data/raw/deep_audit.json")
