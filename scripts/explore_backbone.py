"""Compute exact player union and inspect attributes for players backbone."""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd  # noqa: E402

raw_dir = Path("data/raw/transfermarkt")

# 1. Load tracked clubs in our database (from clubs.csv filtered to the 110 clubs seeded)
from sqlalchemy import text  # noqa: E402

from src.db.connection import get_engine  # noqa: E402

print("Connecting to DB to get seeded clubs...", flush=True)
engine = get_engine()
with engine.connect() as conn:
    seeded_clubs = set(conn.execute(text("SELECT club_id FROM clubs;")).scalars().all())
print(f"Seeded clubs in DB: {len(seeded_clubs)}", flush=True)

# 2. Find players from appearances in 2024-25 and 2025-26
print("Reading appearances...")
apps_chunks = pd.read_csv(
    raw_dir / "appearances.csv",
    usecols=["player_id", "player_club_id", "date", "minutes_played"],
    chunksize=200000,
)

apps_records = []
for chunk in apps_chunks:
    mask_24 = (chunk["date"] >= "2024-07-01") & (chunk["date"] <= "2025-06-30")
    mask_25 = (chunk["date"] >= "2025-07-01") & (chunk["date"] <= "2026-06-30")

    c24 = chunk[mask_24 & chunk["player_club_id"].isin(seeded_clubs)].copy()
    if not c24.empty:
        c24["season"] = "2024-25"
        apps_records.append(c24[["player_id", "player_club_id", "season", "minutes_played"]])

    c25 = chunk[mask_25 & chunk["player_club_id"].isin(seeded_clubs)].copy()
    if not c25.empty:
        c25["season"] = "2025-26"
        apps_records.append(c25[["player_id", "player_club_id", "season", "minutes_played"]])

apps_df = pd.concat(apps_records, ignore_index=True)
print(f"Total appearance records in tracked clubs: {len(apps_df)}")

# Aggregate by player, club, season: appearances count and sum of minutes
apps_agg = (
    apps_df.groupby(["player_id", "player_club_id", "season"])
    .agg(appearances=("minutes_played", "count"), minutes_played=("minutes_played", "sum"))
    .reset_index()
)
apps_agg["membership_source"] = "appearances"
print(f"Aggregated appearance memberships: {len(apps_agg)}")

# 3. Valuation nearest season end
print("Reading valuations...", flush=True)
vals_df = pd.read_csv(raw_dir / "player_valuations.csv")

# 2024-25: 2024-07-01 to 2025-06-30, latest date nearest season end
v24 = vals_df[
    (vals_df["date"] >= "2024-07-01")
    & (vals_df["date"] <= "2025-06-30")
    & vals_df["current_club_id"].isin(seeded_clubs)
].copy()
# Pick valuation record closest to 2025-06-01: sort by date descending
v24_nearest = v24.sort_values("date", ascending=False).groupby("player_id").first().reset_index()
v24_nearest["season"] = "2024-25"

# 2025-26: 2025-07-01 to 2026-06-30
v25 = vals_df[
    (vals_df["date"] >= "2025-07-01")
    & (vals_df["date"] <= "2026-06-30")
    & vals_df["current_club_id"].isin(seeded_clubs)
].copy()
v25_nearest = v25.sort_values("date", ascending=False).groupby("player_id").first().reset_index()
v25_nearest["season"] = "2025-26"

val_squad = pd.concat(
    [
        v24_nearest[["player_id", "current_club_id", "season"]].rename(
            columns={"current_club_id": "player_club_id"}
        ),
        v25_nearest[["player_id", "current_club_id", "season"]].rename(
            columns={"current_club_id": "player_club_id"}
        ),
    ],
    ignore_index=True,
)
val_squad["membership_source"] = "valuation_record"
val_squad["appearances"] = 0
val_squad["minutes_played"] = 0

print(f"Valuation squad records: {len(val_squad)}")

# Combine: if a player has appearances in that club+season, keep appearances record; otherwise add valuation record
combined = pd.concat([apps_agg, val_squad], ignore_index=True)
# Deduplicate on (player_id, season, player_club_id), preferring 'appearances'
combined = (
    combined.sort_values(by=["membership_source"], ascending=True)
    .groupby(["player_id", "season", "player_club_id"])
    .first()
    .reset_index()
)
print(f"Total unique squad memberships: {len(combined)}")
print("Membership sources distribution:")
print(combined["membership_source"].value_counts())

# Determine is_primary_club: club with most minutes that season (ties: later one)
# Sort by minutes_played descending
combined_sorted = combined.sort_values(
    by=["player_id", "season", "minutes_played"], ascending=[True, True, False]
)
combined_sorted["is_primary_club"] = False
# For each player + season, the top row is primary
combined_sorted.loc[
    combined_sorted.groupby(["player_id", "season"]).head(1).index, "is_primary_club"
] = True

print(f"Primary club flags set: {combined_sorted['is_primary_club'].sum()}")

# Distinct players in scope
all_player_ids = set(combined_sorted["player_id"])
p24_player_ids = set(combined_sorted[combined_sorted["season"] == "2024-25"]["player_id"])
print(f"Distinct players across both seasons: {len(all_player_ids)}")
print(f"Distinct players in 2024-25 product season: {len(p24_player_ids)}")
