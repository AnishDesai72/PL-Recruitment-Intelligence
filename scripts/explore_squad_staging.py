"""Explore Transfermarkt appearances, valuations, and players for squad staging."""

from pathlib import Path

import pandas as pd

raw_dir = Path("data/raw/transfermarkt")

print("Loading clubs...")
clubs_df = pd.read_csv(raw_dir / "clubs.csv")
print("Loading players...")
players_df = pd.read_csv(raw_dir / "players.csv")
print(f"Total players in TM: {len(players_df)}")

# Load appearances
print("Checking appearances...")
# Check date range and competitions in appearances
app_sample = pd.read_csv(raw_dir / "appearances.csv", nrows=100)
print("Appearance columns:", app_sample.columns.tolist())

# Load competitions
comps_df = pd.read_csv(raw_dir / "competitions.csv")
top5_comps = {"GB1", "ES1", "L1", "IT1", "FR1"}

# Check appearances in 2024-25 and 2025-26
# Let's inspect dates
print("\nReading appearances dates for 2024-25 and 2025-26...")
apps_chunks = pd.read_csv(
    raw_dir / "appearances.csv",
    usecols=["player_id", "player_club_id", "date", "competition_id", "minutes_played"],
    chunksize=200000,
)

apps_by_season = {"2024-25": 0, "2025-26": 0, "other": 0}
apps_2425_players = set()
apps_2526_players = set()

# Also track players with appearances in top 5 league clubs
top5_club_ids = set(clubs_df[clubs_df["domestic_competition_id"].isin(top5_comps)]["club_id"])
print(f"Total top5 clubs in TM: {len(top5_club_ids)}")

count = 0
for chunk in apps_chunks:
    count += len(chunk)
    # 2024-25: 2024-07-01 to 2025-06-30
    mask_24 = (chunk["date"] >= "2024-07-01") & (chunk["date"] <= "2025-06-30")
    # 2025-26: 2025-07-01 to 2026-06-30
    mask_25 = (chunk["date"] >= "2025-07-01") & (chunk["date"] <= "2026-06-30")

    p_24 = chunk[mask_24 & chunk["player_club_id"].isin(top5_club_ids)]["player_id"]
    p_25 = chunk[mask_25 & chunk["player_club_id"].isin(top5_club_ids)]["player_id"]

    apps_2425_players.update(p_24)
    apps_2526_players.update(p_25)

print(f"Total appearances processed: {count}")
print(f"Unique players with 2024-25 appearances in tracked clubs: {len(apps_2425_players)}")
print(f"Unique players with 2025-26 appearances in tracked clubs: {len(apps_2526_players)}")
