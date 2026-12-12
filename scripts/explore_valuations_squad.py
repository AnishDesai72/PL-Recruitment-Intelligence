"""Check valuations nearest season end to capture squad members with zero appearances."""

from pathlib import Path

import pandas as pd

raw_dir = Path("data/raw/transfermarkt")
clubs_df = pd.read_csv(raw_dir / "clubs.csv")
top5_comps = {"GB1", "ES1", "L1", "IT1", "FR1"}
# Only clubs seeded in our database (the 110 clubs)
top5_club_ids = set(clubs_df[clubs_df["domestic_competition_id"].isin(top5_comps)]["club_id"])

print("Loading player_valuations...")
vals_df = pd.read_csv(raw_dir / "player_valuations.csv")
print(f"Total valuations: {len(vals_df)}")
print(vals_df.columns.tolist())

# For 2024-25: valuation nearest 2025-06-01 (window: 2024-07-01 to 2025-06-30)
vals_24 = vals_df[
    (vals_df["date"] >= "2024-07-01")
    & (vals_df["date"] <= "2025-06-30")
    & vals_df["current_club_id"].isin(top5_club_ids)
]
# Pick nearest to 2025-06-01 per player
vals_24["diff_days"] = (pd.to_datetime(vals_24["date"]) - pd.to_datetime("2025-06-01")).abs()
nearest_24 = vals_24.sort_values("diff_days").groupby("player_id").first().reset_index()

# For 2025-26: valuation nearest 2026-06-01 (window: 2025-07-01 to 2026-06-30)
vals_25 = vals_df[
    (vals_df["date"] >= "2025-07-01")
    & (vals_df["date"] <= "2026-06-30")
    & vals_df["current_club_id"].isin(top5_club_ids)
]
vals_25["diff_days"] = (pd.to_datetime(vals_25["date"]) - pd.to_datetime("2026-06-01")).abs()
nearest_25 = vals_25.sort_values("diff_days").groupby("player_id").first().reset_index()

print(f"2024-25 valuation-based squad records: {len(nearest_24)}")
print(f"2025-26 valuation-based squad records: {len(nearest_25)}")
