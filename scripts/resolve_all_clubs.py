"""Audit and resolve all 110 top-5 teams to Transfermarkt clubs."""

from pathlib import Path

import pandas as pd

raw_dir = Path("data/raw")
top5_df = pd.read_csv(raw_dir / "top5/data/master/player_seasons.csv", low_memory=False)
teams = sorted(top5_df["team"].unique())

tm_clubs = pd.read_csv(raw_dir / "transfermarkt/clubs.csv")

print("Searching for Kiel and Ipswich...")
for q in ["Kiel", "Ipswich"]:
    m = tm_clubs[tm_clubs["name"].str.contains(q, case=False, na=False)]
    for _, r in m.iterrows():
        print(
            f"{q} in tm_clubs -> {r['name']} (ID: {r['club_id']}, Comp: {r['domestic_competition_id']})"
        )


# Known manual mappings for teams with short names / aliases
explicit_map = {
    "Alavés": 1108,  # Deportivo Alavés
    "Angers": 1420,  # Angers SCO
    "Arsenal": 11,  # Arsenal FC
    "Aston Villa": 405,  # Aston Villa
    "Atalanta": 800,  # Atalanta BC
    "Athletic Club": 621,  # Athletic Bilbao
    "Atlético Madrid": 13,  # Atlético de Madrid
    "Augsburg": 167,  # FC Augsburg
    "Auxerre": 290,  # AJ Auxerre
    "Barcelona": 131,  # FC Barcelona
    "Bayer Leverkusen": 15,  # Bayer 04 Leverkusen
    "Bayern Munich": 27,  # Bayern Munich
    "Bochum": 80,  # VfL Bochum
    "Bologna": 1025,  # Bologna FC 1909
    "Bournemouth": 989,  # AFC Bournemouth
    "Brentford": 1148,  # Brentford FC
    "Brest": 3911,  # Stade Brestois 29
    "Brighton": 1237,  # Brighton & Hove Albion
    "Burnley": 1132,  # Burnley FC
    "Cagliari": 1390,  # Cagliari Calcio
    "Celta Vigo": 940,  # Celta de Vigo
    "Chelsea": 631,  # Chelsea FC
    "Como": 1047,  # Como 1907
    "Cremonese": 2239,  # US Cremonese
    "Crystal Palace": 873,  # Crystal Palace
    "Dortmund": 16,  # Borussia Dortmund
    "Eintracht Frankfurt": 24,  # Eintracht Frankfurt
    "Elche": 1531,  # Elche CF
    "Empoli": 749,  # FC Empoli
    "Espanyol": 714,  # RCD Espanyol Barcelona
    "Everton": 29,  # Everton FC
    "Fiorentina": 430,  # ACF Fiorentina
    "Frankfurt": 24,  # Eintracht Frankfurt
    "Freiburg": 60,  # SC Freiburg
    "Fulham": 931,  # Fulham FC
    "Genoa": 252,  # Genoa CFC
    "Getafe": 3709,  # Getafe CF
    "Girona": 12321,  # Girona FC
    "Gladbach": 18,  # Borussia Mönchengladbach
    "Hamburger SV": 41,  # Hamburger SV
    "Heidenheim": 2036,  # 1.FC Heidenheim 1846
    "Hoffenheim": 533,  # TSG 1899 Hoffenheim
    "Holstein Kiel": 269,  # Holstein Kiel
    "Inter": 46,  # Inter Milan
    "Ipswich Town": 677,  # Ipswich Town
    "Juventus": 506,  # Juventus FC
    "Köln": 3,  # 1.FC Köln
    "Las Palmas": 472,  # UD Las Palmas
    "Lazio": 398,  # SS Lazio
    "Le Havre": 738,  # Le Havre AC
    "Lecce": 1005,  # US Lecce
    "Leeds United": 399,  # Leeds United
    "Leganés": 1244,  # CD Leganés
    "Leicester City": 1003,  # Leicester City
    "Lens": 826,  # RC Lens
    "Levante": 3368,  # Levante UD
    "Leverkusen": 15,  # Bayer 04 Leverkusen
    "Lille": 1082,  # LOSC Lille
    "Liverpool": 31,  # Liverpool FC
    "Lorient": 1158,  # FC Lorient
    "Lyon": 1041,  # Olympique Lyon
    "Mainz 05": 39,  # 1.FSV Mainz 05
    "Mallorca": 237,  # RCD Mallorca
    "Manchester City": 281,  # Manchester City
    "Manchester Utd": 985,  # Manchester United
    "Marseille": 244,  # Olympique Marseille
    "Metz": 347,  # FC Metz
    "Milan": 5,  # AC Milan
    "Monaco": 162,  # AS Monaco
    "Montpellier": 969,  # Montpellier HSC
    "Monza": 2919,  # AC Monza
    "Nantes": 995,  # FC Nantes
    "Napoli": 6195,  # SSC Napoli
    "Newcastle": 762,  # Newcastle United
    "Nice": 417,  # OGC Nice
    "Nottingham": 703,  # Nottingham Forest
    "Nottingham Forest": 703,  # Nottingham Forest
    "Osasuna": 331,  # CA Osasuna
    "Oviedo": 2497,  # Real Oviedo
    "PSG": 583,  # Paris Saint-Germain
    "Paris": 10004,  # Paris FC
    "Paris S-G": 583,  # Paris Saint-Germain
    "Parma": 130,  # Parma Calcio 1913
    "Pisa": 4172,  # Pisa Sporting Club
    "RB Leipzig": 23826,  # RB Leipzig
    "Real Betis": 150,  # Real Betis Balompié
    "Real Madrid": 418,  # Real Madrid
    "Real Sociedad": 681,  # Real Sociedad
    "Reims": 1421,  # Stade Reims
    "Rennes": 273,  # Stade Rennais FC
    "Roma": 12,  # AS Roma
    "Saint-Étienne": 618,  # AS Saint-Étienne
    "Sassuolo": 6574,  # US Sassuolo
    "Sevilla": 368,  # Sevilla FC
    "Southampton": 180,  # Southampton FC
    "St Pauli": 35,  # FC St. Pauli
    "Strasbourg": 667,  # RC Strasbourg Alsace
    "Stuttgart": 79,  # VfB Stuttgart
    "Sunderland": 289,  # Sunderland AFC
    "Torino": 416,  # Torino FC
    "Tottenham": 148,  # Tottenham Hotspur
    "Toulouse": 415,  # FC Toulouse
    "Udinese": 410,  # Udinese Calcio
    "Union Berlin": 89,  # 1.FC Union Berlin
    "Valencia": 1049,  # Valencia CF
    "Valladolid": 366,  # Real Valladolid CF
    "Venezia": 607,  # Venezia FC
    "Villarreal": 1050,  # Villarreal CF
    "Werder Bremen": 86,  # SV Werder Bremen
    "West Ham": 379,  # West Ham United
    "Wolfsburg": 82,  # VfL Wolfsburg
    "Wolves": 543,  # Wolverhampton Wanderers
}

# Verify every single team in top5
unresolved = []
resolved_rows = []

tm_lookup = tm_clubs.set_index("club_id")

for t in teams:
    cid = explicit_map.get(t)
    if not cid:
        # Check if direct name match in TM
        direct = tm_clubs[tm_clubs["name"] == t]
        if not direct.empty:
            cid = direct.iloc[0]["club_id"]

    if cid and cid in tm_lookup.index:
        tm_row = tm_lookup.loc[cid]
        resolved_rows.append(
            {
                "source_system": "top5_merged",
                "raw_club_name": t,
                "canonical_club_name": tm_row["name"],
                "source_club_id_tm": str(cid),
                "domestic_competition_id": tm_row["domestic_competition_id"],
            }
        )
    else:
        unresolved.append(t)

print(f"Resolved: {len(resolved_rows)} / {len(teams)}")
if unresolved:
    print(f"Unresolved teams ({len(unresolved)}): {unresolved}")
else:
    print("ALL 110 TEAMS RESOLVED PERFECTLY!")

# Check competitions in TM
comps = pd.read_csv(raw_dir / "transfermarkt/competitions.csv")
print("\nCompetitions matching England/Spain/Germany/Italy/France:")
c_filter = comps[comps["country_name"].isin(["England", "Spain", "Germany", "Italy", "France"])]
print(
    c_filter[
        [
            "competition_id",
            "name",
            "country_name",
            "sub_type",
            "tier" if "tier" in comps.columns else "sub_type",
        ]
    ]
)
