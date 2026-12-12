"""Generate comprehensive, UTF-8 encoded data/reference/club_aliases.csv."""

import csv
from pathlib import Path

import pandas as pd

raw_dir = Path("data/raw")
top5_df = pd.read_csv(raw_dir / "top5/data/master/player_seasons.csv", low_memory=False)
teams = sorted(top5_df["team"].unique())

tm_clubs = pd.read_csv(raw_dir / "transfermarkt/clubs.csv")
tm_lookup = tm_clubs.set_index("club_id")

# Explicit mapping of raw name to TM club_id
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
    "Hellas Verona": 276,  # Hellas Verona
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
    "Rayo Vallecano": 367,  # Rayo Vallecano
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

# Common variations to add resilience
extra_variations = {
    "Man United": 985,
    "Man Utd": 985,
    "Manchester Utd": 985,
    "Spurs": 148,
    "Tottenham Hotspur": 148,
    "Newcastle United": 762,
    "Wolverhampton": 543,
    "Wolverhampton Wanderers": 543,
    "Brighton & Hove Albion": 1237,
    "West Ham United": 379,
    "Nott'm Forest": 703,
    "Nottingham Forest": 703,
    "Paris Saint-Germain": 583,
    "M'gladbach": 18,
    "Borussia M'gladbach": 18,
    "Borussia Mönchengladbach": 18,
    "Inter Milan": 46,
    "Internazionale": 46,
    "AC Milan": 5,
    "1.FC Köln": 3,
    "1. FC Köln": 3,
    "FC Köln": 3,
    "Koln": 3,
    "Athletic Bilbao": 621,
    "Atlético de Madrid": 13,
    "Atletico Madrid": 13,
    "Celta de Vigo": 940,
    "Deportivo Alavés": 1108,
    "Real Betis Balompié": 150,
    "Real Valladolid": 366,
    "Stade Brestois": 3911,
    "Stade Brestois 29": 3911,
    "Stade Rennais": 273,
    "Stade Rennais FC": 273,
    "Stade de Reims": 1421,
    "Stade Reims": 1421,
    "AS Saint-Etienne": 618,
    "AS Saint-Étienne": 618,
    "Saint-Etienne": 618,
    "LOSC Lille": 1082,
    "Olympique de Marseille": 244,
    "Olympique Marseille": 244,
    "Olympique Lyonnais": 1041,
    "Olympique Lyon": 1041,
    "Paris FC": 10004,
    "Pisa SC": 4172,
    "Pisa Sporting Club": 4172,
    "Parma Calcio": 130,
    "Parma Calcio 1913": 130,
    "Bologna FC": 1025,
    "Bologna FC 1909": 1025,
    "SS Lazio": 398,
    "AS Roma": 12,
}

rows_to_write = []
seen_keys = set()

# 1. Add all 110 raw teams from player_seasons.csv
for t in teams:
    cid = explicit_map.get(t)
    if not cid:
        direct = tm_clubs[tm_clubs["name"] == t]
        if not direct.empty:
            cid = direct.iloc[0]["club_id"]

    assert cid is not None and cid in tm_lookup.index, f"Unresolved team: {t}"
    tm_row = tm_lookup.loc[cid]
    key = ("top5_merged", t.lower())
    if key not in seen_keys:
        seen_keys.add(key)
        rows_to_write.append(
            {
                "source_system": "top5_merged",
                "raw_club_name": t,
                "canonical_club_name": tm_row["name"],
                "source_club_id_tm": str(cid),
            }
        )

# 2. Add extra variations
for raw_name, cid in extra_variations.items():
    if cid in tm_lookup.index:
        tm_row = tm_lookup.loc[cid]
        key = ("top5_merged", raw_name.lower())
        if key not in seen_keys:
            seen_keys.add(key)
            rows_to_write.append(
                {
                    "source_system": "top5_merged",
                    "raw_club_name": raw_name,
                    "canonical_club_name": tm_row["name"],
                    "source_club_id_tm": str(cid),
                }
            )

# 3. Add canonical TM names for all 110 clubs so TM-to-TM matches resolve immediately
for cid in set(explicit_map.values()):
    tm_row = tm_lookup.loc[cid]
    canonical_name = tm_row["name"]
    for sys in ["transfermarkt", "top5_merged"]:
        key = (sys, canonical_name.lower())
        if key not in seen_keys:
            seen_keys.add(key)
            rows_to_write.append(
                {
                    "source_system": sys,
                    "raw_club_name": canonical_name,
                    "canonical_club_name": canonical_name,
                    "source_club_id_tm": str(cid),
                }
            )

out_path = Path("data/reference/club_aliases.csv")
with open(out_path, mode="w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=["source_system", "raw_club_name", "canonical_club_name", "source_club_id_tm"]
    )
    writer.writeheader()
    writer.writerows(rows_to_write)

print(f"Successfully generated {out_path} with {len(rows_to_write)} entries!")
