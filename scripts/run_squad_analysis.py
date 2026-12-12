"""
scripts/run_squad_analysis.py
=============================
CLI runner for Prompt 8 — Squad Intelligence Engine (P2).

Usage:
    python scripts/run_squad_analysis.py

Executes:
1. Fetches 2024-25 product-season squad memberships & performance scores for all PL clubs.
2. Computes Position Strength, Positional Depth Score, Weakness, Depth Risk, Age Risk,
   Performance Gap, Need Score, and Recruitment Priority per club/position (Section 10.1).
3. Explicitly flags data-limited positions (e.g. promoted clubs with missing outfield stats or GK).
4. Persists all records to recruitment.squad_needs.
5. Prints club summary and need tables across all seeded PL clubs.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import yaml

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.analytics.squad import SquadAnalyzer  # noqa: E402
from src.db.connection import get_engine  # noqa: E402
from src.db.repositories import SquadRepository  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_squad_analysis")


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    engine = get_engine()
    logger.info("Starting Prompt 8 — Squad Intelligence Engine (P2)")

    config_dir = project_root / "config"
    squad_cfg = load_yaml(config_dir / "squad.yaml")
    positions_cfg = load_yaml(config_dir / "positions.yaml")
    settings_cfg = load_yaml(config_dir / "settings.yaml")

    config_version = "v1.0"
    feature_version = "v1.0"
    product_season = settings_cfg.get("settings", {}).get("product_season", "2024-25")

    repo = SquadRepository(engine)
    analyzer = SquadAnalyzer(
        squad_config=squad_cfg,
        positions_config=positions_cfg,
        config_version=config_version,
    )

    logger.info("Fetching PL squad memberships and scores for %s...", product_season)
    squad_df = repo.get_pl_squad_players_for_analysis(
        season=product_season,
        config_version=config_version,
        feature_version=feature_version,
        membership_min_minutes=analyzer.membership_min_minutes,
    )
    logger.info("  Fetched %d squad-player rows across PL clubs", len(squad_df))

    needs_rows, summary_df = analyzer.analyze_league_squads(
        squad_df=squad_df,
        season=product_season,
    )
    n_saved = repo.save_squad_needs(needs_rows)
    logger.info("  Persisted %d squad_needs rows to recruitment.squad_needs", n_saved)

    print("\n=======================================================")
    print("       PROMPT 8 — PREMIER LEAGUE SQUAD INTELLIGENCE    ")
    print("=======================================================")
    print(f"Product Season: {product_season} | PL Clubs Analyzed: {len(summary_df)}")
    print(f"Total squad_needs rows persisted: {n_saved}")

    print("\nClub Overview Summary (All Seeded PL Clubs):")
    print(
        f"  {'Club':<26} {'Size':>4} {'Age':>5} {'Strongest':<14} {'Weakest':<14} {'#1 Need':<14} {'#2 Need':<14} {'Data-Limited'}"
    )
    print("  " + "-" * 116)
    for _, r in summary_df.iterrows():
        cname = str(r["club_name"])[:25]
        age_str = f"{r['avg_age']:.1f}" if r["avg_age"] is not None else "N/A"
        print(
            f"  {cname:<26} {int(r['squad_size']):>4} {age_str:>5} "
            f"{str(r['strongest_pos']):<14} {str(r['weakest_pos']):<14} "
            f"{str(r['top_need']):<14} {str(r['second_need']):<14} "
            f"{str(r['data_limited_positions'])}"
        )

    print("\nTop-3 Need Priorities per Club:")
    stored_needs = repo.get_squad_needs(season=product_season, config_version=config_version)
    for cname, grp in stored_needs.groupby("club_name"):
        top3 = grp[~grp["data_limited"]].sort_values("priority").head(3)
        parts = []
        for _, nr in top3.iterrows():
            comp = nr["components_json"] if isinstance(nr["components_json"], dict) else {}
            parts.append(
                f"#{int(nr['priority'])} {nr['specific_position']} "
                f"(Need={float(nr['need_score']):.1f} | Str={comp.get('position_strength')}, "
                f"Dep={comp.get('depth_score')}, AgeR={comp.get('age_risk')})"
            )
        print(f"  {cname:<26}: " + " ; ".join(parts))

    print("\n=======================================================\n")


if __name__ == "__main__":
    main()
