"""
scripts/calculate_scores.py
===========================
CLI runner for Prompt 7 — Feature Engineering, Percentiles, and Performance Scoring (P2).

Usage:
    python scripts/calculate_scores.py

Executes:
1. Multi-club player aggregation and rate/percentage feature engineering.
2. Pooled cross-league and league-relative percentile rankings for outfield positions.
3. Performance scores (0–100) with weight renormalization for missing features.
4. Confidence tier classification (High, Medium, Low) based on Section 8.5 rules.
5. Bulk persistence to recruitment.player_scores for 2024-25 and 2025-26.
6. Printing top-10 player leaderboards per position pool for sanity checking.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.analytics.features import FeatureEngineer  # noqa: E402
from src.analytics.scoring import ScoringEngine  # noqa: E402
from src.db.connection import get_engine  # noqa: E402
from src.db.repositories import ScoresRepository  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("calculate_scores")


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    engine = get_engine()
    logger.info("Starting Prompt 7 — Features, Percentiles, and Performance Scoring (P2)")

    # Load configs
    config_dir = project_root / "config"
    features_cfg = load_yaml(config_dir / "features.yaml")
    settings_cfg = load_yaml(config_dir / "settings.yaml")

    config_version = "v1.0"
    feature_version = "v1.0"
    product_season = settings_cfg.get("settings", {}).get("product_season", "2024-25")
    validation_seasons = settings_cfg.get("settings", {}).get(
        "validation_only_seasons", ["2025-26"]
    )
    all_seasons = [product_season] + validation_seasons

    fe = FeatureEngineer(engine)
    scorer = ScoringEngine(
        engine=engine,
        features_config=features_cfg,
        settings_config=settings_cfg,
        config_version=config_version,
        feature_version=feature_version,
    )

    scores_repo = ScoresRepository(engine)

    total_persisted = 0
    for season in all_seasons:
        logger.info("Processing features and scores for season: %s", season)
        features_df = fe.build_features(
            season=season,
            min_minutes=scorer.min_minutes,
            position_features_cfg=features_cfg.get("features", {}),
        )
        logger.info("  Built features for %d players in %s", len(features_df), season)

        scored_df = scorer.score_players(features_df)
        logger.info("  Scored %d outfield players in %s", len(scored_df), season)

        n_saved = scorer.save_player_scores_to_db(scored_df)
        logger.info("  Saved %d player_scores rows to database for %s", n_saved, season)
        total_persisted += n_saved

    # Verification and Reporting
    print("\n=======================================================")
    print("      PROMPT 7 — PERFORMANCE SCORES & LEADERBOARDS     ")
    print("=======================================================")
    print(f"Total player_scores rows persisted: {total_persisted:,}")

    # Confidence distribution for product season
    tier_counts = scores_repo.get_confidence_tier_counts(
        season=product_season, config_version=config_version
    )
    print(f"\nConfidence Tier Breakdown ({product_season} Product Season):")
    total_scored_season = sum(tier_counts.values())
    for tier in ["high", "medium", "low"]:
        cnt = tier_counts.get(tier, 0)
        pct = (cnt / total_scored_season * 100) if total_scored_season > 0 else 0
        print(f"  {tier.capitalize():<8}: {cnt:>5,} ({pct:>5.1f}%)")

    # Top-10 players per position pool in product season
    positions = ["ST", "W", "AM", "CM", "DM", "FB", "CB"]
    print(f"\nTop-10 Players by Position ({product_season} Product Season, min 450 mins):")

    for pos in positions:
        top_df = scores_repo.get_top_players_by_position(
            position=pos,
            season=product_season,
            config_version=config_version,
            limit=10,
            min_minutes=450,
        )
        print(f"\n--- {pos} Top 10 ---")
        print(
            f"  {'Player':<24} {'Club':<22} {'League':<16} {'Mins':<6} {'Score':<6} {'LeagueSc':<8} {'Conf'}"
        )
        print("  " + "-" * 90)
        for _, r in top_df.iterrows():
            p_name = str(r["full_name"])[:23]
            c_name = str(r["club_name"])[:21]
            l_name = str(r["league_name"])[:15]
            mins = int(r["minutes_total"])
            perf = float(r["performance_score"]) if pd.notna(r["performance_score"]) else 0.0
            l_sc = (
                float(r["league_relative_score"]) if pd.notna(r["league_relative_score"]) else 0.0
            )
            conf = str(r["confidence_level"])
            print(
                f"  {p_name:<24} {c_name:<22} {l_name:<16} {mins:<6} {perf:<6.1f} {l_sc:<8.1f} {conf}"
            )

    print("\n=======================================================\n")


if __name__ == "__main__":
    main()
