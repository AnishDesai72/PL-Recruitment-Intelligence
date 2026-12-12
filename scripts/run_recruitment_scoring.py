"""
scripts/run_recruitment_scoring.py
==================================
CLI runner for Phase 5 (Prompt 11) — Batch Recruitment Scoring & Shortlisting.

Usage:
    python scripts/run_recruitment_scoring.py

Executes:
1. Fetches product-season (2024-25) candidate base pool with performance scores,
   OOF model valuations, latest Transfermarkt acquisition costs, and squad needs.
2. Computes within-position Undervaluation & Efficiency percentile ranks.
3. Scores every eligible candidate across all 23 seeded PL clubs using effective
   renormalized weights (omitting Role Fit, Similarity, and data-limited Need).
4. Persists batch scores into recruitment.recruitment_scores.
5. Prints top-5 recruitment targets with component breakdown for sample PL clubs,
   and reports acquisition-cost timing comparison (§21.1: latest vs snapshot).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.analytics.recruitment import RecruitmentScorer  # noqa: E402
from src.db.connection import get_engine  # noqa: E402
from src.db.repositories import (  # noqa: E402
    ClubRepository,
    RecruitmentRepository,
    SquadRepository,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_recruitment_scoring")


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    engine = get_engine()
    logger.info("Starting Prompt 11 — Recruitment Scoring & Shortlisting (P5)")

    config_dir = project_root / "config"
    rec_cfg = load_yaml(config_dir / "recruitment.yaml")
    settings_cfg = load_yaml(config_dir / "settings.yaml")
    val_cfg = load_yaml(config_dir / "valuation.yaml")

    config_version = "v1.0"
    product_season = settings_cfg.get("settings", {}).get("product_season", "2024-25")
    max_cost_staleness = int(val_cfg.get("valuation", {}).get("max_cost_value_staleness_days", 365))

    club_repo = ClubRepository(engine)
    squad_repo = SquadRepository(engine)
    rec_repo = RecruitmentRepository(engine)

    scorer = RecruitmentScorer(rec_cfg, settings_cfg, config_version=config_version)

    logger.info("Loading candidate pool and club squad needs for %s...", product_season)
    raw_pool = rec_repo.get_candidate_base_pool(
        season=product_season,
        config_version=config_version,
        feature_version="v1.0",
        max_cost_staleness_days=max_cost_staleness,
    )
    prepared_pool = scorer.prepare_position_value_scores(raw_pool)
    rosters = rec_repo.get_club_roster_ids_by_club(season=product_season)
    needs_df = squad_repo.get_squad_needs(season=product_season, config_version=config_version)
    pl_clubs = club_repo.get_pl_clubs()

    # Check §21.1 Acquisition-Cost Timing comparison
    eligible_mask = (
        (prepared_pool["minutes_total"] >= scorer.default_min_minutes)
        & (prepared_pool["confidence_level"] != "low")
        & prepared_pool["reference_value_eur"].notna()
        & prepared_pool["acquisition_cost_eur"].notna()
    )
    elig_sub = prepared_pool[eligible_mask]
    diff_ratio = (
        (elig_sub["acquisition_cost_eur"] - elig_sub["reference_value_eur"])
        / elig_sub["reference_value_eur"]
        * 100.0
    )
    changed_count = int((elig_sub["acquisition_cost_eur"] != elig_sub["reference_value_eur"]).sum())

    all_db_rows = []
    club_top_summaries: dict[str, list[dict]] = {}

    for club in pl_clubs:
        cid = int(club["club_id"])
        cname = str(club["club_name"])
        club_roster = rosters.get(cid, set())

        scored_df = scorer.score_candidates_for_club(
            prepared_pool_df=prepared_pool,
            target_club_id=cid,
            club_roster_ids=club_roster,
            club_needs_df=needs_df,
            season=product_season,
        )
        if scored_df.empty:
            continue

        # Collect DB rows (use pd.notna to convert pandas NaN -> Python None -> SQL NULL)
        for _, r in scored_df.iterrows():
            all_db_rows.append(
                {
                    "target_club_id": int(r["target_club_id"]),
                    "candidate_player_id": int(r["candidate_player_id"]),
                    "season": str(r["season"]),
                    "performance_score": float(r["performance_score"]),
                    "role_fit_score": None,
                    "similarity_score": None,
                    "value_score": float(r["value_score"]) if pd.notna(r["value_score"]) else None,
                    "age_fit_score": (
                        float(r["age_fit_score"]) if pd.notna(r["age_fit_score"]) else None
                    ),
                    "need_score": float(r["need_score"]) if pd.notna(r["need_score"]) else None,
                    "overall_score": float(r["overall_score"]),
                    "confidence_level": str(r["confidence_level"]),
                    "config_version": config_version,
                    "weights_json": r["weights_json"],
                    "model_version": str(r["model_version"]),
                }
            )

        club_top_summaries[cname] = scored_df.head(5).to_dict("records")

    logger.info("Persisting %d batch recruitment_scores rows...", len(all_db_rows))
    n_saved = rec_repo.save_recruitment_scores(all_db_rows)

    print("\n=======================================================")
    print("     PROMPT 11 — RECRUITMENT SCORING & SHORTLISTING    ")
    print("=======================================================")
    print(f"Eligible candidate pool size: {len(elig_sub):,} players")
    print(f"PL clubs batch-scored:        {len(pl_clubs)}")
    print(f"Total recruitment_scores saved: {n_saved:,}")

    print("\nAcquisition-Cost Timing Diagnostic (§21.1):")
    print(
        f"  Latest TM value vs 2024-25 snapshot value differs for {changed_count}/{len(elig_sub)} "
        f"({changed_count/len(elig_sub)*100:.1f}%) candidates (median shift={diff_ratio.median():+.1f}%, mean={diff_ratio.mean():+.1f}%)."
    )

    sample_clubs = [
        "Arsenal FC",
        "Liverpool FC",
        "Manchester United",
        "Chelsea FC",
        "Newcastle United",
    ]
    print("\nSample Club Top-5 Shortlists (Decomposable Overall Score):")
    for cname in sample_clubs:
        top5 = club_top_summaries.get(cname, [])
        if not top5:
            continue
        print(f"\n--- {cname} ---")
        for rank_i, cand in enumerate(top5, start=1):
            cost_m = cand["acquisition_cost_eur"] / 1e6
            print(
                f"  #{rank_i} {cand['full_name']:<22} ({cand['primary_position']}, {cand['current_club']}, €{cost_m:.1f}M)"
            )
            print(f"     {cand['breakdown']}")

    print("\n=======================================================\n")


if __name__ == "__main__":
    main()
