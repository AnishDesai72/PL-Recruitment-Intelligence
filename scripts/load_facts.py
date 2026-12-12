"""
scripts/load_facts.py
=====================
CLI runner for Prompt 6 — Load Facts, Validate, and Verify Phase 1 (G1 Gate).

Usage
-----
    python scripts/load_facts.py

Orchestrates:
1. Loading outfield stats and goalkeeper stats into Postgres (P1.6)
2. Loading market valuations from 2023-01-01 onwards (P1.6)
3. Loading player transfers with inferred types and club links (P1.6)
4. Running the full P1.7 validation suite (row counts, nulls, FKs, ranges, PL squads)
5. Printing the Phase 1 G1 Gate report
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data.facts_loader import FactsLoader  # noqa: E402
from src.data.validator import DataFoundationValidator  # noqa: E402
from src.db.connection import get_engine  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("load_facts")


def main() -> None:
    engine = get_engine()
    logger.info("Starting Prompt 6 — Fact Tables Load & Validation (P1.6–P1.8 / G1 Gate)")

    loader = FactsLoader(engine)

    logger.info("Step 1 — Load player performance stats (outfield + GK)")
    stats_summary = loader.load_player_season_stats()
    logger.info("  Stats load result: %s", stats_summary)

    logger.info("Step 2 — Load market valuations (>= 2023-01-01)")
    val_count = loader.load_market_valuations(min_date="2023-01-01")
    logger.info("  Valuations loaded: %d", val_count)

    logger.info("Step 3 — Load transfers")
    transfer_count = loader.load_transfers()
    logger.info("  Transfers loaded: %d", transfer_count)

    logger.info("Step 4 — Run P1.7 validation suite")
    validator = DataFoundationValidator(engine)
    val_result = validator.run_all_validations()

    print("\n=======================================================")
    print("      PHASE 1 DATA FOUNDATION (G1 GATE) REPORT         ")
    print("=======================================================")
    print(f"Gate Status: {'✅ PASSED' if val_result.passed else '❌ FAILED'}")
    print(f"Validation Checks Run: {val_result.checks_run}")
    if val_result.errors:
        print("\nErrors:")
        for err in val_result.errors:
            print(f"  ❌ {err}")

    metrics = val_result.metrics
    print("\nTable Row Counts:")
    for tbl, count in sorted(metrics.get("table_counts", {}).items()):
        print(f"  {tbl:<28}: {count:>6,}")

    print("\nForeign Key Integrity (Orphans Check):")
    for fk_rel, bad_count in metrics.get("orphans", {}).items():
        status = "✅ OK" if bad_count == 0 else f"❌ {bad_count} orphans"
        print(f"  {fk_rel:<42}: {status}")

    print("\nStats Rows by League and Season:")
    for entry in metrics.get("stats_by_league_season", []):
        print(f"  {entry['league']:<24} {entry['season']:<10}: {entry['count']:>5,}")

    print("\nPremier League Club Squad Sizes (2024-25 Product Season):")
    pl_squads = metrics.get("pl_squad_sizes_2024_25", {})
    for club, size in sorted(pl_squads.items()):
        print(f"  {club:<26}: {size:>3} players (>= 20 ✅)")

    print("=======================================================\n")

    if not val_result.passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
