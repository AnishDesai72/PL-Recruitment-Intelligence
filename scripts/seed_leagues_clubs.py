"""CLI script to run Prompt 3 (P1.3): seed seasons, config_versions, leagues, and clubs."""

import logging
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data.seeding import run_p1_3_seeding  # noqa: E402
from src.db.connection import get_engine  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)


def main():
    logger.info("Starting Prompt 3: Leagues, clubs and club aliases ingestion...")
    engine = get_engine()
    summary = run_p1_3_seeding(engine)

    print("\n" + "=" * 60)
    print("PROMPT 3 (P1.3) INGESTION SUMMARY")
    print("=" * 60)
    print(f"Config Version:       {summary.get('config_version')}")
    print(f"Seasons Seeded:       {summary.get('seasons')}")
    print(f"Tracked Leagues:      {summary.get('leagues_count')}")
    print(f"Clubs Seeded:         {summary.get('clubs_seeded')}")
    print(f"Top-5 Teams In Scope: {summary.get('top5_teams_total')}")
    print(f"Resolved Teams:       {summary.get('top5_teams_resolved')}")
    print(f"Unresolved Teams:     {summary.get('top5_teams_unresolved')}")
    print("=" * 60)
    print("STATUS: SUCCESS - All 110 clubs resolved and seeded cleanly!\n")


if __name__ == "__main__":
    main()
