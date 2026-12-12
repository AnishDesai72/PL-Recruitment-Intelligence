"""
Bootstrap database schema and apply numbered migrations in order.

Usage:
    python scripts/bootstrap_db.py [--reset] [--db-url DB_URL]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.db.connection import get_engine

DB_DIR = Path(__file__).resolve().parent.parent / "db"
SCHEMA_SQL = DB_DIR / "schema.sql"
MIGRATIONS_DIR = DB_DIR / "migrations"


def apply_sql_file(conn, file_path: Path):
    print(f"Applying {file_path.name}...")
    sql_text = file_path.read_text(encoding="utf-8")
    # Execute the entire script in one go using the raw DBAPI cursor to preserve transaction blocks
    raw_conn = conn.connection.dbapi_connection
    cursor = raw_conn.cursor()
    try:
        cursor.execute(sql_text)
        raw_conn.commit()
    finally:
        cursor.close()
    print(f"Successfully applied {file_path.name}")


def bootstrap(reset: bool = False, db_url: str = None):
    engine = get_engine()
    with engine.connect() as conn:
        if reset:
            print("Resetting 'recruitment' schema...")
            raw_conn = conn.connection.dbapi_connection
            cursor = raw_conn.cursor()
            try:
                cursor.execute(
                    "DROP SCHEMA IF EXISTS recruitment CASCADE; CREATE SCHEMA recruitment;"
                )
                raw_conn.commit()
            finally:
                cursor.close()
            print("Reset complete.")

        if not SCHEMA_SQL.exists():
            raise FileNotFoundError(f"Base schema not found: {SCHEMA_SQL}")

        apply_sql_file(conn, SCHEMA_SQL)

        migration_files = sorted(MIGRATIONS_DIR.glob("*.sql"))
        for mig in migration_files:
            apply_sql_file(conn, mig)

    print("\nDatabase bootstrap complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bootstrap database schema and migrations")
    parser.add_argument(
        "--reset", action="store_true", help="Drop and recreate recruitment schema first"
    )
    parser.add_argument("--db-url", type=str, default=None, help="Database URL")
    args = parser.parse_args()

    try:
        bootstrap(reset=args.reset, db_url=args.db_url)
    except Exception as e:
        print(f"Bootstrap failed: {e}", file=sys.stderr)
        sys.exit(1)
