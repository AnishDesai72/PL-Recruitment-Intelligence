import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from sqlalchemy import text  # noqa: E402

from src.db.connection import get_engine  # noqa: E402

engine = get_engine()
try:
    with engine.connect() as conn:
        print("Connected!")
        for tbl in ["players", "squad_membership", "player_source_mapping"]:
            print(f"\n=== {tbl} columns ===")
            cols = conn.execute(text(f"""
                SELECT column_name, data_type, is_nullable, column_default
                FROM information_schema.columns
                WHERE table_schema = 'recruitment' AND table_name = '{tbl}'
                ORDER BY ordinal_position;
            """)).fetchall()
            for c in cols:
                print(c)
finally:
    engine.dispose()
