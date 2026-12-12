"""Inspect columns in players and squad_membership tables."""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from sqlalchemy import text  # noqa: E402

from src.db.connection import get_engine  # noqa: E402

engine = get_engine()
with engine.connect() as conn:
    print("=== PLAYERS COLUMNS ===")
    cols = conn.execute(text("""
        SELECT column_name, data_type, is_nullable, is_generated
        FROM information_schema.columns
        WHERE table_schema = 'recruitment' AND table_name = 'players'
        ORDER BY ordinal_position;
    """)).fetchall()
    for c in cols:
        print(c)

    print("\n=== SQUAD_MEMBERSHIP COLUMNS ===")
    cols2 = conn.execute(text("""
        SELECT column_name, data_type, is_nullable, is_generated
        FROM information_schema.columns
        WHERE table_schema = 'recruitment' AND table_name = 'squad_membership'
        ORDER BY ordinal_position;
    """)).fetchall()
    for c in cols2:
        print(c)
