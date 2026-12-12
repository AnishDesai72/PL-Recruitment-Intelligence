"""
tests/test_facts_loader.py
==========================
Unit and integration tests for facts loading and validation (Prompt 6).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.facts_loader import FactsLoader, _compute_sha256, _val_float, _val_int
from src.data.validator import DataFoundationValidator
from src.db.connection import get_engine


def test_val_int_helper():
    assert _val_int("42") == 42
    assert _val_int(42.0) == 42
    assert _val_int(None) is None
    assert _val_int("invalid") is None


def test_val_float_helper():
    assert _val_float("3.14159", round_digits=2) == 3.14
    assert _val_float(None) is None
    assert _val_float("abc") is None


def test_compute_sha256(tmp_path: Path):
    f = tmp_path / "test.txt"
    f.write_text("hello world", encoding="utf-8")
    sha = _compute_sha256(f)
    assert len(sha) == 64
    assert _compute_sha256(tmp_path / "nonexistent.txt") == ""


@pytest.fixture(scope="module")
def db_engine():
    return get_engine()


class TestFactsAndValidationDB:
    def test_loader_mappings_and_helpers(self, db_engine):
        loader = FactsLoader(db_engine)
        club_map = loader._get_club_league_map()
        assert len(club_map) >= 100
        tm_players = loader._get_loaded_tm_players()
        assert len(tm_players) >= 4000
        matches = loader._get_accepted_mappings()
        assert len(matches) >= 4000

    def test_validation_suite(self, db_engine):
        validator = DataFoundationValidator(db_engine)
        res = validator.run_all_validations()
        assert res.passed is True, f"Validation failed with errors: {res.errors}"
        assert res.checks_run >= 7
        assert res.metrics["table_counts"]["player_season_stats"] >= 4000
        assert res.metrics["table_counts"]["player_valuations_market"] >= 30000
        assert res.metrics["table_counts"]["transfers"] >= 30000
