"""
tests/test_matcher.py
=====================
Unit and integration tests for Identity Matching Engine (Prompt 5).

Covers:
- Rule A: exact name + club + age
- Rule B: fuzzy name + club + age
- Rule C: exact name + club + missing age
- Rule D: exact name + age + different club
- Rule E: exact name only (unique in pool)
- Rule F: candidate ties / ambiguity
- NONE: unresolvable players
- Appearances cross-check tolerance checks and downgrading
- Review queue exporter format
- Database state and constraint validations
"""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import pytest
from sqlalchemy import text

from src.data.appearances_validator import (
    AppearancesValidator,
    PlayerAppearanceStats,
)
from src.data.matcher import (
    IdentityMatcher,
    MatchResult,
)
from src.data.review_exporter import ReviewQueueExporter
from src.data.stats_loader import StatsPlayerRow
from src.db.connection import get_engine


@pytest.fixture
def matcher() -> IdentityMatcher:
    m = IdentityMatcher()
    sample_players = [
        {
            "player_id": 1,
            "full_name": "Bukayo Saka",
            "name_normalized": "bukayo saka",
            "date_of_birth": date(2001, 9, 5),
        },
        {
            "player_id": 2,
            "full_name": "Declan Rice",
            "name_normalized": "declan rice",
            "date_of_birth": date(1999, 1, 14),
        },
        {
            "player_id": 3,
            "full_name": "Gabriel Magalhães",
            "name_normalized": "gabriel magalhaes",
            "date_of_birth": date(1997, 12, 19),
        },
        {
            "player_id": 4,
            "full_name": "Martin Ødegaard",
            "name_normalized": "martin odegaard",
            "date_of_birth": None,
        },
        {
            "player_id": 5,
            "full_name": "John Twin A",
            "name_normalized": "john twin",
            "date_of_birth": date(2000, 5, 1),
        },
        {
            "player_id": 6,
            "full_name": "John Twin B",
            "name_normalized": "john twin",
            "date_of_birth": date(2000, 5, 1),
        },
        {
            "player_id": 7,
            "full_name": "Solitary Star",
            "name_normalized": "solitary star",
            "date_of_birth": date(1995, 3, 10),
        },
    ]
    sample_memberships = [
        {"player_id": 1, "club_id": 11, "season": "2024-25"},
        {"player_id": 2, "club_id": 11, "season": "2024-25"},
        {"player_id": 3, "club_id": 11, "season": "2024-25"},
        {"player_id": 4, "club_id": 11, "season": "2024-25"},
        {"player_id": 5, "club_id": 11, "season": "2024-25"},
        {"player_id": 6, "club_id": 11, "season": "2024-25"},
        {"player_id": 7, "club_id": 999, "season": "2024-25"},
    ]
    m.index_backbone(sample_players, sample_memberships)
    return m


def _make_stat_row(
    pid: str = "top5_test1",
    name_raw: str = "Bukayo Saka",
    name_norm: str = "bukayo saka",
    club_raw: str = "Arsenal",
    league_raw: str = "Premier League",
    season: str = "2024-25",
    club_id: int | None = 11,
    age: float | None = 22.0,
    born: int | None = 2001,
    minutes: int = 1800,
    goals: int = 10,
    assists: int = 8,
) -> StatsPlayerRow:
    return StatsPlayerRow(
        source_player_id=pid,
        source_name_raw=name_raw,
        source_name_norm=name_norm,
        source_club_raw=club_raw,
        source_league_raw=league_raw,
        season=season,
        db_club_id=club_id,
        age=age,
        born=born,
        pos_raw="FW",
        minutes_played=minutes,
        goals=goals,
        assists=assists,
    )


class TestIdentityMatcherRules:
    def test_rule_a_exact_match(self, matcher: IdentityMatcher):
        row = _make_stat_row(name_norm="bukayo saka", club_id=11, born=2001)
        res = matcher.match_row(row)
        assert res.player_id == 1
        assert res.match_rule == "A"
        assert res.match_method == "name_club_age"
        assert res.match_confidence == 0.99
        assert res.review_status == "auto_accepted"

    def test_rule_b_fuzzy_name_match(self, matcher: IdentityMatcher):
        # "gabriel dos santos magalhaes" vs "gabriel magalhaes" token_set_ratio is 100
        row = _make_stat_row(
            name_raw="Gabriel",
            name_norm="dos gabriel magalhaes santos",
            club_id=11,
            born=1997,
        )
        res = matcher.match_row(row)
        assert res.player_id == 3
        assert res.match_rule == "B"
        assert res.match_method == "name_club_age"
        assert res.match_confidence == 0.92
        assert res.review_status == "auto_accepted"

    def test_rule_c_missing_age(self, matcher: IdentityMatcher):
        # Martin Ødegaard has dob = None in fixture
        row = _make_stat_row(name_norm="martin odegaard", club_id=11, born=None, age=None)
        res = matcher.match_row(row)
        assert res.player_id == 4
        assert res.match_rule == "C"
        assert res.match_method == "name_club"
        assert res.match_confidence == 0.90
        assert res.review_status == "auto_accepted"

    def test_rule_d_different_club(self, matcher: IdentityMatcher):
        # Declan Rice is at club 11, but stats row says club 555 (mid-season transfer)
        row = _make_stat_row(name_norm="declan rice", club_id=555, born=1999)
        res = matcher.match_row(row)
        assert res.player_id == 2
        assert res.match_rule == "D"
        assert res.match_method == "exact_name"
        assert res.match_confidence == 0.88
        assert res.review_status == "auto_accepted"

    def test_rule_e_unique_name_in_pool(self, matcher: IdentityMatcher):
        # Solitary Star: at club 999, but stats row has club 888 and no age info
        row = _make_stat_row(name_norm="solitary star", club_id=888, born=None, age=None)
        res = matcher.match_row(row)
        assert res.player_id == 7
        assert res.match_rule == "E"
        assert res.match_method == "exact_name"
        assert res.match_confidence == 0.70
        assert res.review_status == "needs_review"  # 0.70 < 0.85

    def test_rule_f_candidate_tie(self, matcher: IdentityMatcher):
        # John Twin has 2 candidates in club 11 with same age
        row = _make_stat_row(name_norm="john twin", club_id=11, born=2000)
        res = matcher.match_row(row)
        assert res.player_id is None
        assert res.match_rule == "F"
        assert res.review_status == "needs_review"
        assert len(res.candidates) == 2

    def test_rule_none_no_candidate(self, matcher: IdentityMatcher):
        row = _make_stat_row(name_norm="completely unknown player", club_id=999, born=1990)
        res = matcher.match_row(row)
        assert res.player_id is None
        assert res.match_rule == "NONE"
        assert res.review_status == "needs_review"


class TestAppearancesValidator:
    def test_minutes_within_abs_tol_passes(self):
        v = AppearancesValidator(minutes_abs_tol=90, minutes_rel_tol=0.10, goals_abs_tol=1)
        v._tm_stats[(101, "2024-25")] = PlayerAppearanceStats(
            minutes_played=1000, goals=5, assists=3
        )
        row = _make_stat_row(minutes=1080, goals=5, assists=3)
        assert v.validate_match(row, 101) is True

    def test_minutes_within_rel_tol_passes(self):
        v = AppearancesValidator(minutes_abs_tol=50, minutes_rel_tol=0.10, goals_abs_tol=1)
        # diff is 150 > 50, but 150 / 2000 = 7.5% <= 10%
        v._tm_stats[(101, "2024-25")] = PlayerAppearanceStats(
            minutes_played=2150, goals=5, assists=3
        )
        row = _make_stat_row(minutes=2000, goals=5, assists=3)
        assert v.validate_match(row, 101) is True

    def test_minutes_outside_tol_fails(self):
        v = AppearancesValidator(minutes_abs_tol=90, minutes_rel_tol=0.10, goals_abs_tol=1)
        # diff 500 > 90 and 500 / 1000 = 50% > 10%
        v._tm_stats[(101, "2024-25")] = PlayerAppearanceStats(
            minutes_played=1500, goals=5, assists=3
        )
        row = _make_stat_row(minutes=1000, goals=5, assists=3)
        assert v.validate_match(row, 101) is False

    def test_goals_outside_tol_fails(self):
        v = AppearancesValidator(goals_abs_tol=1)
        v._tm_stats[(101, "2024-25")] = PlayerAppearanceStats(
            minutes_played=1000, goals=10, assists=3
        )
        row = _make_stat_row(minutes=1000, goals=5, assists=3)  # diff = 5 > 1
        assert v.validate_match(row, 101) is False

    def test_assists_outside_tol_fails(self):
        v = AppearancesValidator(goals_abs_tol=1)
        v._tm_stats[(101, "2024-25")] = PlayerAppearanceStats(
            minutes_played=1000, goals=5, assists=8
        )
        row = _make_stat_row(minutes=1000, goals=5, assists=2)  # diff = 6 > 1
        assert v.validate_match(row, 101) is False

    def test_downgrades_auto_accepted_to_needs_review(self):
        v = AppearancesValidator(minutes_abs_tol=90, minutes_rel_tol=0.10, goals_abs_tol=1)
        v._tm_stats[(101, "2024-25")] = PlayerAppearanceStats(
            minutes_played=2000, goals=10, assists=5
        )
        row = _make_stat_row(pid="s1", minutes=500, goals=0, assists=0)  # Gross mismatch
        match = MatchResult(
            source_player_id="s1",
            source_name_raw="Test",
            source_name_norm="test",
            source_club_raw="Club",
            source_league_raw="PL",
            season="2024-25",
            player_id=1,
            match_rule="A",
            match_method="name_club_age",
            match_confidence=0.99,
            review_status="auto_accepted",
        )
        stats_by_id = {"s1": row}
        db_to_tm = {1: 101}
        outcomes, rep = v.validate_all([match], stats_by_id, db_to_tm)
        assert outcomes["s1"] is False
        assert match.review_status == "needs_review"  # Downgraded!
        assert rep.failed == 1


class TestReviewQueueExporter:
    def test_export_creates_valid_csv(self, tmp_path: Path):
        exporter = ReviewQueueExporter(output_dir=tmp_path)
        row = _make_stat_row(pid="s_nr", name_raw="Ambiguous Player")
        match = MatchResult(
            source_player_id="s_nr",
            source_name_raw="Ambiguous Player",
            source_name_norm="ambiguous player",
            source_club_raw="Arsenal",
            source_league_raw="Premier League",
            season="2024-25",
            player_id=None,
            match_rule="F",
            match_method=None,
            match_confidence=0.90,
            review_status="needs_review",
        )
        csv_file = exporter.export(
            matches=[match],
            stats_by_id={"s_nr": row},
            player_names_by_id={},
            date_str="2026-11-18",
        )
        assert csv_file.exists()
        with open(csv_file, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["source_player_id"] == "s_nr"
        assert rows[0]["decision"] == ""


class TestMatchingDBIntegration:
    @pytest.fixture(scope="class")
    def engine(self):
        return get_engine()

    def test_top5_mappings_present_and_valid(self, engine):
        """Check DB mappings after scripts/run_matching.py is executed."""
        with engine.connect() as conn:
            cnt = conn.execute(
                text(
                    "SELECT COUNT(*) FROM recruitment.player_source_mapping "
                    "WHERE source_system = 'top5_merged'"
                )
            ).scalar()
            if cnt == 0:
                pytest.skip(
                    "run_matching.py has not been executed yet; skipping DB integration test."
                )

            # All rows must have valid review_status
            bad_status = conn.execute(
                text(
                    "SELECT COUNT(*) FROM recruitment.player_source_mapping "
                    "WHERE source_system = 'top5_merged' "
                    "  AND review_status NOT IN ('auto_accepted', 'needs_review', 'manual_accepted', 'rejected')"
                )
            ).scalar()
            assert bad_status == 0

            # When player_id is NULL, review_status must be needs_review or rejected
            bad_null = conn.execute(
                text(
                    "SELECT COUNT(*) FROM recruitment.player_source_mapping "
                    "WHERE source_system = 'top5_merged' "
                    "  AND player_id IS NULL "
                    "  AND review_status NOT IN ('needs_review', 'rejected')"
                )
            ).scalar()
            assert bad_null == 0
