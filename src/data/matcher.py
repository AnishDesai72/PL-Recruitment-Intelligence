"""
src/data/matcher.py
===================
Identity Matching Engine for cross-source entity resolution (Section 7.3).

Matches stats rows from top-5 merged dataset against canonical Transfermarkt
player backbone using a cascading priority rule set:
- Rule A (0.99): Exact normalized name + season-time club + age within tolerance
- Rule B (0.92): Fuzzy name (token_set_ratio >= 0.90) + season-time club + age
- Rule C (0.90): Exact normalized name + season-time club; missing age on one side
- Rule D (0.88): Exact normalized name + age within tolerance; club differs
- Rule E (0.70): Exact normalized name only, unique in player pool
- Rule F: Ambiguous tie between multiple candidates -> needs_review
- NONE: No candidate meeting any criteria -> needs_review
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from rapidfuzz import fuzz

from src.data.stats_loader import StatsPlayerRow

logger = logging.getLogger(__name__)

_DEFAULT_MATCHING_CONFIG = (
    Path(__file__).resolve().parent.parent.parent / "config" / "matching.yaml"
)


@dataclass(frozen=True)
class CandidateMatch:
    """A potential player match candidate with rank and score."""

    player_id: int
    score: float
    rank: int


@dataclass
class MatchResult:
    """Result of evaluating a stats row through the matching cascade."""

    source_player_id: str
    source_name_raw: str
    source_name_norm: str
    source_club_raw: str
    source_league_raw: str
    season: str
    player_id: int | None
    match_rule: str
    match_method: str | None
    match_confidence: float | None
    review_status: str
    candidates: list[CandidateMatch] = field(default_factory=list)


@dataclass(frozen=True)
class BackbonePlayer:
    """Player record in memory from Transfermarkt backbone."""

    player_id: int
    full_name: str
    name_normalized: str
    dob_year: int | None
    # season -> set of club_ids player belonged to that season
    memberships: dict[str, set[int]]


class IdentityMatcher:
    """Executes the identity matching cascade on stats rows."""

    def __init__(
        self,
        config_path: Path | str | None = None,
        auto_accept_threshold: float | None = None,
        scores: dict[str, float] | None = None,
        fuzzy_name_min_similarity: float | None = None,
        age_tolerance_years: int | None = None,
    ) -> None:
        cfg_file = Path(config_path) if config_path else _DEFAULT_MATCHING_CONFIG
        if cfg_file.exists():
            with open(cfg_file, encoding="utf-8") as f:
                raw_cfg = yaml.safe_load(f) or {}
            m_cfg = raw_cfg.get("matching", {})
        else:
            m_cfg = {}

        self.auto_accept_threshold: float = (
            auto_accept_threshold
            if auto_accept_threshold is not None
            else float(m_cfg.get("auto_accept_threshold", 0.85))
        )
        default_scores = {"A": 0.99, "B": 0.92, "C": 0.90, "D": 0.88, "E": 0.70}
        self.scores: dict[str, float] = (
            scores if scores is not None else m_cfg.get("scores", default_scores)
        )
        self.fuzzy_name_min_similarity: float = (
            fuzzy_name_min_similarity
            if fuzzy_name_min_similarity is not None
            else float(m_cfg.get("fuzzy_name_min_similarity", 0.90))
        )
        self.age_tolerance_years: int = (
            age_tolerance_years
            if age_tolerance_years is not None
            else int(m_cfg.get("age_tolerance_years", 1))
        )

        # In-memory indexes populated via index_backbone()
        self._exact_name_index: dict[str, list[BackbonePlayer]] = defaultdict(list)
        self._club_season_index: dict[tuple[str, int], list[BackbonePlayer]] = defaultdict(list)
        self._all_players: list[BackbonePlayer] = []

    def index_backbone(
        self,
        players: list[dict[str, Any]],
        memberships: list[dict[str, Any]],
    ) -> None:
        """Build in-memory indexes from players and squad_membership records.

        Parameters
        ----------
        players:
            List of dicts with keys: player_id, full_name, name_normalized, date_of_birth
        memberships:
            List of dicts with keys: player_id, club_id, season
        """
        player_memberships: dict[int, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
        for m in memberships:
            pid = int(m["player_id"])
            cid = int(m["club_id"])
            season = str(m["season"])
            player_memberships[pid][season].add(cid)

        self._exact_name_index.clear()
        self._club_season_index.clear()
        self._all_players.clear()

        for p in players:
            pid = int(p["player_id"])
            fname = str(p.get("full_name", ""))
            norm = str(p["name_normalized"])
            dob = p.get("date_of_birth")
            dob_year = dob.year if hasattr(dob, "year") else None

            rec = BackbonePlayer(
                player_id=pid,
                full_name=fname,
                name_normalized=norm,
                dob_year=dob_year,
                memberships=dict(player_memberships[pid]),
            )
            self._exact_name_index[norm].append(rec)
            self._all_players.append(rec)

            for s, cids in rec.memberships.items():
                for cid in cids:
                    self._club_season_index[(s, cid)].append(rec)

        logger.info(
            "Indexed %d backbone players (%d exact name keys).",
            len(self._all_players),
            len(self._exact_name_index),
        )

    def _check_age_match(
        self,
        player: BackbonePlayer,
        born: int | None,
        age: float | None,
        season: str,
    ) -> tuple[bool, bool]:
        """Check age compatibility between backbone player and stats row.

        Returns (has_age_info, is_match).
        """
        if player.dob_year is None or (born is None and age is None):
            return (False, False)

        if born is not None:
            diff = abs(player.dob_year - born)
            return (True, diff <= self.age_tolerance_years)

        # Fallback to age column
        base_year = 2024 if season == "2024-25" else 2025
        approx_age = base_year - player.dob_year
        diff = abs(approx_age - float(age))
        return (True, diff <= self.age_tolerance_years)

    def _check_club_match(
        self,
        player: BackbonePlayer,
        club_id: int | None,
        season: str,
    ) -> bool:
        """Check if player was in squad_membership for club_id in season."""
        if club_id is None:
            return False
        return club_id in player.memberships.get(season, set())

    def match_row(self, row: StatsPlayerRow) -> MatchResult:
        """Execute the cascade for a single stats row."""
        c_exact = self._exact_name_index.get(row.source_name_norm, [])

        # -------------------------------------------------------------
        # Rule A: Exact normalized name + season-time club + age match
        # -------------------------------------------------------------
        rule_a_cands = [
            p
            for p in c_exact
            if self._check_club_match(p, row.db_club_id, row.season)
            and self._check_age_match(p, row.born, row.age, row.season) == (True, True)
        ]
        if len(rule_a_cands) == 1:
            conf = self.scores["A"]
            status = "auto_accepted" if conf >= self.auto_accept_threshold else "needs_review"
            return MatchResult(
                source_player_id=row.source_player_id,
                source_name_raw=row.source_name_raw,
                source_name_norm=row.source_name_norm,
                source_club_raw=row.source_club_raw,
                source_league_raw=row.source_league_raw,
                season=row.season,
                player_id=rule_a_cands[0].player_id,
                match_rule="A",
                match_method="name_club_age",
                match_confidence=conf,
                review_status=status,
                candidates=[CandidateMatch(rule_a_cands[0].player_id, conf, 1)],
            )
        if len(rule_a_cands) > 1:
            cands = [
                CandidateMatch(p.player_id, self.scores["A"], idx + 1)
                for idx, p in enumerate(rule_a_cands[:3])
            ]
            return MatchResult(
                source_player_id=row.source_player_id,
                source_name_raw=row.source_name_raw,
                source_name_norm=row.source_name_norm,
                source_club_raw=row.source_club_raw,
                source_league_raw=row.source_league_raw,
                season=row.season,
                player_id=None,
                match_rule="F",
                match_method=None,
                match_confidence=self.scores["A"],
                review_status="needs_review",
                candidates=cands,
            )

        # -------------------------------------------------------------
        # Rule B: Fuzzy name (>= 0.90) + season-time club + age match
        # -------------------------------------------------------------
        if row.db_club_id is not None:
            squad = self._club_season_index.get((row.season, row.db_club_id), [])
            fuzzy_cands: list[tuple[BackbonePlayer, float]] = []
            for p in squad:
                has_age, age_ok = self._check_age_match(p, row.born, row.age, row.season)
                if has_age and age_ok:
                    sim = fuzz.token_set_ratio(row.source_name_norm, p.name_normalized) / 100.0
                    if sim >= self.fuzzy_name_min_similarity:
                        fuzzy_cands.append((p, sim))

            if len(fuzzy_cands) == 1:
                conf = self.scores["B"]
                status = "auto_accepted" if conf >= self.auto_accept_threshold else "needs_review"
                return MatchResult(
                    source_player_id=row.source_player_id,
                    source_name_raw=row.source_name_raw,
                    source_name_norm=row.source_name_norm,
                    source_club_raw=row.source_club_raw,
                    source_league_raw=row.source_league_raw,
                    season=row.season,
                    player_id=fuzzy_cands[0][0].player_id,
                    match_rule="B",
                    match_method="name_club_age",
                    match_confidence=conf,
                    review_status=status,
                    candidates=[CandidateMatch(fuzzy_cands[0][0].player_id, fuzzy_cands[0][1], 1)],
                )
            if len(fuzzy_cands) > 1:
                fuzzy_cands.sort(key=lambda x: x[1], reverse=True)
                # Check for tie at top rank
                if fuzzy_cands[0][1] == fuzzy_cands[1][1]:
                    cands = [
                        CandidateMatch(p.player_id, score, idx + 1)
                        for idx, (p, score) in enumerate(fuzzy_cands[:3])
                    ]
                    return MatchResult(
                        source_player_id=row.source_player_id,
                        source_name_raw=row.source_name_raw,
                        source_name_norm=row.source_name_norm,
                        source_club_raw=row.source_club_raw,
                        source_league_raw=row.source_league_raw,
                        season=row.season,
                        player_id=None,
                        match_rule="F",
                        match_method=None,
                        match_confidence=self.scores["B"],
                        review_status="needs_review",
                        candidates=cands,
                    )
                else:
                    best_p, best_score = fuzzy_cands[0]
                    conf = self.scores["B"]
                    status = (
                        "auto_accepted" if conf >= self.auto_accept_threshold else "needs_review"
                    )
                    return MatchResult(
                        source_player_id=row.source_player_id,
                        source_name_raw=row.source_name_raw,
                        source_name_norm=row.source_name_norm,
                        source_club_raw=row.source_club_raw,
                        source_league_raw=row.source_league_raw,
                        season=row.season,
                        player_id=best_p.player_id,
                        match_rule="B",
                        match_method="name_club_age",
                        match_confidence=conf,
                        review_status=status,
                        candidates=[CandidateMatch(best_p.player_id, best_score, 1)],
                    )

        # -------------------------------------------------------------
        # Rule C: Exact name + season-time club; missing age info
        # -------------------------------------------------------------
        rule_c_cands = [
            p
            for p in c_exact
            if self._check_club_match(p, row.db_club_id, row.season)
            and not self._check_age_match(p, row.born, row.age, row.season)[0]
        ]
        if len(rule_c_cands) == 1:
            conf = self.scores["C"]
            status = "auto_accepted" if conf >= self.auto_accept_threshold else "needs_review"
            return MatchResult(
                source_player_id=row.source_player_id,
                source_name_raw=row.source_name_raw,
                source_name_norm=row.source_name_norm,
                source_club_raw=row.source_club_raw,
                source_league_raw=row.source_league_raw,
                season=row.season,
                player_id=rule_c_cands[0].player_id,
                match_rule="C",
                match_method="name_club",
                match_confidence=conf,
                review_status=status,
                candidates=[CandidateMatch(rule_c_cands[0].player_id, conf, 1)],
            )
        if len(rule_c_cands) > 1:
            cands = [
                CandidateMatch(p.player_id, self.scores["C"], idx + 1)
                for idx, p in enumerate(rule_c_cands[:3])
            ]
            return MatchResult(
                source_player_id=row.source_player_id,
                source_name_raw=row.source_name_raw,
                source_name_norm=row.source_name_norm,
                source_club_raw=row.source_club_raw,
                source_league_raw=row.source_league_raw,
                season=row.season,
                player_id=None,
                match_rule="F",
                match_method=None,
                match_confidence=self.scores["C"],
                review_status="needs_review",
                candidates=cands,
            )

        # -------------------------------------------------------------
        # Rule D: Exact name + age match; club differs (mid-season mover)
        # -------------------------------------------------------------
        rule_d_cands = [
            p
            for p in c_exact
            if self._check_age_match(p, row.born, row.age, row.season) == (True, True)
        ]
        if len(rule_d_cands) == 1:
            conf = self.scores["D"]
            status = "auto_accepted" if conf >= self.auto_accept_threshold else "needs_review"
            return MatchResult(
                source_player_id=row.source_player_id,
                source_name_raw=row.source_name_raw,
                source_name_norm=row.source_name_norm,
                source_club_raw=row.source_club_raw,
                source_league_raw=row.source_league_raw,
                season=row.season,
                player_id=rule_d_cands[0].player_id,
                match_rule="D",
                match_method="exact_name",
                match_confidence=conf,
                review_status=status,
                candidates=[CandidateMatch(rule_d_cands[0].player_id, conf, 1)],
            )
        if len(rule_d_cands) > 1:
            cands = [
                CandidateMatch(p.player_id, self.scores["D"], idx + 1)
                for idx, p in enumerate(rule_d_cands[:3])
            ]
            return MatchResult(
                source_player_id=row.source_player_id,
                source_name_raw=row.source_name_raw,
                source_name_norm=row.source_name_norm,
                source_club_raw=row.source_club_raw,
                source_league_raw=row.source_league_raw,
                season=row.season,
                player_id=None,
                match_rule="F",
                match_method=None,
                match_confidence=self.scores["D"],
                review_status="needs_review",
                candidates=cands,
            )

        # -------------------------------------------------------------
        # Rule E: Exact name only, unique within the pool
        # -------------------------------------------------------------
        if len(c_exact) == 1:
            conf = self.scores["E"]
            # 0.70 is below 0.85 threshold -> review_status = 'needs_review'
            return MatchResult(
                source_player_id=row.source_player_id,
                source_name_raw=row.source_name_raw,
                source_name_norm=row.source_name_norm,
                source_club_raw=row.source_club_raw,
                source_league_raw=row.source_league_raw,
                season=row.season,
                player_id=c_exact[0].player_id,
                match_rule="E",
                match_method="exact_name",
                match_confidence=conf,
                review_status="needs_review",
                candidates=[CandidateMatch(c_exact[0].player_id, conf, 1)],
            )
        if len(c_exact) > 1:
            cands = [
                CandidateMatch(p.player_id, self.scores["E"], idx + 1)
                for idx, p in enumerate(c_exact[:3])
            ]
            return MatchResult(
                source_player_id=row.source_player_id,
                source_name_raw=row.source_name_raw,
                source_name_norm=row.source_name_norm,
                source_club_raw=row.source_club_raw,
                source_league_raw=row.source_league_raw,
                season=row.season,
                player_id=None,
                match_rule="F",
                match_method=None,
                match_confidence=self.scores["E"],
                review_status="needs_review",
                candidates=cands,
            )

        # -------------------------------------------------------------
        # No match found (NONE)
        # -------------------------------------------------------------
        # Gather top fuzzy candidates from the entire player pool for review
        pool_cands: list[tuple[BackbonePlayer, float]] = []
        for p in self._all_players:
            sim = fuzz.token_set_ratio(row.source_name_norm, p.name_normalized) / 100.0
            if sim >= 0.70:
                pool_cands.append((p, sim))
        pool_cands.sort(key=lambda x: x[1], reverse=True)
        top_candidates = [
            CandidateMatch(p.player_id, round(score, 3), idx + 1)
            for idx, (p, score) in enumerate(pool_cands[:3])
        ]

        return MatchResult(
            source_player_id=row.source_player_id,
            source_name_raw=row.source_name_raw,
            source_name_norm=row.source_name_norm,
            source_club_raw=row.source_club_raw,
            source_league_raw=row.source_league_raw,
            season=row.season,
            player_id=None,
            match_rule="NONE",
            match_method=None,
            match_confidence=0.0,
            review_status="needs_review",
            candidates=top_candidates,
        )

    def match_all(self, stats_rows: list[StatsPlayerRow]) -> list[MatchResult]:
        """Execute the matching cascade for all stats rows."""
        logger.info("Matching %d stats rows against backbone...", len(stats_rows))
        results = [self.match_row(r) for r in stats_rows]
        rule_counts = defaultdict(int)
        status_counts = defaultdict(int)
        for r in results:
            rule_counts[r.match_rule] += 1
            status_counts[r.review_status] += 1

        logger.info(
            "Matching completed: rules=%s, status=%s", dict(rule_counts), dict(status_counts)
        )
        return results
