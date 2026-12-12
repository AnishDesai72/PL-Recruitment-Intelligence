"""
src/analytics/squad.py
======================
Squad Intelligence Engine for the Premier League Recruitment Intelligence Platform.

Conforms to PROJECT_CONTEXT.md Section 10.1:
- Position Strength: minutes-weighted average performance score of top starter_slots
  scored players at the position.
- Positional Depth Score: 100 * (0.4 * Quantity + 0.6 * Quality), counting all
  squad players for Quantity and top k = min(ideal_depth, 3) slots for Quality
  (empty slots count as 0; occupied unscored slots are excluded and remaining
  weights renormalized).
- Weakness: 100 - percentile rank of the club's position strength among PL clubs.
- Depth Risk: 100 - Depth Score.
- Age Risk: 100 * weight share of top-k players by minutes aged >= threshold at snapshot.
- Performance Gap: 100 * max(0, target_strength - club_strength) / target_strength,
  where target_strength is target_percentile (default 75th) of PL club strengths.
- Need Score: weighted blend on [0, 100]; data-limited positions get NULL need_score
  and NULL priority with data_limited = TRUE.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CANONICAL_POSITIONS = ["GK", "CB", "FB", "DM", "CM", "AM", "W", "ST"]

POSITION_TO_GROUP: dict[str, str] = {
    "GK": "GK",
    "CB": "DEF",
    "FB": "DEF",
    "DM": "MID",
    "CM": "MID",
    "AM": "MID",
    "W": "FWD",
    "ST": "FWD",
}


def compute_position_strength(
    players_df: pd.DataFrame,
    starter_slots: int,
) -> float | None:
    """Compute minutes-weighted average performance score of top starter_slots scored players."""
    if players_df.empty or starter_slots <= 0:
        return None

    scored = players_df[
        players_df["performance_score"].notna() & (~players_df["is_low_sample"].fillna(True))
    ].copy()
    if scored.empty:
        return None

    scored = scored.sort_values(
        by=["performance_score", "club_minutes"], ascending=[False, False]
    ).head(starter_slots)

    scores = scored["performance_score"].astype(float).values
    club_mins = pd.to_numeric(scored["club_minutes"], errors="coerce").fillna(0.0).values
    season_mins = pd.to_numeric(scored["season_minutes"], errors="coerce").fillna(0.0).values

    weights = np.where(club_mins > 0, club_mins, season_mins)
    if np.sum(weights) <= 0:
        return round(float(np.mean(scores)), 2)

    return round(float(np.average(scores, weights=weights)), 2)


def compute_depth_score(
    players_df: pd.DataFrame,
    ideal_depth: int,
    depth_weights: list[float],
    quantity_blend: float = 0.4,
    quality_blend: float = 0.6,
) -> tuple[float | None, float, float | None]:
    """Compute Positional Depth Score (0-100), returning (depth_score, quantity, quality).

    Quantity = min(n_players, ideal_depth) / ideal_depth (all squad players).
    Quality = Σ w_i * perf_i / 100 over top k = min(ideal_depth, 3) slots:
      - empty slot -> 0 contribution, weight remains in denominator
      - occupied unscored slot -> excluded, remaining weights renormalized
    If no occupied slot has a valid score, quality and depth_score are None.
    """
    if ideal_depth <= 0:
        return None, 0.0, None

    n_players = len(players_df)
    quantity = min(n_players, ideal_depth) / float(ideal_depth)

    k = min(ideal_depth, len(depth_weights), 3)
    raw_w = np.array(depth_weights[:k], dtype=float)
    raw_w = raw_w / np.sum(raw_w)

    if n_players == 0:
        return None, 0.0, None

    # Sort players: qualified scored first (by score desc), then others (by minutes desc)
    df_sorted = players_df.copy()
    df_sorted["_is_qualified_scored"] = df_sorted["performance_score"].notna() & (
        ~df_sorted["is_low_sample"].fillna(True)
    )
    df_sorted["_sort_score"] = df_sorted["performance_score"].fillna(-1.0)
    df_sorted["_sort_mins"] = pd.to_numeric(df_sorted["club_minutes"], errors="coerce").fillna(0.0)
    df_sorted = df_sorted.sort_values(
        by=["_is_qualified_scored", "_sort_score", "_sort_mins"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    weighted_sum = 0.0
    effective_weight_sum = 0.0
    has_scored_slot = False

    for slot_idx in range(k):
        w = float(raw_w[slot_idx])
        if slot_idx < n_players:
            row = df_sorted.iloc[slot_idx]
            if bool(row["_is_qualified_scored"]):
                has_scored_slot = True
                weighted_sum += w * (float(row["performance_score"]) / 100.0)
                effective_weight_sum += w
            # else: occupied by unscored/low-sample player -> exclude weight (missing != weak)
        else:
            # Empty slot -> 0 contribution, weight kept in denominator (thin squad penalty)
            effective_weight_sum += w

    if not has_scored_slot or effective_weight_sum <= 0:
        return None, round(quantity, 4), None

    quality = weighted_sum / effective_weight_sum
    depth_score = 100.0 * (quantity_blend * quantity + quality_blend * quality)
    depth_score = max(0.0, min(100.0, depth_score))
    return round(depth_score, 2), round(quantity, 4), round(quality, 4)


def compute_age_risk(
    players_df: pd.DataFrame,
    ideal_depth: int,
    depth_weights: list[float],
    age_threshold: float,
) -> float:
    """Compute Age Risk (0-100): 100 * weight share of top-k players by minutes aged >= threshold."""
    if players_df.empty or ideal_depth <= 0:
        return 0.0

    k = min(ideal_depth, len(depth_weights), 3)
    raw_w = np.array(depth_weights[:k], dtype=float)
    raw_w = raw_w / np.sum(raw_w)

    df_sorted = players_df.copy()
    df_sorted["_sort_mins"] = pd.to_numeric(df_sorted["club_minutes"], errors="coerce").fillna(0.0)
    df_sorted["_sort_score"] = df_sorted["performance_score"].fillna(-1.0)
    df_sorted = df_sorted.sort_values(
        by=["_sort_mins", "_sort_score"], ascending=[False, False]
    ).head(k)

    risk_share = 0.0
    for idx, (_, row) in enumerate(df_sorted.iterrows()):
        age_val = row.get("age_at_snapshot")
        if pd.notna(age_val) and float(age_val) >= age_threshold:
            risk_share += float(raw_w[idx])

    return round(max(0.0, min(100.0, 100.0 * risk_share)), 2)


class SquadAnalyzer:
    """Analyzes squad strength, depth, age risk, and positional needs across PL clubs."""

    def __init__(
        self,
        squad_config: dict[str, Any],
        positions_config: dict[str, Any] | None = None,
        config_version: str = "v1.0",
    ) -> None:
        self.cfg = squad_config.get("squad", squad_config)
        self.config_version = config_version

        self.ideal_depth: dict[str, int] = self.cfg.get("ideal_depth", {})
        self.starter_slots: dict[str, int] = self.cfg.get("starter_slots", {})
        self.age_risk_threshold: dict[str, float] = self.cfg.get("age_risk_threshold", {})
        self.depth_weights: list[float] = list(self.cfg.get("depth_weights", [0.50, 0.30, 0.20]))

        blend = self.cfg.get("depth_blend", {"quantity": 0.4, "quality": 0.6})
        self.q_blend = float(blend.get("quantity", 0.4))
        self.qual_blend = float(blend.get("quality", 0.6))

        need_w = self.cfg.get(
            "need_weights",
            {"weakness": 0.35, "depth_risk": 0.25, "age_risk": 0.15, "performance_gap": 0.25},
        )
        self.w_weakness = float(need_w.get("weakness", 0.35))
        self.w_depth_risk = float(need_w.get("depth_risk", 0.25))
        self.w_age_risk = float(need_w.get("age_risk", 0.15))
        self.w_perf_gap = float(need_w.get("performance_gap", 0.25))

        self.target_percentile = float(self.cfg.get("target_percentile", 75))
        self.membership_min_minutes = int(self.cfg.get("membership_min_minutes", 0))

        self.pos_to_group = dict(POSITION_TO_GROUP)
        if positions_config and "position_groups" in positions_config:
            for grp_name, grp_meta in positions_config["position_groups"].items():
                for p in grp_meta.get("positions", []):
                    self.pos_to_group[p] = grp_name

    def analyze_league_squads(
        self,
        squad_df: pd.DataFrame,
        season: str = "2024-25",
    ) -> tuple[list[dict[str, Any]], pd.DataFrame]:
        """Compute positional needs and club summaries for all PL clubs in squad_df.

        Returns
        -------
        needs_rows: list[dict]
            Ready to persist into recruitment.squad_needs.
        club_summary_df: pd.DataFrame
            Club-level overview (squad_size, avg_age, strongest_pos, weakest_pos, top_need).
        """
        if squad_df.empty:
            return [], pd.DataFrame()

        clubs = (
            squad_df[["club_id", "club_name"]]
            .drop_duplicates()
            .sort_values("club_name")
            .to_dict("records")
        )

        # Stage 1: Compute per-(club, position) strength, depth, age risk, counts
        cell_metrics: list[dict[str, Any]] = []
        for club in clubs:
            cid = int(club["club_id"])
            cname = str(club["club_name"])
            c_df = squad_df[squad_df["club_id"] == cid]

            for pos in CANONICAL_POSITIONS:
                p_df = c_df[c_df["primary_position"] == pos]
                ideal = int(self.ideal_depth.get(pos, 2))
                starters = int(self.starter_slots.get(pos, 1))
                age_thresh = float(self.age_risk_threshold.get(pos, 32))

                strength = compute_position_strength(p_df, starter_slots=starters)
                depth_score, qty, qual = compute_depth_score(
                    p_df,
                    ideal_depth=ideal,
                    depth_weights=self.depth_weights,
                    quantity_blend=self.q_blend,
                    quality_blend=self.qual_blend,
                )
                age_risk = compute_age_risk(
                    p_df,
                    ideal_depth=ideal,
                    depth_weights=self.depth_weights,
                    age_threshold=age_thresh,
                )

                n_players = len(p_df)
                n_scored = int(
                    (
                        p_df["performance_score"].notna() & (~p_df["is_low_sample"].fillna(True))
                    ).sum()
                )
                data_limited = strength is None or depth_score is None

                cell_metrics.append(
                    {
                        "club_id": cid,
                        "club_name": cname,
                        "season": season,
                        "position_group": self.pos_to_group.get(pos, "DEF"),
                        "specific_position": pos,
                        "position_strength": strength,
                        "depth_score": depth_score,
                        "quantity_ratio": qty,
                        "quality_ratio": qual,
                        "age_risk": age_risk,
                        "n_players": n_players,
                        "n_scored": n_scored,
                        "ideal_depth": ideal,
                        "starter_slots": starters,
                        "data_limited": data_limited,
                    }
                )

        metrics_df = pd.DataFrame(cell_metrics)

        # Stage 2: League-wide comparisons per position (Weakness & Performance Gap)
        metrics_df["weakness"] = np.nan
        metrics_df["depth_risk"] = np.where(
            metrics_df["depth_score"].notna(),
            np.round(100.0 - metrics_df["depth_score"], 2),
            np.nan,
        )
        metrics_df["performance_gap"] = np.nan
        metrics_df["target_strength"] = np.nan
        metrics_df["need_score"] = np.nan

        for pos, grp in metrics_df.groupby("specific_position"):
            valid_mask = (~grp["data_limited"]) & grp["position_strength"].notna()
            valid_strengths = grp.loc[valid_mask, "position_strength"].astype(float)
            if valid_strengths.empty:
                continue

            # Target strength = target_percentile (default 75th) across PL clubs
            target_strength = float(np.percentile(valid_strengths.values, self.target_percentile))

            # Percentile rank (0-100) across valid PL clubs -> Weakness = 100 - pct_rank
            pct_ranks = valid_strengths.rank(pct=True, method="average") * 100.0
            weakness = np.round(100.0 - pct_ranks, 2)

            if target_strength > 0:
                perf_gap = np.round(
                    100.0 * np.maximum(0.0, target_strength - valid_strengths) / target_strength,
                    2,
                )
            else:
                perf_gap = pd.Series(0.0, index=valid_strengths.index)

            valid_idx = valid_strengths.index
            metrics_df.loc[valid_idx, "weakness"] = weakness
            metrics_df.loc[valid_idx, "performance_gap"] = perf_gap
            metrics_df.loc[valid_idx, "target_strength"] = round(target_strength, 2)

            # Final Need Score
            need_vals = (
                self.w_weakness * metrics_df.loc[valid_idx, "weakness"]
                + self.w_depth_risk * metrics_df.loc[valid_idx, "depth_risk"]
                + self.w_age_risk * metrics_df.loc[valid_idx, "age_risk"]
                + self.w_perf_gap * metrics_df.loc[valid_idx, "performance_gap"]
            )
            metrics_df.loc[valid_idx, "need_score"] = np.round(np.clip(need_vals, 0.0, 100.0), 2)

        # Stage 3: Assign recruitment priority per club (1 = highest need)
        needs_rows: list[dict[str, Any]] = []
        club_summaries: list[dict[str, Any]] = []

        for club in clubs:
            cid = int(club["club_id"])
            cname = str(club["club_name"])
            c_rows = metrics_df[metrics_df["club_id"] == cid].copy()

            # Rank non-data-limited positions by need_score desc
            scorable = c_rows[~c_rows["data_limited"]].sort_values(
                by=["need_score", "specific_position"], ascending=[False, True]
            )
            priority_map = {
                row["specific_position"]: rank_idx + 1
                for rank_idx, (_, row) in enumerate(scorable.iterrows())
            }

            for _, r in c_rows.iterrows():
                pos = str(r["specific_position"])
                is_dl = bool(r["data_limited"])
                priority = None if is_dl else priority_map.get(pos)
                need_sc = None if is_dl else float(r["need_score"])

                note = (
                    "Insufficient scored outfield players at position (or GK excluded in R1)"
                    if is_dl
                    else None
                )
                components = {
                    "position_strength": (
                        float(r["position_strength"]) if pd.notna(r["position_strength"]) else None
                    ),
                    "depth_score": (
                        float(r["depth_score"]) if pd.notna(r["depth_score"]) else None
                    ),
                    "quantity_ratio": float(r["quantity_ratio"]),
                    "quality_ratio": (
                        float(r["quality_ratio"]) if pd.notna(r["quality_ratio"]) else None
                    ),
                    "weakness": float(r["weakness"]) if pd.notna(r["weakness"]) else None,
                    "depth_risk": (float(r["depth_risk"]) if pd.notna(r["depth_risk"]) else None),
                    "age_risk": float(r["age_risk"]),
                    "performance_gap": (
                        float(r["performance_gap"]) if pd.notna(r["performance_gap"]) else None
                    ),
                    "target_strength": (
                        float(r["target_strength"]) if pd.notna(r["target_strength"]) else None
                    ),
                    "n_players": int(r["n_players"]),
                    "n_scored": int(r["n_scored"]),
                    "ideal_depth": int(r["ideal_depth"]),
                    "starter_slots": int(r["starter_slots"]),
                }

                needs_rows.append(
                    {
                        "club_id": cid,
                        "season": season,
                        "position_group": str(r["position_group"]),
                        "specific_position": pos,
                        "priority": priority,
                        "need_score": need_sc,
                        "components_json": components,
                        "config_version": self.config_version,
                        "data_limited": is_dl,
                        "notes": note,
                    }
                )

            # Build Club Summary row
            c_squad = squad_df[squad_df["club_id"] == cid]
            avg_age = (
                round(float(c_squad["age_at_snapshot"].dropna().mean()), 2)
                if not c_squad["age_at_snapshot"].dropna().empty
                else None
            )
            valid_strength_rows = c_rows[c_rows["position_strength"].notna()].sort_values(
                "position_strength", ascending=False
            )
            strongest_pos = (
                f"{valid_strength_rows.iloc[0]['specific_position']} ({valid_strength_rows.iloc[0]['position_strength']:.1f})"
                if not valid_strength_rows.empty
                else "N/A"
            )
            weakest_pos = (
                f"{valid_strength_rows.iloc[-1]['specific_position']} ({valid_strength_rows.iloc[-1]['position_strength']:.1f})"
                if not valid_strength_rows.empty
                else "N/A"
            )
            top_need = (
                f"{scorable.iloc[0]['specific_position']} ({scorable.iloc[0]['need_score']:.1f})"
                if not scorable.empty
                else "N/A"
            )
            second_need = (
                f"{scorable.iloc[1]['specific_position']} ({scorable.iloc[1]['need_score']:.1f})"
                if len(scorable) >= 2
                else "N/A"
            )
            dl_positions = c_rows[c_rows["data_limited"]]["specific_position"].tolist()

            club_summaries.append(
                {
                    "club_id": cid,
                    "club_name": cname,
                    "squad_size": len(c_squad),
                    "avg_age": avg_age,
                    "strongest_pos": strongest_pos,
                    "weakest_pos": weakest_pos,
                    "top_need": top_need,
                    "second_need": second_need,
                    "data_limited_positions": ", ".join(dl_positions),
                }
            )

        return needs_rows, pd.DataFrame(club_summaries)
