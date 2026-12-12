"""
src/analytics/recruitment.py
============================
Recruitment Scoring and Shortlisting Engine (Prompt 11 / P5).

Conforms to PROJECT_CONTEXT.md Section 10.7 & 10.8:
- Filters eligible candidates: outfield primary position, minutes >= min_minutes,
  confidence != 'low' (configurable), reference_value & acquisition cost present,
  not in target club's product-season squad_membership, in tracked Big-5 leagues.
- Computes 0–100 components:
  * Performance: candidate's primary-position performance_score
  * Value: 0.5 * Undervaluation_pct_rank + 0.5 * Efficiency_pct_rank (within primary_position)
    where Undervaluation clips value_delta_pct to [-100, +300]
    and Efficiency = performance_score / log10(1 + max(cost, cost_floor) / 1e6)
  * Age Fit: 100 within [age_min, age_max], linear decay to 0 over decay_years outside
  * Position Need: club need_score * position_match_factor (NULL if data-limited)
  * Similarity: cosine similarity * 100 if reference_player provided, else NULL
  * Role Fit: NULL in Release 1; populated in Release 2
- Omits NULL components and renormalizes remaining weights to sum to 1.0,
  returning overall_score in [0, 100], weights_json, and human-readable breakdown.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

OUTFIELD_POSITIONS = {"CB", "FB", "DM", "CM", "AM", "W", "ST"}


def compute_age_fit_score(
    age: float | None,
    age_min: float = 18.0,
    age_max: float = 32.0,
    decay_years: float = 4.0,
) -> float | None:
    """100 inside [age_min, age_max]; linear decay to 0 over decay_years outside."""
    if age is None or pd.isna(age):
        return None
    a = float(age)
    if age_min <= a <= age_max:
        return 100.0
    dist = (age_min - a) if a < age_min else (a - age_max)
    if decay_years <= 0:
        return 0.0
    score = 100.0 * max(0.0, 1.0 - dist / float(decay_years))
    return round(score, 2)


def compute_raw_efficiency(
    performance_score: float,
    cost_eur: float,
    cost_floor_eur: float = 2_000_000.0,
) -> float:
    """Compute raw cost-efficiency ratio: perf / log10(1 + max(cost, floor) / 1e6)."""
    denom = float(np.log10(1.0 + max(float(cost_eur), float(cost_floor_eur)) / 1_000_000.0))
    if denom <= 0:
        return 0.0
    return float(performance_score) / denom


def compute_weighted_overall_score(
    components: dict[str, float | None],
    base_weights: dict[str, float],
) -> tuple[float, dict[str, float]]:
    """Renormalize weights over non-null components and compute overall score in [0, 100]."""
    active = {k: v for k, v in components.items() if v is not None and base_weights.get(k, 0.0) > 0}
    if not active:
        return 0.0, {}

    total_w = sum(base_weights[k] for k in active)
    if total_w <= 0:
        return 0.0, {}

    effective_weights = {k: round(base_weights[k] / total_w, 4) for k in active}
    raw_score = sum((base_weights[k] / total_w) * float(active[k]) for k in active)
    return round(max(0.0, min(100.0, raw_score)), 2), effective_weights


def format_score_breakdown(
    components: dict[str, float | None],
    effective_weights: dict[str, float],
    overall_score: float,
) -> str:
    """Format exact transparent breakdown e.g. 'Performance 28.0/35.7 · Value 20.1/28.6 · Total 82.4/100'."""
    labels = {
        "performance": "Performance",
        "role_fit": "Role",
        "value": "Value",
        "need": "Need",
        "age": "Age",
        "similarity": "Similarity",
    }
    parts: list[str] = []
    for k in ["performance", "role_fit", "value", "need", "age", "similarity"]:
        val = components.get(k)
        w = effective_weights.get(k)
        if val is not None and w is not None:
            pts = round(float(val) * float(w), 1)
            max_pts = round(100.0 * float(w), 1)
            parts.append(f"{labels[k]} {pts:.1f}/{max_pts:.1f}")
    parts.append(f"Total {overall_score:.1f}/100")
    return " · ".join(parts)


class RecruitmentScorer:
    """Filters, computes component scores, and ranks candidates for PL clubs."""

    def __init__(
        self,
        recruitment_config: dict[str, Any],
        settings_config: dict[str, Any],
        config_version: str = "v1.0",
    ) -> None:
        self.cfg = recruitment_config.get("recruitment", {})
        self.scouting_cfg = settings_config.get("scouting", {})
        self.config_version = config_version

        self.base_weights: dict[str, float] = {
            k: float(v) for k, v in self.cfg.get("weights", {}).items()
        }
        v_split = self.cfg.get("value_split", {})
        self.w_underval = float(v_split.get("undervaluation", 0.5))
        self.w_efficiency = float(v_split.get("efficiency", 0.5))
        self.cost_floor_eur = float(self.cfg.get("cost_floor_eur", 2_000_000.0))
        self.fee_premium = float(self.cfg.get("fee_premium", 1.0))

        age_cfg = self.cfg.get("age", {})
        self.default_age_min = float(age_cfg.get("min", 18))
        self.default_age_max = float(age_cfg.get("max", 32))
        self.age_decay_years = float(age_cfg.get("decay_years", 4))

        pm_cfg = self.cfg.get("position_match_factor", {})
        self.same_primary_factor = float(pm_cfg.get("same_primary", 1.0))
        self.same_group_factor = float(pm_cfg.get("same_group", 0.5))

        self.exclude_low_conf_default = bool(self.cfg.get("exclude_low_confidence", True))
        self.default_min_minutes = int(self.scouting_cfg.get("min_minutes", 450))

    def prepare_position_value_scores(self, pool_df: pd.DataFrame) -> pd.DataFrame:
        """Compute candidate acquisition_cost_eur, undervaluation_pct_rank, efficiency_pct_rank, and value_score."""
        if pool_df.empty:
            return pool_df.copy()

        df = pool_df.copy()

        # Acquisition cost = latest TM market value * fee_premium (Section 6 rule 5)
        df["acquisition_cost_eur"] = (
            pd.to_numeric(df["latest_market_value_eur"], errors="coerce") * self.fee_premium
        )

        # Clip value_delta_pct to [-100, +300]
        df["_clipped_delta_pct"] = pd.to_numeric(df["value_delta_pct"], errors="coerce").clip(
            lower=-100.0, upper=300.0
        )

        # Raw efficiency ratio
        df["_raw_efficiency"] = [
            (
                compute_raw_efficiency(float(perf), float(cost), self.cost_floor_eur)
                if (pd.notna(perf) and pd.notna(cost) and cost > 0)
                else np.nan
            )
            for perf, cost in zip(df["performance_score"], df["acquisition_cost_eur"])
        ]

        # Within primary_position percentile ranks (0–100)
        df["undervaluation_score"] = np.nan
        df["efficiency_score"] = np.nan
        df["value_score"] = np.nan

        for _pos, grp in df.groupby("primary_position"):
            idx = grp.index
            u_mask = grp["_clipped_delta_pct"].notna()
            e_mask = grp["_raw_efficiency"].notna()
            if u_mask.any():
                df.loc[idx[u_mask], "undervaluation_score"] = (
                    grp.loc[u_mask, "_clipped_delta_pct"].rank(pct=True, method="average") * 100.0
                )
            if e_mask.any():
                df.loc[idx[e_mask], "efficiency_score"] = (
                    grp.loc[e_mask, "_raw_efficiency"].rank(pct=True, method="average") * 100.0
                )

        both_mask = df["undervaluation_score"].notna() & df["efficiency_score"].notna()
        df.loc[both_mask, "value_score"] = np.round(
            self.w_underval * df.loc[both_mask, "undervaluation_score"]
            + self.w_efficiency * df.loc[both_mask, "efficiency_score"],
            2,
        )

        return df

    def score_candidates_for_club(
        self,
        prepared_pool_df: pd.DataFrame,
        target_club_id: int,
        club_roster_ids: set[int],
        club_needs_df: pd.DataFrame,
        season: str = "2024-25",
        target_positions: list[str] | None = None,
        budget_eur: float | None = None,
        min_minutes: int | None = None,
        age_min: float | None = None,
        age_max: float | None = None,
        min_performance: float | None = None,
        exclude_low_confidence: bool | None = None,
        similarity_map: dict[int, float] | None = None,
        role_fit_map: dict[int, float] | None = None,
        excluded_player_ids: set[int] | None = None,
    ) -> pd.DataFrame:
        """Filter eligible candidates and compute decomposable recruitment scores for a PL club."""
        if prepared_pool_df.empty:
            return pd.DataFrame()

        min_min = min_minutes if min_minutes is not None else self.default_min_minutes
        a_min = age_min if age_min is not None else self.default_age_min
        a_max = age_max if age_max is not None else self.default_age_max
        excl_low = (
            exclude_low_confidence
            if exclude_low_confidence is not None
            else self.exclude_low_conf_default
        )

        # Eligibility filtering (Section 10.7)
        mask = (
            prepared_pool_df["primary_position"].isin(OUTFIELD_POSITIONS)
            & (prepared_pool_df["minutes_total"] >= min_min)
            & prepared_pool_df["reference_value_eur"].notna()
            & (prepared_pool_df["reference_value_eur"] > 0)
            & prepared_pool_df["acquisition_cost_eur"].notna()
            & (prepared_pool_df["acquisition_cost_eur"] > 0)
            & (~prepared_pool_df["player_id"].isin(club_roster_ids))
        )
        if excl_low:
            mask &= prepared_pool_df["confidence_level"] != "low"

        if target_positions:
            # Allow same position or same position group when explicitly targeting positions
            pos_groups = set(
                prepared_pool_df.loc[
                    prepared_pool_df["primary_position"].isin(target_positions), "position_group"
                ]
            )
            mask &= prepared_pool_df["primary_position"].isin(target_positions) | prepared_pool_df[
                "position_group"
            ].isin(pos_groups)

        if budget_eur is not None:
            mask &= prepared_pool_df["acquisition_cost_eur"] <= budget_eur
        if min_performance is not None:
            mask &= prepared_pool_df["performance_score"] >= min_performance
        if excluded_player_ids:
            mask &= ~prepared_pool_df["player_id"].isin(excluded_player_ids)

        candidates = prepared_pool_df[mask].copy()
        if candidates.empty:
            return pd.DataFrame()

        # Build club need lookup {specific_position: (need_score, data_limited)}
        c_needs = club_needs_df[club_needs_df["club_id"] == target_club_id]
        need_lookup: dict[str, tuple[float | None, bool]] = {}
        for _, nr in c_needs.iterrows():
            pos = str(nr["specific_position"])
            is_dl = bool(nr["data_limited"])
            sc = None if is_dl or pd.isna(nr["need_score"]) else float(nr["need_score"])
            need_lookup[pos] = (sc, is_dl)

        results: list[dict[str, Any]] = []
        target_pos_set = set(target_positions) if target_positions else None

        for _, row in candidates.iterrows():
            pid = int(row["player_id"])
            pos = str(row["primary_position"])

            perf_sc = round(float(row["performance_score"]), 2)
            val_sc = round(float(row["value_score"]), 2) if pd.notna(row["value_score"]) else None
            age_sc = compute_age_fit_score(
                row.get("age_at_snapshot"), a_min, a_max, self.age_decay_years
            )

            # Position Need score * match factor (1.0 exact primary match; 0.5 same group)
            raw_need, is_dl = need_lookup.get(pos, (None, True))
            if raw_need is None or is_dl:
                need_sc = None
            else:
                if target_pos_set is not None and pos not in target_pos_set:
                    match_factor = self.same_group_factor
                else:
                    match_factor = self.same_primary_factor
                need_sc = round(max(0.0, min(100.0, raw_need * match_factor)), 2)

            sim_sc = (
                round(max(0.0, min(100.0, float(similarity_map[pid]) * 100.0)), 2)
                if (similarity_map and pid in similarity_map)
                else None
            )
            role_sc = (
                round(max(0.0, min(100.0, float(role_fit_map[pid]))), 2)
                if (role_fit_map and pid in role_fit_map)
                else None
            )

            comp_dict: dict[str, float | None] = {
                "performance": perf_sc,
                "role_fit": role_sc,
                "value": val_sc,
                "need": need_sc,
                "age": age_sc,
                "similarity": sim_sc,
            }
            overall_sc, eff_weights = compute_weighted_overall_score(comp_dict, self.base_weights)
            breakdown = format_score_breakdown(comp_dict, eff_weights, overall_sc)

            results.append(
                {
                    "target_club_id": int(target_club_id),
                    "candidate_player_id": pid,
                    "full_name": row["full_name"],
                    "primary_position": pos,
                    "position_group": row["position_group"],
                    "current_club": row["primary_club_name"],
                    "current_league": row["primary_league_name"],
                    "age_at_snapshot": row.get("age_at_snapshot"),
                    "minutes_total": int(row["minutes_total"]),
                    "season": season,
                    "performance_score": perf_sc,
                    "role_fit_score": role_sc,
                    "similarity_score": sim_sc,
                    "value_score": val_sc,
                    "age_fit_score": age_sc,
                    "need_score": need_sc,
                    "overall_score": overall_sc,
                    "confidence_level": str(row["confidence_level"]),
                    "config_version": self.config_version,
                    "weights_json": eff_weights,
                    "model_version": str(row["valuation_model_version"]),
                    "acquisition_cost_eur": float(row["acquisition_cost_eur"]),
                    "reference_value_eur": float(row["reference_value_eur"]),
                    "model_value_eur": float(row["model_value_eur"]),
                    "value_delta_pct": (
                        float(row["value_delta_pct"]) if pd.notna(row["value_delta_pct"]) else None
                    ),
                    "cluster_name": row.get("cluster_name"),
                    "breakdown": breakdown,
                }
            )

        res_df = (
            pd.DataFrame(results)
            .sort_values(by="overall_score", ascending=False)
            .reset_index(drop=True)
        )
        return res_df
