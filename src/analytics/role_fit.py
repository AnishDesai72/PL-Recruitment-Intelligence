"""
src/analytics/role_fit.py
=========================
Role Fit Engine (Release 2 — Prompt 14 / P8).

Conforms to PROJECT_CONTEXT.md Section 10.6:
- Roles and weights live in config/roles.yaml (weights sum to 1.0).
- A role is ENABLED ONLY if every weighted feature meets min_feature_coverage (0.90)
  within that role's eligible position pool; unsupported roles (e.g. Pressing Forward
  without pressures data) are cleanly disabled, never approximated.
- Role Fit Score (0–100) = Σ (feature_percentile * role_weight) evaluated within the
  role's eligible position pool among qualified players (minutes >= min_minutes).
- Always reports strongest and weakest contributing attributes for every scored player.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.analytics.features import resolve_feature_col
from src.analytics.scoring import compute_series_percentiles

logger = logging.getLogger(__name__)


@dataclass
class RoleAvailability:
    role_key: str
    label: str
    positions: list[str]
    description: str
    enabled: bool
    feature_coverage: dict[str, float]
    missing_or_low_coverage_features: list[str]
    disabled_reason: str | None = None


class RoleFitEngine:
    """Checks role feature coverage gating and scores players on enabled tactical roles."""

    def __init__(
        self,
        roles_config: dict[str, Any],
        settings_config: dict[str, Any],
    ) -> None:
        self.roles_cfg: dict[str, Any] = roles_config.get("roles", {})
        scouting_cfg = settings_config.get("scouting", {})
        self.min_minutes = int(scouting_cfg.get("min_minutes", 450))
        self.min_coverage = float(scouting_cfg.get("min_feature_coverage", 0.90))

    def evaluate_role_availability(self, features_df: pd.DataFrame) -> dict[str, RoleAvailability]:
        """Inspect coverage for every role across its eligible position pool."""
        avail: dict[str, RoleAvailability] = {}
        for role_key, r_cfg in self.roles_cfg.items():
            positions = list(r_cfg.get("positions", []))
            weights = r_cfg.get("weights", {})
            pool = features_df[
                features_df["primary_position"].isin(positions)
                & (features_df["minutes"] >= self.min_minutes)
            ]

            cov_map: dict[str, float] = {}
            bad_feats: list[str] = []

            for feat in weights:
                col = resolve_feature_col(feat, pool.columns)
                if col is None or pool.empty:
                    cov = 0.0
                else:
                    cov = round(float(pool[col].notna().mean()), 4)
                cov_map[feat] = cov
                if cov < self.min_coverage:
                    bad_feats.append(f"{feat} ({cov*100:.1f}% < {self.min_coverage*100:.0f}%)")

            enabled = len(bad_feats) == 0 and not pool.empty
            reason = (
                f"Disabled: insufficient coverage for {', '.join(bad_feats)}"
                if not enabled
                else None
            )
            avail[role_key] = RoleAvailability(
                role_key=role_key,
                label=str(r_cfg.get("label", role_key)),
                positions=positions,
                description=str(r_cfg.get("description", "")),
                enabled=enabled,
                feature_coverage=cov_map,
                missing_or_low_coverage_features=bad_feats,
                disabled_reason=reason,
            )
        return avail

    def score_role(
        self,
        features_df: pd.DataFrame,
        role_key: str,
    ) -> tuple[RoleAvailability, pd.DataFrame]:
        """Compute role_fit_score (0–100) and attribute breakdowns for an enabled role."""
        if role_key not in self.roles_cfg:
            raise ValueError(f"Unknown role key: {role_key}")

        avail = self.evaluate_role_availability(features_df)[role_key]
        if not avail.enabled:
            return avail, pd.DataFrame()

        r_cfg = self.roles_cfg[role_key]
        weights_cfg = r_cfg["weights"]
        pool = features_df[features_df["primary_position"].isin(avail.positions)].copy()
        qualified_mask = pool["minutes"] >= self.min_minutes

        # Compute pooled percentiles within the role's eligible position pool
        pct_cols: dict[str, pd.Series] = {}
        resolved_cols: dict[str, str] = {}
        for feat, meta in weights_cfg.items():
            col = resolve_feature_col(feat, pool.columns)
            if col is None:
                return avail, pd.DataFrame()
            resolved_cols[feat] = col
            pct_cols[feat] = compute_series_percentiles(
                pool[col],
                qualified_mask,
                higher_is_better=bool(meta.get("higher_is_better", True)),
            )

        rows: list[dict[str, Any]] = []
        for idx, row in pool.iterrows():
            if not qualified_mask.loc[idx]:
                continue

            total_w = 0.0
            weighted_sum = 0.0
            attr_pcts: dict[str, float] = {}
            missing_any = False

            for feat, meta in weights_cfg.items():
                p_val = pct_cols[feat].loc[idx]
                w = float(meta["weight"])
                if pd.isna(p_val):
                    missing_any = True
                    break
                attr_pcts[feat] = round(float(p_val), 1)
                weighted_sum += w * float(p_val)
                total_w += w

            if missing_any or total_w <= 0:
                continue

            role_fit_score = round(weighted_sum / total_w, 2)
            sorted_attrs = sorted(attr_pcts.items(), key=lambda x: x[1], reverse=True)
            strongest_2 = ", ".join([f"{k} ({v:.0f}th)" for k, v in sorted_attrs[:2]])
            weakest_2 = ", ".join([f"{k} ({v:.0f}th)" for k, v in sorted_attrs[-2:]])

            rows.append(
                {
                    "player_id": int(row["player_id"]),
                    "full_name": row["full_name"],
                    "primary_position": row["primary_position"],
                    "primary_club_name": row.get("primary_club_name"),
                    "primary_league_name": row.get("primary_league_name"),
                    "age": row.get("age"),
                    "minutes": int(row["minutes"]),
                    "role_key": role_key,
                    "role_label": avail.label,
                    "role_fit_score": role_fit_score,
                    "strongest_attributes": strongest_2,
                    "weakest_attributes": weakest_2,
                    "attribute_percentiles": attr_pcts,
                }
            )

        res_df = (
            pd.DataFrame(rows)
            .sort_values(by="role_fit_score", ascending=False)
            .reset_index(drop=True)
        )
        return avail, res_df
