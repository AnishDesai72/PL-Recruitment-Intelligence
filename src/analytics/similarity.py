"""
src/analytics/similarity.py
===========================
Cosine similarity engine for the Premier League Recruitment Intelligence Platform.

Conforms to PROJECT_CONTEXT.md Section 8.3 & 10.3:
- Uses only position-relevant features whose non-null coverage >= min_feature_coverage (0.90)
  within the position pool.
- Standardizes (z-score) complete-case vectors within the position pool.
- Computes pairwise cosine similarity across all five leagues.
- Persists top 25 neighbors per anchor player per season in player_similarity
  (method='cosine_knn', pinned to a registered similarity model_version).
- Provides pairwise standardized explanation (3 closest features, 3 most differing features).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

from src.analytics.features import resolve_feature_col

logger = logging.getLogger(__name__)

OUTFIELD_POSITIONS = ["CB", "FB", "DM", "CM", "AM", "W", "ST"]


def select_covered_features(
    df: pd.DataFrame,
    candidate_features: list[str],
    min_coverage: float = 0.90,
) -> tuple[list[str], list[str]]:
    """Return (logical_feature_names, resolved_column_names) with coverage >= min_coverage."""
    if df.empty:
        return [], []

    logical_feats: list[str] = []
    resolved_cols: list[str] = []
    for feat in candidate_features:
        col = resolve_feature_col(feat, df.columns)
        if col is None:
            continue
        cov = float(df[col].notna().mean())
        if cov >= min_coverage:
            logical_feats.append(feat)
            resolved_cols.append(col)
    return logical_feats, resolved_cols


def explain_pair_by_zscore(
    z_anchor: np.ndarray,
    z_candidate: np.ndarray,
    feature_names: list[str],
    top_n: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Identify top-N closest and top-N most differing features by |z_anchor - z_candidate|."""
    diffs = []
    for i, fname in enumerate(feature_names):
        za = float(z_anchor[i])
        zc = float(z_candidate[i])
        diffs.append(
            {
                "feature": fname,
                "anchor_z": round(za, 2),
                "candidate_z": round(zc, 2),
                "abs_diff": round(abs(za - zc), 3),
            }
        )

    sorted_diffs = sorted(diffs, key=lambda d: d["abs_diff"])
    closest = sorted_diffs[:top_n]
    differing = (
        list(reversed(sorted_diffs[-top_n:]))
        if len(sorted_diffs) >= top_n
        else list(reversed(sorted_diffs))
    )
    return closest, differing


class SimilarityEngine:
    """Computes cosine-kNN player similarity per primary position pool."""

    def __init__(
        self,
        features_config: dict[str, Any],
        settings_config: dict[str, Any],
        model_version: str = "sim_cosine_v1.0",
        top_k: int = 25,
    ) -> None:
        self.features_cfg = features_config.get("features", {})
        scouting_cfg = settings_config.get("scouting", {})
        self.min_minutes = int(scouting_cfg.get("min_minutes", 450))
        self.min_coverage = float(scouting_cfg.get("min_feature_coverage", 0.90))
        self.model_version = model_version
        self.top_k = top_k

    def compute_position_similarity(
        self,
        features_df: pd.DataFrame,
        season: str = "2024-25",
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Compute top-K cosine similarity rows per anchor player across all outfield positions.

        Returns
        -------
        similarity_rows: list[dict]
            Rows ready for recruitment.player_similarity.
        summary_metrics: dict
            Per-position coverage, pool size, and skipped low-data player counts.
        """
        if features_df.empty:
            return [], {}

        qualified = features_df[
            features_df["primary_position"].isin(OUTFIELD_POSITIONS)
            & (features_df["minutes"] >= self.min_minutes)
        ].copy()

        all_rows: list[dict[str, Any]] = []
        pos_metrics: dict[str, Any] = {}

        for pos in OUTFIELD_POSITIONS:
            pos_df = qualified[qualified["primary_position"] == pos].copy()
            pos_feat_cfg = self.features_cfg.get(pos, {})
            candidate_feats = list(pos_feat_cfg.keys())

            logical_feats, resolved_cols = select_covered_features(
                pos_df, candidate_feats, min_coverage=self.min_coverage
            )
            if not resolved_cols:
                logger.warning(
                    "Position %s has no features meeting %.0f%% coverage",
                    pos,
                    self.min_coverage * 100,
                )
                continue

            complete_df = pos_df.dropna(subset=resolved_cols).reset_index(drop=True)
            n_total = len(pos_df)
            n_complete = len(complete_df)

            if n_complete < 2:
                logger.warning(
                    "Position %s has fewer than 2 complete-case players (%d)", pos, n_complete
                )
                continue

            X = complete_df[resolved_cols].astype(float).values
            scaler = StandardScaler()
            Z = scaler.fit_transform(X)

            sim_matrix = cosine_similarity(Z)
            sim_matrix = np.clip(sim_matrix, 0.0, 1.0)

            player_ids = complete_df["player_id"].astype(int).values
            k = min(self.top_k, n_complete - 1)

            for i in range(n_complete):
                anchor_pid = int(player_ids[i])
                sims = sim_matrix[i].copy()
                sims[i] = -1.0  # exclude self

                # Indices of top-K highest similarity scores
                top_indices = np.argsort(sims)[::-1][:k]
                for rank_idx, j in enumerate(top_indices, start=1):
                    sim_val = round(float(sims[j]), 4)
                    all_rows.append(
                        {
                            "player_id": anchor_pid,
                            "similar_player_id": int(player_ids[j]),
                            "season": season,
                            "similarity_score": sim_val,
                            "rank": rank_idx,
                            "method": "cosine_knn",
                            "model_version": self.model_version,
                        }
                    )

            pos_metrics[pos] = {
                "qualified_players": n_total,
                "complete_case_players": n_complete,
                "excluded_incomplete": n_total - n_complete,
                "features_used": logical_feats,
                "neighbors_per_anchor": k,
            }

        return all_rows, pos_metrics

    def explain_neighbors_in_memory(
        self,
        features_df: pd.DataFrame,
        anchor_player_id: int,
        same_position_only: bool = True,
        top_n: int = 10,
    ) -> dict[str, Any]:
        """Compute live similarity and feature-delta explanations (3 closest / 3 most different)."""
        anchor_rows = features_df[features_df["player_id"] == anchor_player_id]
        if anchor_rows.empty:
            return {"status": "not_found", "neighbors": []}

        anchor_row = anchor_rows.iloc[0]
        pos = str(anchor_row["primary_position"])
        if pos not in self.features_cfg:
            return {"status": "unsupported_position", "neighbors": []}

        pool = features_df[features_df["minutes"] >= self.min_minutes].copy()
        if same_position_only:
            pool = pool[pool["primary_position"] == pos].copy()
        else:
            pool = pool[pool["primary_position"].isin(OUTFIELD_POSITIONS)].copy()

        # Always keep anchor in pool for standardization/vector comparison if complete-case
        if anchor_player_id not in set(pool["player_id"]):
            pool = pd.concat([pool, anchor_rows], ignore_index=True)

        candidate_feats = list(self.features_cfg[pos].keys())
        logical_feats, resolved_cols = select_covered_features(
            pool, candidate_feats, min_coverage=self.min_coverage
        )
        if not resolved_cols:
            return {"status": "insufficient_feature_coverage", "neighbors": []}

        # Check anchor completeness
        if anchor_rows[resolved_cols].isna().any(axis=None):
            return {"status": "insufficient_data_for_similarity", "neighbors": []}

        complete = pool.dropna(subset=resolved_cols).reset_index(drop=True)
        anchor_idx_list = complete.index[complete["player_id"] == anchor_player_id].tolist()
        if not anchor_idx_list or len(complete) < 2:
            return {"status": "insufficient_data_for_similarity", "neighbors": []}

        a_idx = anchor_idx_list[0]
        X = complete[resolved_cols].astype(float).values
        Z = StandardScaler().fit_transform(X)
        sims = np.clip(cosine_similarity(Z[[a_idx]], Z)[0], 0.0, 1.0)
        sims[a_idx] = -1.0

        top_idx = np.argsort(sims)[::-1][:top_n]
        neighbors = []
        for rank_num, j in enumerate(top_idx, start=1):
            closest, differing = explain_pair_by_zscore(Z[a_idx], Z[j], logical_feats, top_n=3)
            r = complete.iloc[j]
            neighbors.append(
                {
                    "rank": rank_num,
                    "player_id": int(r["player_id"]),
                    "full_name": r["full_name"],
                    "primary_position": r["primary_position"],
                    "club_name": r.get("primary_club_name"),
                    "league_name": r.get("primary_league_name"),
                    "minutes": int(r["minutes"]),
                    "similarity_score": round(float(sims[j]), 4),
                    "closest_features": closest,
                    "differing_features": differing,
                }
            )

        return {
            "status": "ok",
            "features_used": logical_feats,
            "neighbors": neighbors,
        }
