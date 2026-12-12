"""
src/analytics/clustering.py
===========================
K-Means player archetype clustering engine for the Premier League Recruitment
Intelligence Platform.

Conforms to PROJECT_CONTEXT.md Section 8.3 & 10.3:
- Clustered per primary position (CB, FB, DM, CM, AM, W, ST; GK excluded D8).
- Eligible players (minutes >= min_minutes) with complete-case position features
  meeting min_feature_coverage (0.90), standardized with StandardScaler.
- Evaluates K-Means across K in {3..8} recording silhouette score, inertia (elbow),
  and minimum cluster size.
- Selects interpretable K with balanced cluster sizes, inspects centroids, and maps
  labels via config/cluster_labels.yaml keyed by (model_version, position, cluster_label).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.analytics.similarity import OUTFIELD_POSITIONS, select_covered_features

logger = logging.getLogger(__name__)


@dataclass
class KMeansCandidateEval:
    k: int
    silhouette: float
    inertia: float
    min_cluster_size: int
    cluster_sizes: list[int]


def _auto_name_archetype(position: str, centroid_z: dict[str, float], cluster_idx: int) -> str:
    """Derive a concise, descriptive football archetype name from z-score centroid peaks."""
    sorted_feats = sorted(centroid_z.items(), key=lambda x: x[1], reverse=True)
    top_feat, top_val = sorted_feats[0]
    second_feat, second_val = sorted_feats[1] if len(sorted_feats) > 1 else ("", 0.0)

    # Map z-score trait pairs to football archetype vocabulary per position
    if position == "ST":
        if top_feat in ("aerial_duels_won",) and top_val > 0.3:
            return "Aerial Target Forward"
        if centroid_z.get("xa", 0) > 0.4 and centroid_z.get("key_passes", 0) > 0.4:
            return "Link-Up Creator Forward"
        if centroid_z.get("npxg", 0) > 0.5 and centroid_z.get("shots_total", 0) > 0.4:
            return "High-Volume Poacher"
        if centroid_z.get("dribbles_completed", 0) > 0.4:
            return "Mobile Dribbling Striker"
        if top_val < 0.0:
            return "Low-Touch Rotation Striker"
        return f"Balanced Forward ({top_feat.replace('_', ' ')})"

    if position == "W":
        if centroid_z.get("crosses_completed", 0) > 0.5 and centroid_z.get("key_passes", 0) > 0.3:
            return "Touchline Cross Provider"
        if centroid_z.get("npxg", 0) > 0.5 and centroid_z.get("xg_chain", 0) > 0.4:
            return "Inside Goal-Scoring Winger"
        if centroid_z.get("dribbles_completed", 0) > 0.5:
            return "1v1 Dribble Specialist"
        if top_val < 0.0:
            return "Conservative Support Winger"
        return f"Balanced Winger ({top_feat.replace('_', ' ')})"

    if position == "AM":
        if centroid_z.get("npxg", 0) > 0.5 and centroid_z.get("xg_chain", 0) > 0.4:
            return "Shadow Striker / Goal Threat"
        if centroid_z.get("xa", 0) > 0.4 and centroid_z.get("key_passes", 0) > 0.4:
            return "Final-Third Chance Creator"
        if centroid_z.get("dribbles_completed", 0) > 0.4:
            return "Ball-Carrying Playmaker"
        if top_val < 0.0:
            return "Utility Attacking Midfielder"
        return f"Connector Playmaker ({top_feat.replace('_', ' ')})"

    if position == "CM":
        if centroid_z.get("tackles_won", 0) > 0.4 and centroid_z.get("interceptions", 0) > 0.4:
            return "Box-to-Box Ball-Winner"
        if centroid_z.get("key_passes", 0) > 0.4 and centroid_z.get("xg_buildup", 0) > 0.3:
            return "Creative Tempo Midfielder"
        if centroid_z.get("pass_completion_pct", 0) > 0.5 and centroid_z.get("xg_buildup", 0) > 0.3:
            return "Deep Metronome Controller"
        if centroid_z.get("dribbles_completed", 0) > 0.4:
            return "Ball-Carrying Engine"
        if top_val < 0.0:
            return "Low-Volume Utility CM"
        return "All-Round Central Midfielder"

    if position == "DM":
        if centroid_z.get("tackles_won", 0) > 0.4 and centroid_z.get("interceptions", 0) > 0.4:
            return "Destroyer / Ball-Winner"
        if centroid_z.get("pass_completion_pct", 0) > 0.5 and centroid_z.get("xg_buildup", 0) > 0.4:
            return "Deep-Lying Playmaker"
        if centroid_z.get("aerial_duels_won", 0) > 0.5:
            return "Physical Aerial Anchor"
        if top_val < 0.0:
            return "Positional Screening Six"
        return "Balanced Holding Midfielder"

    if position == "FB":
        if centroid_z.get("crosses_completed", 0) > 0.4 and centroid_z.get("key_passes", 0) > 0.4:
            return "Attacking Overlapping Wing-Back"
        if centroid_z.get("tackles_won", 0) > 0.4 and centroid_z.get("interceptions", 0) > 0.4:
            return "Defensive Duel Full-Back"
        if centroid_z.get("xg_buildup", 0) > 0.4:
            return "Inverted / Build-Up Full-Back"
        if top_val < 0.0:
            return "Stay-At-Home Full-Back"
        return "Balanced Two-Way Full-Back"

    if position == "CB":
        if centroid_z.get("pass_completion_pct", 0) > 0.5:
            return "Ball-Playing Centre-Back"
        if (
            centroid_z.get("aerial_duels_won", 0) > 0.4
            and centroid_z.get("aerial_win_pct", 0) > 0.3
        ):
            return "Aerial Stopper Centre-Back"
        if centroid_z.get("clearances", 0) > 0.4 and centroid_z.get("blocks", 0) > 0.4:
            return "Low-Block Box Defender"
        if centroid_z.get("tackles_won", 0) > 0.4 and centroid_z.get("interceptions", 0) > 0.4:
            return "Front-Foot Aggressive Stopper"
        return f"Balanced Centre-Back ({top_feat.replace('_', ' ')})"

    return f"Cluster {cluster_idx} (unlabeled)"


class ClusteringEngine:
    """Fits per-position K-Means player archetypes with K selection diagnostics."""

    def __init__(
        self,
        features_config: dict[str, Any],
        settings_config: dict[str, Any],
        cluster_labels_config: dict[str, Any] | None = None,
        model_version: str = "clust_kmeans_v1.0",
        k_range: tuple[int, int] = (3, 8),
        random_state: int = 42,
        n_init: int = 20,
    ) -> None:
        self.features_cfg = features_config.get("features", {})
        scouting_cfg = settings_config.get("scouting", {})
        self.min_minutes = int(scouting_cfg.get("min_minutes", 450))
        self.min_coverage = float(scouting_cfg.get("min_feature_coverage", 0.90))
        self.cluster_labels_cfg = (cluster_labels_config or {}).get("clusters", {})
        self.model_version = model_version
        self.k_min, self.k_max = k_range
        self.random_state = random_state
        self.n_init = n_init

    def _resolve_cluster_name(
        self, position: str, cluster_label: int, centroid_z: dict[str, float]
    ) -> str:
        """Look up curated label in cluster_labels.yaml if available, else auto-describe."""
        mv_cfg = self.cluster_labels_cfg.get(self.model_version, {})
        pos_cfg = mv_cfg.get(position, {})
        if cluster_label in pos_cfg:
            return str(pos_cfg[cluster_label])
        if str(cluster_label) in pos_cfg:
            return str(pos_cfg[str(cluster_label)])
        return _auto_name_archetype(position, centroid_z, cluster_label)

    def fit_and_assign(
        self,
        features_df: pd.DataFrame,
        season: str = "2024-25",
        forced_k: dict[str, int] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, dict[int, str]]]:
        """Fit K-Means per primary position and return assignments, diagnostics, and labels.

        Returns
        -------
        cluster_rows: list[dict]
            Rows ready for recruitment.player_clusters.
        diagnostics: dict
            Per-position chosen_k, silhouette/elbow table, centroids, and exemplar names.
        generated_labels: dict
            Mapping {position: {cluster_label: cluster_name}} for cluster_labels.yaml.
        """
        if features_df.empty:
            return [], {}, {}

        qualified = features_df[
            features_df["primary_position"].isin(OUTFIELD_POSITIONS)
            & (features_df["minutes"] >= self.min_minutes)
        ].copy()

        all_rows: list[dict[str, Any]] = []
        diagnostics: dict[str, Any] = {}
        generated_labels: dict[str, dict[int, str]] = {}

        for pos in OUTFIELD_POSITIONS:
            pos_df = qualified[qualified["primary_position"] == pos].copy()
            candidate_feats = list(self.features_cfg.get(pos, {}).keys())
            logical_feats, resolved_cols = select_covered_features(
                pos_df, candidate_feats, min_coverage=self.min_coverage
            )
            if not resolved_cols:
                continue

            complete_df = pos_df.dropna(subset=resolved_cols).reset_index(drop=True)
            n_players = len(complete_df)
            if n_players < self.k_min + 2:
                continue

            X = complete_df[resolved_cols].astype(float).values
            Z = StandardScaler().fit_transform(X)

            # Evaluate K in [k_min..k_max]
            evals: list[KMeansCandidateEval] = []
            fitted_models: dict[int, tuple[KMeans, np.ndarray]] = {}
            max_k = min(self.k_max, n_players - 1)

            for k in range(self.k_min, max_k + 1):
                km = KMeans(
                    n_clusters=k,
                    random_state=self.random_state,
                    n_init=self.n_init,
                )
                labels = km.fit_predict(Z)
                sil = float(silhouette_score(Z, labels))
                counts = np.bincount(labels, minlength=k).tolist()
                evals.append(
                    KMeansCandidateEval(
                        k=k,
                        silhouette=round(sil, 4),
                        inertia=round(float(km.inertia_), 2),
                        min_cluster_size=min(counts),
                        cluster_sizes=counts,
                    )
                )
                fitted_models[k] = (km, labels)

            # Select K: prefer forced_k if specified, else highest silhouette among well-sized clusters
            if forced_k and pos in forced_k and forced_k[pos] in fitted_models:
                chosen_k = forced_k[pos]
            else:
                min_acceptable_size = max(10, int(0.08 * n_players))
                balanced = [
                    e for e in evals if e.min_cluster_size >= min_acceptable_size and e.k <= 6
                ]
                pool_evals = balanced if balanced else [e for e in evals if e.k <= 5] or evals
                chosen_eval = max(pool_evals, key=lambda e: e.silhouette)
                chosen_k = chosen_eval.k

            km_final, labels_final = fitted_models[chosen_k]
            chosen_sil = next(e.silhouette for e in evals if e.k == chosen_k)

            # Compute centroids & resolve cluster names (ensuring unique names per position)
            centroids_info: dict[int, dict[str, Any]] = {}
            pos_label_map: dict[int, str] = {}
            used_names: dict[str, int] = {}

            for cl_idx in range(chosen_k):
                center = km_final.cluster_centers_[cl_idx]
                centroid_z = {
                    logical_feats[i]: round(float(center[i]), 3) for i in range(len(logical_feats))
                }
                c_name = self._resolve_cluster_name(pos, cl_idx, centroid_z)
                # Deduplicate identical fallback names cleanly
                if c_name in used_names:
                    used_names[c_name] += 1
                    c_name = f"{c_name} II"
                else:
                    used_names[c_name] = 1

                pos_label_map[cl_idx] = c_name
                member_mask = labels_final == cl_idx
                member_df = complete_df[member_mask]
                exemplars = (
                    member_df.sort_values("minutes", ascending=False)["full_name"].head(5).tolist()
                )
                centroids_info[cl_idx] = {
                    "name": c_name,
                    "size": int(member_mask.sum()),
                    "centroid_z": centroid_z,
                    "exemplars": exemplars,
                }

            generated_labels[pos] = pos_label_map

            for i in range(n_players):
                cl_label = int(labels_final[i])
                all_rows.append(
                    {
                        "player_id": int(complete_df.iloc[i]["player_id"]),
                        "season": season,
                        "position": pos,
                        "cluster_label": cl_label,
                        "cluster_name": pos_label_map[cl_label],
                        "model_version": self.model_version,
                    }
                )

            diagnostics[pos] = {
                "n_players": n_players,
                "chosen_k": chosen_k,
                "chosen_silhouette": chosen_sil,
                "features_used": logical_feats,
                "k_evaluations": [
                    {
                        "k": e.k,
                        "silhouette": e.silhouette,
                        "inertia": e.inertia,
                        "min_cluster_size": e.min_cluster_size,
                    }
                    for e in evals
                ],
                "clusters": centroids_info,
            }

        return all_rows, diagnostics, generated_labels
