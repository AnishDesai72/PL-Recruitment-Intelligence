"""
tests/test_intelligence.py
==========================
Unit and integration tests for Cosine Similarity & K-Means Clustering (Prompt 9 / P3).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analytics.clustering import ClusteringEngine
from src.analytics.similarity import (
    SimilarityEngine,
    explain_pair_by_zscore,
    select_covered_features,
)
from src.db.connection import get_engine
from src.db.repositories import IntelligenceRepository


def test_select_covered_features_filters_below_threshold():
    df = pd.DataFrame(
        {
            "npxg_per90": [0.4, 0.5, 0.2, 0.3, 0.6],  # 100% coverage
            "xa_per90": [0.2, 0.3, 0.1, None, 0.2],  # 80% coverage (< 90%)
            "blocks_per90": [1.0, None, None, None, 0.5],  # 40% coverage
        }
    )
    logical, cols = select_covered_features(df, ["npxg", "xa", "blocks"], min_coverage=0.90)
    assert logical == ["npxg"]
    assert cols == ["npxg_per90"]


def test_explain_pair_by_zscore():
    z_a = np.array([1.0, 2.0, -0.5, 0.2, 3.0])
    z_b = np.array([1.05, 0.0, -0.45, 0.19, -1.0])
    feats = ["f1", "f2", "f3", "f4", "f5"]
    closest, differing = explain_pair_by_zscore(z_a, z_b, feats, top_n=2)
    assert [c["feature"] for c in closest] == ["f4", "f1"]
    assert [d["feature"] for d in differing] == ["f5", "f2"]


def test_similarity_engine_synthetic_exact_and_sorted():
    features_cfg = {
        "features": {
            "ST": {
                "npxg": {"weight": 0.5, "higher_is_better": True},
                "shots_total": {"weight": 0.5, "higher_is_better": True},
            }
        }
    }
    settings_cfg = {"scouting": {"min_minutes": 450, "min_feature_coverage": 0.90}}
    eng = SimilarityEngine(features_cfg, settings_cfg, model_version="sim_test", top_k=2)

    df = pd.DataFrame(
        [
            {
                "player_id": 1,
                "full_name": "Anchor",
                "primary_position": "ST",
                "primary_club_name": "C1",
                "primary_league_name": "L1",
                "minutes": 1000,
                "npxg_per90": 0.60,
                "shots_total_per90": 3.5,
            },
            {
                "player_id": 2,
                "full_name": "Twin",
                "primary_position": "ST",
                "primary_club_name": "C2",
                "primary_league_name": "L1",
                "minutes": 1000,
                "npxg_per90": 0.59,
                "shots_total_per90": 3.4,
            },
            {
                "player_id": 3,
                "full_name": "Opposite",
                "primary_position": "ST",
                "primary_club_name": "C3",
                "primary_league_name": "L1",
                "minutes": 1000,
                "npxg_per90": 0.05,
                "shots_total_per90": 0.5,
            },
            {
                "player_id": 4,
                "full_name": "Moderate",
                "primary_position": "ST",
                "primary_club_name": "C4",
                "primary_league_name": "L1",
                "minutes": 1000,
                "npxg_per90": 0.35,
                "shots_total_per90": 2.0,
            },
        ]
    )

    rows, metrics = eng.compute_position_similarity(df, season="2024-25")
    anchor_rows = [r for r in rows if r["player_id"] == 1]
    assert len(anchor_rows) == 2
    # Closest neighbor to Anchor must be Twin (player_id=2)
    assert anchor_rows[0]["similar_player_id"] == 2
    assert anchor_rows[0]["rank"] == 1
    assert anchor_rows[0]["similarity_score"] > 0.95
    # Never self-match
    assert all(r["player_id"] != r["similar_player_id"] for r in rows)


def test_clustering_engine_synthetic_reproducible():
    features_cfg = {
        "features": {
            "CB": {
                "aerial_duels_won": {"weight": 0.5},
                "pass_completion_pct": {"weight": 0.5},
            }
        }
    }
    settings_cfg = {"scouting": {"min_minutes": 450, "min_feature_coverage": 0.90}}
    eng1 = ClusteringEngine(features_cfg, settings_cfg, k_range=(3, 4), random_state=42)
    eng2 = ClusteringEngine(features_cfg, settings_cfg, k_range=(3, 4), random_state=42)

    rng = np.random.default_rng(42)
    rows = []
    pid = 1
    for mean_a, mean_p in [(4.0, 75.0), (1.0, 92.0), (2.5, 84.0)]:
        for _ in range(15):
            rows.append(
                {
                    "player_id": pid,
                    "full_name": f"CB_{pid}",
                    "primary_position": "CB",
                    "minutes": 1500,
                    "aerial_duels_won_per90": float(rng.normal(mean_a, 0.2)),
                    "pass_completion_pct": float(rng.normal(mean_p, 1.0)),
                }
            )
            pid += 1
    df = pd.DataFrame(rows)

    r1, d1, _ = eng1.fit_and_assign(df, season="2024-25")
    r2, d2, _ = eng2.fit_and_assign(df, season="2024-25")

    assert len(r1) == 45
    assert [x["cluster_label"] for x in r1] == [x["cluster_label"] for x in r2]
    assert d1["CB"]["chosen_k"] in (3, 4)


@pytest.fixture(scope="module")
def db_engine():
    return get_engine()


class TestIntelligenceDB:
    def test_similarity_and_clusters_persisted(self, db_engine):
        repo = IntelligenceRepository(db_engine)
        clusters_df = repo.get_player_clusters(season="2024-25")
        assert not clusters_df.empty
        assert len(clusters_df) >= 1400
        assert set(clusters_df["position"].unique()) == {"CB", "FB", "DM", "CM", "AM", "W", "ST"}
        assert clusters_df["cluster_name"].notna().all()

        # Pick first clustered player and verify stored top-25 neighbors
        sample_pid = int(clusters_df.iloc[0]["player_id"])
        sim_df = repo.get_similar_players(sample_pid, season="2024-25", limit=25)
        assert len(sim_df) == 25
        assert list(sim_df["rank"]) == list(range(1, 26))
        assert (sim_df["similarity_score"] >= 0).all() and (sim_df["similarity_score"] <= 1).all()
        assert sample_pid not in set(sim_df["similar_player_id"])
