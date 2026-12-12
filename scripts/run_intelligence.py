"""
scripts/run_intelligence.py
===========================
CLI runner for Prompt 9 — Similarity and Clustering (P3 — Player Intelligence).

Usage:
    python scripts/run_intelligence.py

Executes:
1. Builds 2024-25 product-season features (complete-case per position >= 90% coverage).
2. Runs Cosine-kNN similarity (top-25 per anchor player), registers model_run,
   and persists to recruitment.player_similarity.
3. Evaluates K-Means (K=3..8) per primary position with silhouette/elbow diagnostics,
   updates config/cluster_labels.yaml, registers model_run, and persists to
   recruitment.player_clusters.
4. Prints silhouette/elbow tables, cluster centroids/exemplars, and sample similarity checks.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import yaml

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.analytics.clustering import ClusteringEngine  # noqa: E402
from src.analytics.features import FeatureEngineer  # noqa: E402
from src.analytics.similarity import SimilarityEngine  # noqa: E402
from src.db.connection import get_engine  # noqa: E402
from src.db.repositories import IntelligenceRepository, ModelRunRepository  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_intelligence")


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    engine = get_engine()
    logger.info("Starting Prompt 9 — Similarity and Clustering (P3)")

    config_dir = project_root / "config"
    features_cfg = load_yaml(config_dir / "features.yaml")
    settings_cfg = load_yaml(config_dir / "settings.yaml")
    cluster_labels_path = config_dir / "cluster_labels.yaml"
    cluster_labels_cfg = load_yaml(cluster_labels_path)

    product_season = settings_cfg.get("settings", {}).get("product_season", "2024-25")
    min_minutes = int(settings_cfg.get("scouting", {}).get("min_minutes", 450))
    seed = int(settings_cfg.get("settings", {}).get("random_seed", 42))

    sim_version = "sim_cosine_v1.0"
    clust_version = "clust_kmeans_v1.0"

    fe = FeatureEngineer(engine)
    logger.info("Building features for product season %s...", product_season)
    features_df = fe.build_features(
        season=product_season,
        min_minutes=min_minutes,
        position_features_cfg=features_cfg.get("features", {}),
    )

    model_repo = ModelRunRepository(engine)
    intel_repo = IntelligenceRepository(engine)

    # 1. Similarity Engine
    sim_engine = SimilarityEngine(
        features_config=features_cfg,
        settings_config=settings_cfg,
        model_version=sim_version,
        top_k=25,
    )
    sim_rows, sim_metrics = sim_engine.compute_position_similarity(
        features_df, season=product_season
    )
    model_repo.register_model_run(
        model_name="similarity_cosine_knn",
        model_version=sim_version,
        model_kind="similarity",
        dataset_version=product_season,
        feature_version="v1.0",
        metrics=sim_metrics,
        feature_list={p: m["features_used"] for p, m in sim_metrics.items()},
        parameters={
            "top_k": 25,
            "min_minutes": min_minutes,
            "min_coverage": sim_engine.min_coverage,
        },
        activate=True,
    )
    n_sim = intel_repo.save_player_similarity(sim_rows)
    logger.info("Persisted %d player_similarity rows (%s)", n_sim, sim_version)

    # 2. Clustering Engine
    clust_engine = ClusteringEngine(
        features_config=features_cfg,
        settings_config=settings_cfg,
        cluster_labels_config=cluster_labels_cfg,
        model_version=clust_version,
        k_range=(3, 8),
        random_state=seed,
        n_init=20,
    )
    clust_rows, clust_diag, generated_labels = clust_engine.fit_and_assign(
        features_df, season=product_season
    )

    # Update config/cluster_labels.yaml cleanly preserving existing overrides
    if "clusters" not in cluster_labels_cfg or cluster_labels_cfg["clusters"] is None:
        cluster_labels_cfg["clusters"] = {}
    cluster_labels_cfg["clusters"][clust_version] = generated_labels
    with open(cluster_labels_path, "w", encoding="utf-8") as f:
        f.write("# Archetype cluster labels mapped by (model_version, position, cluster_label)\n")
        yaml.safe_dump(cluster_labels_cfg, f, sort_keys=False, allow_unicode=True)

    model_repo.register_model_run(
        model_name="cluster_kmeans",
        model_version=clust_version,
        model_kind="clustering",
        dataset_version=product_season,
        feature_version="v1.0",
        metrics={
            p: {
                "chosen_k": d["chosen_k"],
                "silhouette": d["chosen_silhouette"],
                "n_players": d["n_players"],
            }
            for p, d in clust_diag.items()
        },
        feature_list={p: d["features_used"] for p, d in clust_diag.items()},
        parameters={"k_range": [3, 8], "random_state": seed, "n_init": 20},
        activate=True,
    )
    n_clust = intel_repo.save_player_clusters(clust_rows)
    logger.info("Persisted %d player_clusters rows (%s)", n_clust, clust_version)

    # 3. Print Diagnostic Report
    print("\n=======================================================")
    print("     PROMPT 9 — SIMILARITY & CLUSTERING REPORT (P3)    ")
    print("=======================================================")
    print(f"Similarity rows persisted ({sim_version}): {n_sim:,}")
    print(f"Cluster rows persisted ({clust_version}):    {n_clust:,}")

    print("\nSimilarity Complete-Case Coverage by Position:")
    for pos, m in sim_metrics.items():
        print(
            f"  {pos:<4}: {m['complete_case_players']:>3} / {m['qualified_players']:>3} complete-case "
            f"(excluded={m['excluded_incomplete']:>2}, features={len(m['features_used'])})"
        )

    print("\nK-Means Archetypes & Silhouette/Elbow Diagnostics:")
    for pos, d in clust_diag.items():
        sil_str = ", ".join([f"K={e['k']}:{e['silhouette']:.3f}" for e in d["k_evaluations"]])
        print(
            f"\n--- {pos} (n={d['n_players']}, chosen K={d['chosen_k']}, sil={d['chosen_silhouette']:.3f}) ---"
        )
        print(f"  Grid [{sil_str}]")
        for cl_idx, info in d["clusters"].items():
            # Top 2 peak z-score features
            peaks = sorted(info["centroid_z"].items(), key=lambda x: x[1], reverse=True)[:2]
            peak_str = ", ".join([f"{k}({v:+.2f}z)" for k, v in peaks])
            ex_str = ", ".join(info["exemplars"][:3])
            print(
                f"  [{cl_idx}] {info['name']:<32} (n={info['size']:>3}) | Peaks: {peak_str} | e.g. {ex_str}"
            )

    print("\nSample Similarity Checks (Top 5 + Feature Explanations):")
    for anchor_name in ["Bukayo Saka", "Alexander Isak", "Declan Rice"]:
        sub = features_df[features_df["full_name"] == anchor_name]
        if sub.empty:
            continue
        pid = int(sub.iloc[0]["player_id"])
        exp = sim_engine.explain_neighbors_in_memory(features_df, pid, top_n=5)
        print(
            f"\n  Anchor: {anchor_name} ({sub.iloc[0]['primary_position']}, {sub.iloc[0]['primary_club_name']})"
        )
        if exp["status"] != "ok":
            print(f"    Status: {exp['status']}")
            continue
        for nb in exp["neighbors"]:
            cl3 = ", ".join(
                [f"{c['feature']}({c['abs_diff']:.2f}σ)" for c in nb["closest_features"]]
            )
            df3 = ", ".join(
                [f"{c['feature']}({c['abs_diff']:.2f}σ)" for c in nb["differing_features"]]
            )
            print(
                f"    #{nb['rank']} {nb['full_name']:<24} ({nb['club_name']}, {nb['league_name']}) "
                f"Sim={nb['similarity_score']:.3f} | Close: [{cl3}] | Diff: [{df3}]"
            )

    print("\n=======================================================\n")


if __name__ == "__main__":
    main()
