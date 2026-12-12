"""
scripts/train_valuation.py
==========================
CLI runner for Phase 4 (Prompts 10a–10c) — Valuation Dataset, Baselines, XGBoost Training,
Out-of-Time Evaluation, Strict OOF Scoring, and Undervalued Player Detection.

Usage:
    python scripts/train_valuation.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import yaml

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.analytics.features import FeatureEngineer  # noqa: E402
from src.db.connection import get_engine  # noqa: E402
from src.db.repositories import (  # noqa: E402
    ModelRunRepository,
    PlayerRepository,
    ScoresRepository,
    ValuationRepository,
)
from src.ml.valuation_dataset import ValuationDatasetBuilder  # noqa: E402
from src.ml.valuation_scorer import ValuationScorer, compute_treeshaP_explanations  # noqa: E402
from src.ml.valuation_trainer import ValuationModelTrainer  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_valuation")


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    engine = get_engine()
    logger.info("Starting Phase 4 (Prompts 10a–10c) — Valuation Engine")

    config_dir = project_root / "config"
    val_cfg = load_yaml(config_dir / "valuation.yaml")
    settings_cfg = load_yaml(config_dir / "settings.yaml")
    features_cfg = load_yaml(config_dir / "features.yaml")

    product_season = settings_cfg.get("settings", {}).get("product_season", "2024-25")
    val_season = settings_cfg.get("settings", {}).get("validation_only_seasons", ["2025-26"])[0]
    seed = int(settings_cfg.get("settings", {}).get("random_seed", 42))
    min_minutes = int(settings_cfg.get("scouting", {}).get("min_minutes", 450))
    max_staleness = int(val_cfg.get("valuation", {}).get("max_valuation_staleness_days", 270))

    model_version = "val_xgb_v1.0"
    artifact_path = project_root / "models" / f"{model_version}.joblib"

    # Repositories
    player_repo = PlayerRepository(engine)
    val_repo = ValuationRepository(engine)
    scores_repo = ScoresRepository(engine)
    model_repo = ModelRunRepository(engine)

    players_df = player_repo.get_all_players()
    fe = FeatureEngineer(engine)
    ds_builder = ValuationDatasetBuilder(val_cfg, settings_cfg)

    # 1. Build datasets for 2024-25 (train/product) and 2025-26 (OOT validation)
    f_2425 = fe.build_features(product_season, min_minutes, features_cfg.get("features", {}))
    sv_2425 = val_repo.get_snapshot_values_within_staleness(product_season, max_staleness)
    train_2425, unl_2425, audit_2425 = ds_builder.build_season_dataset(
        f_2425, players_df, sv_2425, product_season
    )

    f_2526 = fe.build_features(val_season, min_minutes, features_cfg.get("features", {}))
    sv_2526 = val_repo.get_snapshot_values_within_staleness(val_season, max_staleness)
    test_2526, unl_2526, audit_2526 = ds_builder.build_season_dataset(
        f_2526, players_df, sv_2526, val_season
    )

    # 2. Model Evaluation & Comparison (Prompt 10b)
    trainer = ValuationModelTrainer(random_state=seed, n_splits=5)
    eval_report = trainer.evaluate_all_models(
        train_2425_df=train_2425,
        test_2526_df=test_2526,
        context_cols=audit_2425.context_feature_cols,
        core_cols=audit_2425.core_feature_cols,
        full_cols=audit_2425.full_feature_cols,
    )

    # 3. Strict OOF Scoring & Persistence (Prompt 10c)
    scorer = ValuationScorer(
        valuation_config=val_cfg,
        settings_config=settings_cfg,
        model_version=model_version,
        random_state=seed,
    )
    score_res = scorer.score_oof_and_fit_final(
        labeled_2425_df=train_2425,
        unlabeled_2425_df=unl_2425,
        test_2526_df=test_2526,
        feature_cols=audit_2425.full_feature_cols,
        xgb_params=eval_report["best_xgb_params"],
        artifact_path=artifact_path,
    )

    # Register model run FIRST before persisting model valuations or updating player_scores
    combined_metrics = {
        "oof_2024_25": score_res["oof_metrics"],
        "oot_2025_26_all": eval_report["models"]["xgboost"]["oot_all"],
        "oot_2025_26_unseen": eval_report["models"]["xgboost"]["oot_unseen"],
        "pooled_gkf_diagnostic": eval_report["models"]["xgboost"]["pooled_group_kfold_diagnostic"],
        "context_baseline_oot_all": eval_report["models"]["context_only_ridge"]["oot_all"],
        "model_comparison": {
            m_name: {
                "oot_all_mae_m": m_data["oot_all"]["mae_m"],
                "oot_unseen_mae_m": m_data["oot_unseen"]["mae_m"],
                "oot_all_r2_log": m_data["oot_all"]["r2_log"],
            }
            for m_name, m_data in eval_report["models"].items()
        },
    }
    model_repo.register_model_run(
        model_name="valuation_xgb",
        model_version=model_version,
        model_kind="valuation",
        dataset_version=f"{product_season}_train_{val_season}_oot",
        feature_version="v1.0",
        metrics=combined_metrics,
        feature_list=audit_2425.full_feature_cols,
        parameters=eval_report["best_xgb_params"],
        artifact_path=str(artifact_path.relative_to(project_root)),
        activate=True,
    )

    n_saved = val_repo.save_model_valuations(score_res["valuation_rows"])
    logger.info("Persisted %d player_valuations_model rows", n_saved)

    # 4. Compute & persist Undervalued Flags on 2024-25 player_scores
    stored_vm_2425 = val_repo.get_model_valuations(
        season=product_season, model_version=model_version
    )
    ps_2425 = scores_repo.get_player_scores(season=product_season, config_version="v1.0")
    flag_updates = scorer.evaluate_undervalued_flags(stored_vm_2425, ps_2425)
    n_flags = scores_repo.update_undervalued_flags(
        flag_updates, valuation_model_version=model_version, season=product_season
    )
    logger.info("Updated undervalued_flag across %d player_scores rows", n_flags)

    # 5. Fetch v_undervalued_players for verification
    uv_df = val_repo.get_undervalued_players()

    # Print Report
    print("\n=======================================================")
    print("      PHASE 4 — VALUATION ENGINE & EVALUATION REPORT   ")
    print("=======================================================")
    print("\n1. Filter Audit Funnel (Prompt 10a):")
    for aud in [audit_2425, audit_2526]:
        print(
            f"  {aud.season}: raw={aud.raw_aggregated:,} -> outfield={aud.after_outfield:,} "
            f"-> accepted={aud.after_accepted_mapping:,} -> min>={min_minutes}={aud.after_min_minutes:,} "
            f"-> labeled={aud.labeled_with_snapshot:,} (unlabeled={aud.unlabeled_eligible})"
        )
    print(
        f"  Verified {len(audit_2425.full_feature_cols)} leakage-free features (0 forbidden features)."
    )

    print(
        f"\n2. Model Comparison — Out-of-Time (Train {product_season} n={eval_report['train_2425_n']:,} "
        f"-> Test {val_season} All n={eval_report['test_2526_all_n']:,} | Unseen n={eval_report['test_2526_unseen_n']:,}):"
    )
    print(
        f"  {'Model':<20} {'Target':<8} {'OOT MAE':>9} {'Unseen MAE':>11} {'MdAPE%':>8} "
        f"{'R2(log)':>8} {'R2(€)':>7} {'MSLE':>7} {'GKF MAE':>9}"
    )
    print("  " + "-" * 96)
    for m_name, m_data in eval_report["models"].items():
        oa = m_data["oot_all"]
        ou = m_data["oot_unseen"]
        pg = m_data["pooled_group_kfold_diagnostic"]
        print(
            f"  {m_name:<20} {m_data['target_transform']:<8} "
            f"€{oa['mae_m']:>6.2f}M   €{ou['mae_m']:>6.2f}M   {oa['median_ape_pct']:>6.1f}% "
            f"{oa['r2_log']:>8.3f} {oa['r2_eur']:>7.3f} {oa['mean_signed_log_error']:>+7.3f} "
            f"€{pg['mae_m']:>6.2f}M"
        )

    print("\n3. Winning Model (XGBoost) Value-Bucket MAE (€M):")
    print("  Product Season 2024-25 Strict 5-Fold OOF:")
    oof_m = score_res["oof_metrics"]
    print(
        f"    Overall OOF: MAE=€{oof_m['mae_m']:.2f}M, MdAPE={oof_m['median_ape_pct']:.1f}%, "
        f"RMSE=€{oof_m['rmse_m']:.2f}M, R2(log)={oof_m['r2_log']:.3f}, R2(€)={oof_m['r2_eur']:.3f}"
    )
    for b_label, b_mae in oof_m["bucket_mae_m"].items():
        cnt = oof_m["bucket_counts"][b_label]
        mae_str = f"€{b_mae:.2f}M" if b_mae is not None else "N/A"
        print(f"    Bucket {b_label:<8} (n={cnt:>4}): {mae_str}")

    print(f"\n4. Stored Valuations & Potentially Undervalued Players ({model_version}):")
    print(
        f"  Stored rows: {n_saved:,} (2024-25 OOF={score_res['oof_labeled_count']}, "
        f"2024-25 unlabeled={score_res['unlabeled_2425_count']}, 2025-26 OOT={score_res['oot_2526_count']})"
    )
    print(f"  Flagged as 'Potentially undervalued according to the model': {len(uv_df)} players")

    print("\n  Top 15 Potentially Undervalued Players (Ranked by Value Gap €M):")
    print(
        f"  {'Player':<24} {'Pos':<4} {'Club':<22} {'Model €M':>9} {'TM Ref €M':>10} {'Gap %':>8} {'Perf':>6} {'Conf'}"
    )
    print("  " + "-" * 92)
    for _, r in uv_df.sort_values("value_delta_eur", ascending=False).head(15).iterrows():
        print(
            f"  {str(r['full_name'])[:23]:<24} {str(r['primary_position']):<4} "
            f"{str(r['club_name'])[:21]:<22} "
            f"€{float(r['model_value_eur'])/1e6:>7.2f}M "
            f"€{float(r['reference_value_eur'])/1e6:>8.2f}M "
            f"{float(r['value_delta_pct']):>+7.1f}% "
            f"{float(r['performance_score']):>6.1f} {str(r['confidence_level'])}"
        )

    # Sample TreeSHAP explanation for top undervalued player
    if not uv_df.empty:
        top_pid = int(uv_df.sort_values("value_delta_eur", ascending=False).iloc[0]["player_id"])
        row_match = train_2425[train_2425["player_id"] == top_pid]
        if not row_match.empty:
            exp = compute_treeshaP_explanations(
                score_res["final_model"], row_match.iloc[0], audit_2425.full_feature_cols, top_n=4
            )
            pos_str = ", ".join(
                [f"{d['feature']}({d['shap_log']:+.3f})" for d in exp["top_positive_drivers"]]
            )
            neg_str = ", ".join(
                [f"{d['feature']}({d['shap_log']:+.3f})" for d in exp["top_negative_drivers"]]
            )
            print(f"\n  Sample TreeSHAP Attribution ({row_match.iloc[0]['full_name']}):")
            print(f"    + Drivers: {pos_str}")
            print(f"    - Drivers: {neg_str}")

    print("\n=======================================================\n")


if __name__ == "__main__":
    main()
