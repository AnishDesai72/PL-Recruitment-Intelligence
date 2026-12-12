"""
src/ml/valuation_scorer.py
==========================
Out-of-Fold Product-Season Scoring, TreeSHAP Explainability, and
Undervalued Player Detector (Prompt 10c / P4).

Conforms to PROJECT_CONTEXT.md Section 10.4 & 10.5:
- Product season (2024-25) stored valuations MUST be strict 5-fold GroupKFold
  out-of-fold predictions trained ONLY on 2024-25 labeled rows.
- Unlabeled 2024-25 players (without qualifying snapshot market value) are scored
  by a final model refitted on all labeled 2024-25 rows (saved as artifact for inference).
- Validation season (2025-26) stored valuations come from the 2024-25 full refit (OOT).
- Deterministic TreeSHAP feature attributions via xgboost Booster(pred_contribs=True).
- Undervalued flag evaluated on 2024-25 player_scores:
  value_delta_pct >= 25.0 AND value_delta_eur >= 2_000_000 AND
  minutes >= min_minutes AND confidence_level != 'low' AND reference_value_eur IS NOT NULL.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold

from src.ml.valuation_dataset import assert_no_group_overlap, validate_no_forbidden_features
from src.ml.valuation_trainer import compute_valuation_metrics, make_candidate_estimator

logger = logging.getLogger(__name__)


def compute_treeshaP_explanations(
    xgb_model: Any,
    row_features: pd.Series | np.ndarray,
    feature_cols: list[str],
    top_n: int = 5,
) -> dict[str, Any]:
    """Compute exact TreeSHAP feature attributions (in log1p space) using XGBoost Booster."""
    X_vec = np.asarray(
        row_features[feature_cols].values if isinstance(row_features, pd.Series) else row_features,
        dtype=float,
    ).reshape(1, -1)

    booster = xgb_model.get_booster()
    dmat = xgb.DMatrix(X_vec, feature_names=feature_cols)
    contribs = booster.predict(dmat, pred_contribs=True)[0]  # last element is base bias
    base_value_log = float(contribs[-1])
    shap_vals = contribs[:-1]

    items = []
    for i, col in enumerate(feature_cols):
        val = X_vec[0, i]
        items.append(
            {
                "feature": col,
                "feature_value": None if np.isnan(val) else round(float(val), 3),
                "shap_log": round(float(shap_vals[i]), 4),
            }
        )

    pos_drivers = sorted(
        [x for x in items if x["shap_log"] > 0], key=lambda d: d["shap_log"], reverse=True
    )[:top_n]
    neg_drivers = sorted([x for x in items if x["shap_log"] < 0], key=lambda d: d["shap_log"])[
        :top_n
    ]

    pred_log = base_value_log + float(np.sum(shap_vals))
    return {
        "base_value_eur": round(float(np.expm1(base_value_log)), 2),
        "predicted_value_eur": round(float(np.clip(np.expm1(pred_log), 0.0, None)), 2),
        "top_positive_drivers": pos_drivers,
        "top_negative_drivers": neg_drivers,
    }


class ValuationScorer:
    """Produces strict OOF valuations, final artifact, and undervaluation flags."""

    def __init__(
        self,
        valuation_config: dict[str, Any],
        settings_config: dict[str, Any],
        model_version: str = "val_xgb_v1.0",
        random_state: int = 42,
    ) -> None:
        self.val_cfg = valuation_config.get("valuation", {})
        self.scouting_cfg = settings_config.get("scouting", {})
        self.model_version = model_version
        self.random_state = random_state

        oof_cfg = self.val_cfg.get("oof", {})
        self.n_splits = int(oof_cfg.get("n_splits", 5))

        uv_cfg = self.val_cfg.get("undervalued", {})
        self.uv_min_pct = float(uv_cfg.get("min_pct", 25.0))
        self.uv_min_eur = float(uv_cfg.get("min_eur", 2_000_000.0))
        self.min_minutes = int(self.scouting_cfg.get("min_minutes", 450))

    def score_oof_and_fit_final(
        self,
        labeled_2425_df: pd.DataFrame,
        unlabeled_2425_df: pd.DataFrame,
        test_2526_df: pd.DataFrame,
        feature_cols: list[str],
        xgb_params: dict[str, Any] | None = None,
        artifact_path: Path | None = None,
    ) -> dict[str, Any]:
        """Generate strict OOF predictions for 2024-25 and fit final 2024-25 refit model."""
        validate_no_forbidden_features(feature_cols)

        X_tr = labeled_2425_df[feature_cols].values
        y_log = labeled_2425_df["log_target"].values
        y_eur = labeled_2425_df["reference_value_eur"].values
        groups = labeled_2425_df["player_id"].values

        gkf = GroupKFold(n_splits=self.n_splits)
        oof_preds_eur = np.zeros(len(labeled_2425_df), dtype=float)

        for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X_tr, y_log, groups)):
            assert_no_group_overlap(groups[tr_idx], groups[va_idx], context=f"OOF Fold {fold_idx}")
            fold_est = make_candidate_estimator(
                "xgboost", random_state=self.random_state, xgb_params=xgb_params
            )
            fold_est.fit(X_tr[tr_idx], y_log[tr_idx])
            oof_preds_eur[va_idx] = np.clip(np.expm1(fold_est.predict(X_tr[va_idx])), 0.0, None)

        oof_metrics = compute_valuation_metrics(y_eur, oof_preds_eur)
        logger.info(
            "Product-season 2024-25 strict OOF metrics: MAE=€%.3fM, MdAPE=%.1f%%, R2(log)=%.4f",
            oof_metrics["mae_m"],
            oof_metrics["median_ape_pct"],
            oof_metrics["r2_log"],
        )

        # Fit final model on ALL labeled 2024-25 rows (inference & 2025-26 scoring)
        final_model = make_candidate_estimator(
            "xgboost", random_state=self.random_state, xgb_params=xgb_params
        )
        final_model.fit(X_tr, y_log)

        if artifact_path is not None:
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                {
                    "model": final_model,
                    "feature_cols": feature_cols,
                    "model_version": self.model_version,
                    "oof_metrics": oof_metrics,
                },
                artifact_path,
            )
            logger.info("Saved final valuation artifact to %s", artifact_path)

        # Assemble database persistence rows
        valuation_rows: list[dict[str, Any]] = []

        # 1. Labeled 2024-25 (strict OOF predictions!)
        for idx, row in labeled_2425_df.iterrows():
            valuation_rows.append(
                {
                    "player_id": int(row["player_id"]),
                    "season": "2024-25",
                    "model_version": self.model_version,
                    "model_value_eur": round(float(oof_preds_eur[idx]), 2),
                    "reference_value_eur": round(float(row["reference_value_eur"]), 2),
                    "reference_value_date": row["reference_value_date"],
                }
            )

        # 2. Unlabeled 2024-25 (full refit inference, NULL reference value)
        if not unlabeled_2425_df.empty:
            unl_preds = np.clip(
                np.expm1(final_model.predict(unlabeled_2425_df[feature_cols].values)), 0.0, None
            )
            for idx, row in unlabeled_2425_df.iterrows():
                valuation_rows.append(
                    {
                        "player_id": int(row["player_id"]),
                        "season": "2024-25",
                        "model_version": self.model_version,
                        "model_value_eur": round(float(unl_preds[idx]), 2),
                        "reference_value_eur": None,
                        "reference_value_date": None,
                    }
                )

        # 3. Validation season 2025-26 (out-of-time predictions from 2024-25 model)
        if not test_2526_df.empty:
            te_preds = np.clip(
                np.expm1(final_model.predict(test_2526_df[feature_cols].values)), 0.0, None
            )
            for idx, row in test_2526_df.iterrows():
                ref_val = row["reference_value_eur"]
                valuation_rows.append(
                    {
                        "player_id": int(row["player_id"]),
                        "season": "2025-26",
                        "model_version": self.model_version,
                        "model_value_eur": round(float(te_preds[idx]), 2),
                        "reference_value_eur": (
                            round(float(ref_val), 2) if pd.notna(ref_val) else None
                        ),
                        "reference_value_date": (
                            row["reference_value_date"] if pd.notna(ref_val) else None
                        ),
                    }
                )

        return {
            "oof_metrics": oof_metrics,
            "final_model": final_model,
            "valuation_rows": valuation_rows,
            "oof_labeled_count": len(labeled_2425_df),
            "unlabeled_2425_count": len(unlabeled_2425_df),
            "oot_2526_count": len(test_2526_df),
        }

    def evaluate_undervalued_flags(
        self,
        model_valuations_df: pd.DataFrame,
        player_scores_df: pd.DataFrame,
    ) -> list[dict[str, Any]]:
        """Compute Section 10.5 undervalued_flag for every scored 2024-25 player."""
        if player_scores_df.empty:
            return []

        vm_map = {int(r["player_id"]): r for _, r in model_valuations_df.iterrows()}

        updates: list[dict[str, Any]] = []
        for _, ps_row in player_scores_df.iterrows():
            pid = int(ps_row["player_id"])
            minutes = int(ps_row["minutes_total"]) if pd.notna(ps_row["minutes_total"]) else 0
            conf = (
                str(ps_row["confidence_level"]) if pd.notna(ps_row["confidence_level"]) else "low"
            )

            vm_row = vm_map.get(pid)
            is_uv = False
            if vm_row is not None:
                ref_val = vm_row.get("reference_value_eur")
                delta_eur = vm_row.get("value_delta_eur")
                delta_pct = vm_row.get("value_delta_pct")
                if (
                    pd.notna(ref_val)
                    and float(ref_val) > 0
                    and pd.notna(delta_eur)
                    and pd.notna(delta_pct)
                    and float(delta_pct) >= self.uv_min_pct
                    and float(delta_eur) >= self.uv_min_eur
                    and minutes >= self.min_minutes
                    and conf != "low"
                ):
                    is_uv = True

            updates.append({"player_id": pid, "undervalued_flag": is_uv})

        return updates
