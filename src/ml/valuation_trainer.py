"""
src/ml/valuation_trainer.py
===========================
Valuation Model Training, Hyperparameter Search, and Evaluation (Prompt 10b / P4).

Conforms to PROJECT_CONTEXT.md Section 10.4:
- Compares: Context-Only Baseline, Ridge (raw target vs log1p), Random Forest,
  Gradient Boosting, and XGBoost (native NaN handling).
- Primary evaluation: Out-of-Time (train 2024-25 -> test 2025-26), reported on
  (a) all 2025-26 test rows and (b) unseen players only (not in 2024-25).
- Secondary diagnostic: Pooled 5-fold GroupKFold grouped by player_id (never stored).
- Hyperparameter selection uses inner GroupKFold on 2024-25 training data ONLY.
- Reports MAE (€M), Median APE (%), RMSE (€M), R² (log & EUR), Mean Signed Log Error,
  and MAE by value bucket (<€5M, €5-20M, €20-50M, >€50M).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.ml.valuation_dataset import assert_no_group_overlap, validate_no_forbidden_features

logger = logging.getLogger(__name__)

VALUE_BUCKETS = [
    ("<€5M", 0.0, 5_000_000.0),
    ("€5-20M", 5_000_000.0, 20_000_000.0),
    ("€20-50M", 20_000_000.0, 50_000_000.0),
    (">€50M", 50_000_000.0, float("inf")),
]


def compute_valuation_metrics(
    y_true_eur: np.ndarray,
    y_pred_eur: np.ndarray,
    is_log_predictions: bool = True,
) -> dict[str, Any]:
    """Compute complete Section 10.4 valuation metrics in EUR and log1p space."""
    y_true = np.asarray(y_true_eur, dtype=float)
    y_pred = np.clip(np.asarray(y_pred_eur, dtype=float), 0.0, None)

    n = len(y_true)
    if n == 0:
        return {"n": 0}

    mae_eur = float(mean_absolute_error(y_true, y_pred))
    rmse_eur = float(root_mean_squared_error(y_true, y_pred))
    r2_eur = float(r2_score(y_true, y_pred)) if n > 1 else 0.0

    y_true_log = np.log1p(y_true)
    y_pred_log = np.log1p(y_pred)
    r2_log = float(r2_score(y_true_log, y_pred_log)) if n > 1 else 0.0
    msle_signed = float(np.mean(y_pred_log - y_true_log))

    pos_mask = y_true > 0
    if np.any(pos_mask):
        ape = np.abs(y_pred[pos_mask] - y_true[pos_mask]) / y_true[pos_mask] * 100.0
        med_ape = float(np.median(ape))
    else:
        med_ape = 0.0

    bucket_mae_m: dict[str, float | None] = {}
    bucket_counts: dict[str, int] = {}
    for label, lo, hi in VALUE_BUCKETS:
        mask = (y_true >= lo) & (y_true < hi)
        cnt = int(np.sum(mask))
        bucket_counts[label] = cnt
        if cnt > 0:
            bucket_mae_m[label] = round(
                float(mean_absolute_error(y_true[mask], y_pred[mask])) / 1e6, 3
            )
        else:
            bucket_mae_m[label] = None

    return {
        "n": n,
        "mae_eur": round(mae_eur, 2),
        "mae_m": round(mae_eur / 1e6, 3),
        "rmse_m": round(rmse_eur / 1e6, 3),
        "median_ape_pct": round(med_ape, 2),
        "r2_log": round(r2_log, 4),
        "r2_eur": round(r2_eur, 4),
        "mean_signed_log_error": round(msle_signed, 4),
        "bucket_mae_m": bucket_mae_m,
        "bucket_counts": bucket_counts,
    }


def make_candidate_estimator(
    model_name: str, random_state: int = 42, xgb_params: dict[str, Any] | None = None
) -> Any:
    """Construct untrained estimator for a candidate valuation model."""
    if model_name in ("context_only_ridge", "ridge", "raw_target_ridge"):
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=10.0, random_state=random_state)),
            ]
        )
    if model_name == "random_forest":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "reg",
                    RandomForestRegressor(
                        n_estimators=300,
                        max_depth=12,
                        min_samples_leaf=5,
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if model_name == "gradient_boosting":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "reg",
                    GradientBoostingRegressor(
                        n_estimators=250,
                        learning_rate=0.05,
                        max_depth=4,
                        min_samples_leaf=10,
                        subsample=0.85,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if model_name == "xgboost":
        params = {
            "n_estimators": 350,
            "learning_rate": 0.04,
            "max_depth": 5,
            "min_child_weight": 5,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.5,
            "reg_lambda": 2.0,
            "objective": "reg:squarederror",
            "random_state": random_state,
            "n_jobs": -1,
        }
        if xgb_params:
            params.update(xgb_params)
        return XGBRegressor(**params)

    raise ValueError(f"Unknown candidate valuation model: {model_name}")


class ValuationModelTrainer:
    """Runs baseline comparisons, inner-CV XGBoost tuning, OOT and GroupKFold diagnostics."""

    def __init__(self, random_state: int = 42, n_splits: int = 5) -> None:
        self.random_state = random_state
        self.n_splits = n_splits

    def tune_xgboost_inner_cv(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Tune XGBoost hyperparameters strictly on 2024-25 training data using GroupKFold."""
        validate_no_forbidden_features(feature_cols)

        X = train_df[feature_cols].values
        y_log = train_df["log_target"].values
        y_eur = train_df["reference_value_eur"].values
        groups = train_df["player_id"].values

        param_grid = [
            {
                "max_depth": 4,
                "learning_rate": 0.04,
                "n_estimators": 300,
                "min_child_weight": 5,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "reg_lambda": 2.0,
            },
            {
                "max_depth": 5,
                "learning_rate": 0.04,
                "n_estimators": 350,
                "min_child_weight": 5,
                "subsample": 0.85,
                "colsample_bytree": 0.80,
                "reg_lambda": 2.0,
            },
            {
                "max_depth": 5,
                "learning_rate": 0.03,
                "n_estimators": 450,
                "min_child_weight": 8,
                "subsample": 0.80,
                "colsample_bytree": 0.80,
                "reg_lambda": 3.0,
            },
            {
                "max_depth": 6,
                "learning_rate": 0.03,
                "n_estimators": 350,
                "min_child_weight": 8,
                "subsample": 0.80,
                "colsample_bytree": 0.75,
                "reg_lambda": 3.0,
            },
        ]

        gkf = GroupKFold(n_splits=self.n_splits)
        grid_results: list[dict[str, Any]] = []
        best_params = param_grid[0]
        best_mae = float("inf")

        for cfg in param_grid:
            oof_pred_eur = np.zeros(len(train_df), dtype=float)
            for tr_idx, va_idx in gkf.split(X, y_log, groups):
                assert_no_group_overlap(groups[tr_idx], groups[va_idx], context="inner XGB CV")
                est = make_candidate_estimator(
                    "xgboost", random_state=self.random_state, xgb_params=cfg
                )
                est.fit(X[tr_idx], y_log[tr_idx])
                oof_pred_eur[va_idx] = np.clip(np.expm1(est.predict(X[va_idx])), 0.0, None)

            m = compute_valuation_metrics(y_eur, oof_pred_eur)
            grid_results.append({"params": cfg, "oof_mae_m": m["mae_m"], "oof_r2_log": m["r2_log"]})
            if m["mae_eur"] < best_mae:
                best_mae = m["mae_eur"]
                best_params = cfg

        logger.info("Inner CV selected XGB params %s (OOF MAE=€%.3fM)", best_params, best_mae / 1e6)
        return best_params, grid_results

    def evaluate_all_models(
        self,
        train_2425_df: pd.DataFrame,
        test_2526_df: pd.DataFrame,
        context_cols: list[str],
        core_cols: list[str],
        full_cols: list[str],
    ) -> dict[str, Any]:
        """Train and evaluate all candidate models on OOT (all + unseen) and pooled GroupKFold."""
        validate_no_forbidden_features(context_cols)
        validate_no_forbidden_features(core_cols)
        validate_no_forbidden_features(full_cols)

        best_xgb_params, xgb_grid = self.tune_xgboost_inner_cv(train_2425_df, full_cols)

        train_pids = set(train_2425_df["player_id"].astype(int))
        unseen_mask_2526 = ~test_2526_df["player_id"].astype(int).isin(train_pids)
        assert_no_group_overlap(
            train_2425_df["player_id"].values,
            test_2526_df.loc[unseen_mask_2526, "player_id"].values,
            context="OOT unseen players",
        )

        model_specs = [
            ("context_only_ridge", context_cols, True),
            ("raw_target_ridge", core_cols, False),
            ("ridge", core_cols, True),
            ("random_forest", core_cols, True),
            ("gradient_boosting", core_cols, True),
            ("xgboost", full_cols, True),
        ]

        results: dict[str, Any] = {}
        pooled_df = pd.concat([train_2425_df, test_2526_df], ignore_index=True)
        gkf = GroupKFold(n_splits=self.n_splits)

        for name, cols, use_log in model_specs:
            xgb_p = best_xgb_params if name == "xgboost" else None

            # 1. Primary: Out-of-time (train 2024-25 -> test 2025-26)
            est = make_candidate_estimator(name, random_state=self.random_state, xgb_params=xgb_p)
            y_tr = (
                train_2425_df["log_target"].values
                if use_log
                else train_2425_df["reference_value_eur"].values
            )
            est.fit(train_2425_df[cols].values, y_tr)

            raw_preds = est.predict(test_2526_df[cols].values)
            preds_eur = np.clip(np.expm1(raw_preds) if use_log else raw_preds, 0.0, None)
            y_te_eur = test_2526_df["reference_value_eur"].values

            oot_all = compute_valuation_metrics(y_te_eur, preds_eur)
            oot_unseen = compute_valuation_metrics(
                y_te_eur[unseen_mask_2526.values], preds_eur[unseen_mask_2526.values]
            )

            # 2. Secondary (diagnostic only): Pooled 5-fold GroupKFold by player_id
            X_pool = pooled_df[cols].values
            y_pool = (
                pooled_df["log_target"].values
                if use_log
                else pooled_df["reference_value_eur"].values
            )
            y_pool_eur = pooled_df["reference_value_eur"].values
            groups_pool = pooled_df["player_id"].values

            pool_preds = np.zeros(len(pooled_df), dtype=float)
            for tr_idx, va_idx in gkf.split(X_pool, y_pool, groups_pool):
                assert_no_group_overlap(
                    groups_pool[tr_idx], groups_pool[va_idx], context=f"Pooled GroupKFold ({name})"
                )
                f_est = make_candidate_estimator(
                    name, random_state=self.random_state, xgb_params=xgb_p
                )
                f_est.fit(X_pool[tr_idx], y_pool[tr_idx])
                f_raw = f_est.predict(X_pool[va_idx])
                pool_preds[va_idx] = np.clip(np.expm1(f_raw) if use_log else f_raw, 0.0, None)

            pooled_gkf = compute_valuation_metrics(y_pool_eur, pool_preds)

            results[name] = {
                "target_transform": "log1p" if use_log else "raw_eur",
                "n_features": len(cols),
                "oot_all": oot_all,
                "oot_unseen": oot_unseen,
                "pooled_group_kfold_diagnostic": pooled_gkf,
            }

        return {
            "models": results,
            "best_xgb_params": best_xgb_params,
            "xgb_grid": xgb_grid,
            "train_2425_n": len(train_2425_df),
            "test_2526_all_n": len(test_2526_df),
            "test_2526_unseen_n": int(unseen_mask_2526.sum()),
        }
