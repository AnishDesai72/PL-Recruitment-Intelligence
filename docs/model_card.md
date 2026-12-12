# Model Card — Player Market Valuation (`val_xgb_v1.0`)

## 1. Model Overview
- **Model Version:** `val_xgb_v1.0` (`model_kind = 'valuation'`)
- **Algorithm:** XGBoost Regressor (`max_depth=4, learning_rate=0.04, n_estimators=300, min_child_weight=5, subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0`)
- **Target:** `log1p(market_value_eur)` at the season snapshot date (`2025-06-01` for `2024-25`), inverted with `expm1`.
- **Purpose:** Analytical estimate of market valuation at the season snapshot date from observable playing context and per-90 statistics, used to surface potentially undervalued candidates (`model_value - reference_value >= €2M` AND `>= +25%` among High/Medium confidence players). It does **not** predict real-world transfer fees.

## 2. Features & Leakage Controls (41 Features)
- **Allowed Features:** `age` at snapshot, `log_minutes`, `height_cm`, primary position one-hot (`CB, FB, DM, CM, AM, W, ST`), stats-season league one-hot (Big 5), plus 26 consistent per-90 / rate statistics (`goals_per90`, `npxg_per90`, `xa_per90`, `xg_chain_per90`, `xg_buildup_per90`, `pass_completion_pct`, `tackles_won_per90`, `interceptions_per90`, `blocks_per90`, etc.). Missing `blocks_per90` is handled natively by XGBoost without imputation.
- **Explicitly Forbidden Features (Enforced in Code & CI):** Club identity, any Transfermarkt market/highest value, `contract_expiry_date`, any `sofifa_*`/`fifa_*`/`wage_*`/`release_clause_*`, transfer fees, 2025-26-only GPS columns (`top_speed`, `distance_covered`, `sprints`), and absent Opta progression columns.

## 3. Datasets & Evaluation Results
- **2024-25 Training Pool (Product Season):** `1,639` labeled outfield players (`>= 450` min, accepted identity, one-sided snapshot value within `<= 270` days of `2025-06-01`) + `77` unlabeled players scored via full 2024-25 refit.
- **2025-26 Validation Holdout (Out-of-Time Only):** `1,740` total test rows (`581` unseen players absent from 2024-25 training).

| Model | Target | OOT All MAE (€M) | Unseen Players MAE (€M) | MdAPE (%) | OOT R² (log) | OOT R² (€) | Pooled 5-Fold GKF MAE (€M) |
|---|---|---:|---:|---:|---:|---:|---:|
| Context-Only Ridge Baseline | `log1p` | €9.19M | €7.34M | 52.7% | 0.501 | 0.175 | €8.86M |
| Raw-Target Ridge | `raw_eur` | €7.65M | €6.49M | 54.3% | -18.072 | 0.533 | €8.01M |
| Ridge (Context + Core Perf) | `log1p` | €7.21M | €5.52M | 41.7% | 0.690 | 0.549 | €6.83M |
| Random Forest | `log1p` | €7.45M | €6.17M | 41.5% | 0.686 | 0.463 | €6.88M |
| Gradient Boosting | `log1p` | €7.04M | €5.89M | 41.4% | 0.705 | 0.556 | €6.40M |
| **XGBoost (`val_xgb_v1.0`)** | `log1p` | **€7.06M** | **€5.77M** | **40.9%** | **0.706** | **0.550** | **€6.40M** |

### Strict 2024-25 5-Fold GroupKFold OOF Metrics (Stored Product Valuations)
- **Overall OOF (`n=1,639`):** MAE **€6.15M**, MdAPE **40.3%**, RMSE **€11.56M**, R²(log) **0.681**, R²(€) **0.614**
- **Value-Bucket OOF MAE (Reliability Indicator, not statistical certainty):**
  - `<€5M` (`n=586`): **€1.83M**
  - `€5–20M` (`n=636`): **€4.20M**
  - `€20–50M` (`n=326`): **€11.04M**
  - `>€50M` (`n=91`): **€30.17M**

## 4. Limitations & Known Caveats
- Residual gaps reflect unmodeled factors such as contract remaining length, injury history, commercial appeal, release clauses, and club selling power.
- High-value superstars (`>€50M`) exhibit higher absolute EUR MAE due to right-skewed top-end market valuations.
- Acquisition costs for live recruitment scoring use `v_latest_market_value` (which differs from 2024-25 snapshot values for 91.3% of candidates; median shift `-20.0%`).
