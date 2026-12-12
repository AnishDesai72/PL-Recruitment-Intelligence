# Architecture Overview — PL Recruitment Intelligence Platform

## 1. System Architecture (Modular Monolith)

```text
+-----------------------------------------------------------------------+
|                       Streamlit UI Layer (app/)                       |
|  Home.py · 01_Squad · 02_Scout · 03_Similar · 04_Valuation            |
|  05_Recruitment (+Optimize) · 06_Role_Fit · 07_Simulator              |
|  08_League_Analytics · 09_Model_Evaluation                            |
|  * Zero SQL · Zero ML Training · Confidence & Provenance Tagged       |
+-----------------------------------+-----------------------------------+
                                    | calls
                                    v
+-----------------------------------------------------------------------+
|                       Service Layer (src/services/)                   |
|  data_service · squad_service · player_service · similarity_service   |
|  valuation_service · recruitment_service · role_fit_service           |
|  optimization_service                                                 |
+-------------------+-------------------------------+-------------------+
                    |                               |
                    v                               v
+-----------------------------------+   +-------------------------------+
|  Analytics & ML Layer             |   |  Data Access Layer (src/db/)  |
|  src/analytics/                   |   |  connection.py                |
|   - features, scoring, squad      |   |  repositories.py (10 repos)   |
|   - similarity, clustering        |   |  * SOLE home of SQL queries   |
|   - role_fit, recruitment         |   +---------------+---------------+
|   - optimization (OR-Tools CP-SAT)|                   |
|   - simulator                     |                   v
|  src/ml/                          |   +-------------------------------+
|   - valuation_dataset             |   |   PostgreSQL 16 (recruitment) |
|   - valuation_trainer / scorer    |   |   schema.sql + 001_fixes.sql  |
+-----------------------------------+   +-------------------------------+
```

## 2. Hard Architectural Boundaries
1. **No Generative AI / LLM:** 100% deterministic analytics, supervised ML (XGBoost / scikit-learn), cosine k-NN, K-Means, and CP-SAT integer programming.
2. **SQL Isolation:** Every SQL query and view lookup resides exclusively in `src/db/repositories.py`.
3. **Config-Driven Rules:** Weights, thresholds, canonical positions, role definitions, snapshot dates (`2025-06-01` product / `2026-06-01` validation), and forbidden features live in `config/*.yaml`, validated at startup via Pydantic v2 (`src/config/settings.py`).
4. **Season Scope Enforcement:** Product UI serves strictly `2024-25` stats and squads (`season_role = 'product'`); `2025-26` (`season_role = 'validation'`) is strictly reserved for out-of-time valuation holdout testing.
5. **Reproducibility:** Fixed `random_seed=42`, schema-enforced `config_versions` and `model_runs` (`model_kind` FK pinning), and zero runtime calls to `now()` in scoring/valuation computations.
