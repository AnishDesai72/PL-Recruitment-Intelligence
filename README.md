# Premier League Recruitment Intelligence Platform

A production-grade, reproducible decision-support platform for **Premier League squad management, cross-league player scouting, market valuation estimation, tactical role fit, and CP-SAT transfer budget optimization**.

> Built exclusively with deterministic analytics, supervised machine learning (XGBoost / scikit-learn), cosine similarity, K-Means archetypes, and Google OR-Tools CP-SAT optimization. **Zero generative AI / LLM components.**

---

## Key Analytical Capabilities (Release 1 + Release 2 Complete)

1. **Squad Intelligence Engine (`01_Squad_Analysis.py`):** Evaluates positional strength (minutes-weighted top starter slots), positional depth (`0.4 × Quantity + 0.6 × Quality` with missing-data renormalization), age risk, and PL 75th-percentile performance gaps across all Premier League clubs, flagging data-limited positions (`"Insufficient data"`) honestly.
2. **Cross-League Player Scout (`02_Player_Scout.py`):** Multi-filter search across 2,425 outfield Big-5 players (`2024-25`), showing pooled & league-relative percentiles, confidence tiers (`High`/`Medium`/`Low`), completeness scores, multi-club stints (`"also played for"`), and Transfermarkt history.
3. **Statistically Similar Players (`03_Similar_Players.py`):** Standardized cosine similarity (`41,400` stored top-25 links) with interactive radar comparisons and the **3 closest** & **3 most differing** features (in $\sigma$).
4. **ML Valuation & Undervalued Screener (`04_Valuation.py`):** Strict 5-fold `GroupKFold` out-of-fold `XGBoost` estimates (`val_xgb_v1.0`) at the `2025-06-01` snapshot, surfacing **383 potentially undervalued candidates** with native TreeSHAP drivers and value-bucket OOF MAE reliability indicators.
5. **Recruitment Scoring & CP-SAT Transfer Optimizer (`05_Recruitment.py`):** Transparent decomposable scoring (`Performance`, `Value`, `Position Need`, `Age Fit`, optional `Similarity` & `Role Fit`, renormalizing missing components) plus Google OR-Tools **CP-SAT** optimization producing up to `K=3` distinct alternative signing plans under budget & position bounds, with explicit infeasibility diagnostics and minimum feasible budget hints.
6. **Tactical Role Fit Evaluator (`06_Role_Fit.py`):** 10 config-driven roles gated strictly on `>= 90%` feature coverage (automatically disabling unsupported roles such as *Pressing Forward* where pressure events are absent).
7. **Transfer Window Package Simulator (`07_Transfer_Simulator.py`):** What-if scenario builder computing before/after position strengths and `"Projected squad metric improvement"`.
8. **League Analytics & Admin Evaluation (`08_League_Analytics.py`, `09_Model_Evaluation.py`):** Macro market curves, archetype clusters (`1,656` players), out-of-time model comparisons, and optimizer audit logs.

---

## Season Scope, Data Governance & Limitations

- **Product vs. Validation Season:** All product analytics, squad strengths, and UI views sit strictly at the **2024-25 product season** (`snapshot_date = 2025-06-01`). **2025-26** (`snapshot_date = 2026-06-01`) is ingested purely for zero-leakage out-of-time model validation and is never exposed in the dashboard.
- **Opta / Progression & GPS Gaps:** `progressive_passes` and `progressive_carries` do not appear in the downloaded source CSVs, and SofaScore GPS columns (`topSpeed`, `kilometersCovered`, `sprints`) are `100% NULL` in `2024-25` — all excluded per data audit (`docs/data_audit.md`). Roles requiring pressure counts (*Pressing Forward*) are cleanly disabled rather than approximated.
- **Valuation & Improvement Caveats:** Model valuations represent analytical estimates at the `2025-06-01` snapshot date, **not guaranteed transfer fees**. Residual gaps omit contract length, injuries, release clauses, and negotiation dynamics. Transfer Simulator outputs reflect statistical metric deltas, not league table predictions.
- **Data Attribution & Licences:** Built on public datasets from Transfermarkt (`dcariboo/transfermarkt-datasets`) and Top-5 Leagues merged stats (`m-mahadi/top5-football-dataset`) for non-commercial analytical & portfolio demonstration purposes.

---

## Quickstart & Pipeline Execution

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure database credentials (.env from .env.example) and bootstrap PostgreSQL 16 schema
python scripts/bootstrap_db.py --reset

# 3. Seed leagues/clubs & ingest backbone, identity matching, and fact tables
python scripts/seed_reference.py
python scripts/load_backbone.py
python scripts/run_matching.py
python scripts/load_facts.py

# 4. Run Phase 2–5 analytics & ML pipelines
python scripts/calculate_scores.py
python scripts/run_squad_analysis.py
python scripts/run_intelligence.py
python scripts/train_valuation.py
python scripts/run_recruitment_scoring.py

# 5. Launch Streamlit dashboard
streamlit run app/Home.py

# 6. Quality & test checks
ruff check src/ app/ tests/
black --check src/ app/ tests/
pytest tests/
```

---

## Repository Documentation
- [Architecture Overview](docs/architecture.md)
- [Analytical Methodology](docs/methodology.md)
- [Valuation Model Card](docs/model_card.md)
- [PostgreSQL Data Dictionary](docs/data_dictionary.md)
- [Data Audit Report](docs/data_audit.md)
- [Architecture & Decisions Log](docs/decisions.md)
