# Methodology — Analytical Modules & Formulas

## 1. Data Ingestion & Multi-Club Handling
- **Club Resolution:** 342 aliases mapped across 110 seeded Big-5 clubs (23 Premier League clubs with `is_client_league = TRUE` in 2024-25 context, 87 European Big-5 clubs).
- **Identity Matching:** Deterministic cascade Rules A–F combining NFKD-normalized token-sorted names, birth year / age window (`±1` year), and club membership, followed by independent per-club-stint appearances cross-checking (`±10%` or `±90` min, `±1` goal/assist) yielding a **98.1% pass rate** across 5,552 checked stints.
- **Multi-Club Aggregation (`D013`):** Club-stint metrics (`minutes_played`, `matches_played`, `goals`, `assists`, `shots_total`, `shots_on_target`, `yellow_cards`, `red_cards`) are summed across stints; season-total merged metrics (`us_*`, `ss_*`) are deduplicated across stints so mid-season transfers are never double-counted. Unobserved metrics stay `NULL` (`min_count=1`), never zero-filled.

## 2. Per-90 Features, Percentiles & Performance Score
- **Rates:** `metric_per90 = (sum_metric / sum_minutes) * 90`. Percentages (`pass_completion_pct`, `aerial_win_pct`) are recomputed from summed raw counts.
- **Percentiles:** Rank-based (average tie handling) across all qualified players (`minutes >= 450`) pooled across all five leagues per primary position (`CB`, `FB`, `DM`, `CM`, `AM`, `W`, `ST`; goalkeepers excluded from ML/percentile pools per D8). Negative metrics (`dispossessed`, `goals_conceded`) are direction-flipped. League-relative percentiles are also computed.
- **Performance Score (0–100):** Weighted sum of position-specific feature percentiles from `config/features.yaml`. Missing features are renormalized only when present weight coverage `>= 0.85`; otherwise `NULL`.
- **Confidence Tiers:**
  - **High:** `minutes >= 1350`, completeness `>= 0.85`, high mapping confidence / passed cross-check.
  - **Medium:** `minutes >= 450`, completeness `>= 0.60`, accepted mapping.
  - **Low:** All others (displayed with badge; excluded from undervalued flags and default recruitment shortlists).

## 3. Squad Intelligence Engine
- **Position Strength (0–100):** Minutes-weighted average performance score of top `starter_slots` qualified players.
- **Positional Depth (0–100):** `100 × (0.4 × Quantity + 0.6 × Quality)` using `ideal_depth` and top `k = min(ideal_depth, 3)` slots weighted `[0.50, 0.30, 0.20]` renormalized over `k` (empty slots penalize Quality as `0`; occupied unscored slots are excluded and remaining weights renormalized).
- **Need Score (0–100):** `0.35 × Weakness + 0.25 × Depth Risk + 0.15 × Age Risk + 0.25 × Performance Gap (vs PL 75th percentile)`.
- **Data-Limited Positions:** Positions with zero scored players (e.g., GK in R1, promoted clubs lacking top-5 outfield stats) store `data_limited = TRUE` with `need_score = NULL, priority = NULL` and render as `"Insufficient data"`.

## 4. Similarity & K-Means Archetypes
- **Cosine Similarity:** Position features meeting `>= 90%` coverage -> complete-case filtering -> `StandardScaler` -> pairwise cosine similarity clipped to `[0, 1]`. Top 25 neighbors stored per anchor (`player_similarity`), plus 3 closest and 3 most differing standardized feature deltas.
- **K-Means Archetypes:** Evaluated `K ∈ {3..8}` (`n_init=20, random_state=42`) per primary position selecting balanced interpretable clusters (`min_cluster_size >= max(10, 8%)`): `K=3` (CB, CM, ST) and `K=4` (FB, DM, AM, W). Curated names in `config/cluster_labels.yaml`.

## 5. Role Fit, Recruitment Scoring, CP-SAT Optimization & Simulator
- **Role Fit (`config/roles.yaml`):** 10 tactical roles; only roles where **every** weighted feature meets `>= 90%` coverage are enabled (`Pressing Forward` disabled due to absent pressure counts).
- **Recruitment Score (0–100):** `Performance (0.25) + Role Fit (0.20) + Value (0.20) + Position Need (0.15) + Age Fit (0.10) + Similarity (0.10)`, renormalizing over present components. `Value = 0.5 × Undervaluation_pct + 0.5 × Efficiency_pct` where `Efficiency = Perf / log10(1 + max(Cost, €2M) / €1M)`.
- **Transfer Optimization (OR-Tools CP-SAT):** Binary `x_i ∈ {0, 1}` maximizing `Σ round(100 × score_i) x_i` subject to integer €100k budget bounds, max players, min/max per position, and no-good cuts generating `K=3` distinct alternative plans (`num_workers=1, random_seed=42`).
- **Transfer Simulator:** Recomputes club position strengths and slot-weighted squad average before vs. after adding a selected transfer package (`Projected squad metric improvement`).
