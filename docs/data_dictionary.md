# Data Dictionary — PostgreSQL Schema (`recruitment`)

| Table / View | Grain | Row Count (Loaded) | Purpose |
|---|---|---:|---|
| `leagues` | `league_id` | 5 | Big-5 European leagues (`Premier League` marked `is_client_league = TRUE`) |
| `seasons` | `season` | 2 | Registered seasons (`2024-25` `product` @ `2025-06-01`; `2025-26` `validation` @ `2026-06-01`) |
| `config_versions` | `config_version` | 1 | Active configuration hash (`v1.0`) |
| `clubs` | `club_id` (TM ID) | 110 | Canonical clubs across Big-5 leagues (23 PL clubs, 87 European peers) |
| `players` | `player_id` | 4,098 | Authoritative Transfermarkt player identities, canonical `primary_position` (`GK,CB,FB,DM,CM,AM,W,ST`), derived `position_group` & `is_versatile` |
| `squad_membership` | `(player_id, club_id, season)` | 6,924 | Season-time club memberships from TM appearances + valuation fallback; enforces `is_primary_club` |
| `player_source_mapping` | `(source_system, source_player_id, source_season)` | 9,791 | Cross-source identity links (`transfermarkt` + `top5_merged`) with confidence, cascade rule A–F, review status, and §7.4 appearances check |
| `player_season_stats` | `(player_id, season, club_id)` | 5,082 | Outfield counting stats per club stint (NULLs preserved, never imputed) |
| `player_season_gk_stats` | `(player_id, season, club_id)` | 403 | Goalkeeper season statistics (display-only per D8) |
| `player_valuations_market` | `(player_id, valuation_date, source)` | 31,658 | Historical Transfermarkt EUR valuations (`>= 2023-01-01`) |
| `transfers` | `(player_id, transfer_date, from_club_tm_id, to_club_tm_id)` | 32,098 | Transfermarkt transfer records with inferred types (`permanent`, `free`, `unknown`) |
| `player_scores` | `(player_id, season, config_version, feature_version)` | 4,803 | Config-versioned performance scores (0–100), pooled & league-relative percentiles JSONB, completeness, confidence tiers, and `undervalued_flag` |
| `squad_needs` | `(club_id, season, position_group, specific_position, config_version)` | 184 | PL club positional need scores (`0–100`), priorities, `components_json`, and `data_limited` flags |
| `model_runs` | `model_version` | 3+ | Registered active runs (`sim_cosine_v1.0`, `clust_kmeans_v1.0`, `val_xgb_v1.0`) with metrics & artifacts |
| `player_similarity` | `(player_id, similar_player_id, season, method, model_version)` | 41,400 | Top-25 cosine similarity neighbors per anchor outfield player |
| `player_clusters` | `(player_id, season, model_version)` | 1,656 | K-Means archetype label & curated name per primary position |
| `player_valuations_model` | `(player_id, season, model_version)` | 3,456 | Strict OOF 2024-25 + full-refit unlabeled + OOT 2025-26 valuations with generated `value_delta_eur` / `value_delta_pct` |
| `recruitment_scores` | `(target_club_id, candidate_player_id, season, model_version, config_version)` | 35,952 | Batch recruitment candidate scores across all PL clubs with `weights_json` |
| `optimization_runs` / `_plans` / `_results` | `run_id` / `plan_number` | Persisted per solve | Auditable CP-SAT optimization requests, alternative plans (`1..K`), solver statuses, and selected players |
| `v_player_per90_stats` | Product season | View | Convenience product-season per-90 rates |
| `v_market_value_at_snapshot` | `(season, player_id)` | View | One-sided snapshot market value `<= snapshot_date` + `days_stale` |
| `v_latest_market_value` | `player_id` | View | Acquisition-cost proxy (latest TM value + `days_before_dataset_end`) |
| `v_club_summary` | `club_id` | View | Product-season squad headcount & snapshot avg market value |
| `v_undervalued_players` | `player_id` | View | Active config & active valuation run potentially undervalued players (`High`/`Medium` confidence) |
| `v_pl_squads_product_season` | `(player_id, club_id)` | View | Client PL club squads for `2024-25` |
