# Premier League Recruitment Intelligence Platform
## Final Project Context & Build Plan — v2.3 (2026-11-07)

> **Version v2.2.** The product season is **2024-25 stats and squads used together** (D2); 2025-26 is loaded for out-of-time validation only (D3). This version removes the two historical appendices of v2.1 (the v2.0 reconciliation log and the schema-patch SQL): they recorded superseded decisions rather than instructions, and parts of them contradicted D2. Anything in them that is still live now sits in the body (Sections 6 and 7.3), and the schema is defined by `schema.sql` (the v1.1 baseline) plus the numbered migrations in `db/migrations/`, applied in order. Leftovers of the old "2025-26 stats on 2026-27 squads" design were also corrected in Sections 10.4, 17.1, 21.2 and 22.

> **Version v2.3.** Applies the review of v2.2 and schema v1.1: `db/migrations/001_review_fixes.sql` (tested by `tests/test_migration_001.sql` on PostgreSQL 16) and the matching changes in Sections 4.4, 6, 7, 8, 9, 10, 14, 15, 21 and Appendix A. Main design changes: club membership per season lives in `squad_membership` (there is no live `players.current_club_id`); config-dependent scores, the confidence tier and the undervalued flag live in `player_scores`; seasons and config versions are registered tables; stored valuations come from a model trained on the product season only; positions with too little data are handled explicitly in need and recruitment scoring.

> **Status and precedence.** This is the single source of truth for implementation. It merges and **replaces** both earlier documents: the original *Master Project Specification* and the *v1.0 Consolidated Context* addendum. Do not consult either of them. Every decision they contained has been kept, corrected, or dropped here, so nothing outside this file and `schema.sql` is needed.
>
> **`schema.sql`** (supplied separately, the v1.1 baseline) **plus the numbered files in `db/migrations/`, applied in order,** are the sole authority for the database. Read them; do not re-derive them. The Release 2 scoring component is called **Role Fit** throughout (column `role_fit_score`, never "tactical fit"). Schema v1.1 and migration 001 were applied cleanly to PostgreSQL 16.2 in a throwaway instance (`tests/test_migration_001.sql`), but P1.1 (apply both to the project's own Docker Postgres and confirm they run clean) is still the first real task. Further changes go in new numbered migration files.
>
> **Critical constraint (unchanged):** Do **not** add an AI assistant, chatbot, LLM, natural-language scouting assistant, generative AI layer, prompt interface, or any LLM-based recommendation/explanation system. Conventional data analytics, machine learning, similarity methods, optimization, SQL, and deterministic scoring only.
>
> **`[VERIFY]` tags.** This document was written without access to the two source datasets. Any statement about their column names, grain, coverage or date ranges is inherited from earlier notes and is tagged `[VERIFY]`. Treat those as hypotheses to be confirmed in the Phase 1 data audit (Section 18, P1.2), not as facts.


## Contents

1. Project Identity · 2. Principles and Hard Rules · 3. Scope, Final Decisions and Release Tiers · 4. Data · 5. Architecture and Stack · 6. Database (schema v1.1 + migrations) · 7. Ingestion and ID Mapping · 8. Data Quality, Missing Data and Confidence · 9. Feature Engineering and Position Analysis · 10. Analytical Modules (10.1 Squad · 10.2 Scouting · 10.3 Similarity/Clustering · 10.4 Valuation · 10.5 Undervaluation · 10.6 Role Fit · 10.7 Recruitment Scoring · 10.8 Recommendation · 10.9 Optimization · 10.10 Simulator) · 11. Dashboard · 12. Services and Repository Structure · 13. Configuration · 14. Model Versioning and Reproducibility · 15. Testing · 16. Performance · 17. Acceptance Criteria · 18. Development Order · 19. Football-Analytics Caveats · 20. Agent Operating Rules · 21. Open Items and Decision Register · 22. Resume Positioning and README
**Appendix:** A Default Configuration

---

# 1. Project Identity

**Name:** Premier League Recruitment Intelligence Platform

**What it is:** A data-driven football recruitment and squad-management decision-support platform. Using 2024-25 top-five-league performance data and squads, with Transfermarkt valuations and transfer history, and 2025-26 held back purely as an out-of-time validation season, it:

1. analyzes the strengths and weaknesses of a Premier League club's squad,
2. identifies recruitment needs by position,
3. scouts statistically similar players across the top five European leagues,
4. estimates player market value with supervised machine learning,
5. flags players who are potentially undervalued relative to Transfermarkt,
6. evaluates role fit *(Release 2)*,
7. ranks recruitment candidates with a transparent, decomposable score,
8. builds budget-constrained transfer shortlists *(Release 2)*,
9. presents everything through an interactive Streamlit dashboard.

**Questions the system must answer:**

- Where is this squad weak? Which positions should the club prioritize?
- Which players across the top five leagues could fill those needs?
- Which players have statistical profiles similar to a given target?
- Which players are potentially undervalued according to the model?
- How well does a player fit a given role? *(Release 2)*
- Which shortlist gives the best overall recruitment value under a fixed budget? *(Release 2)*
- What changes when budget, age, position or role requirements change?

**Product goal:** Turn raw football statistics into a transparent, explainable, reproducible decision-support system. It does **not** claim to predict real-world transfers. All outputs are analytical estimates.

---

# 2. Principles and Hard Rules

## 2.1 Product principles

1. **Data-first.** Every recommendation originates from data in the database or from explicitly supplied data. No hardcoded player recommendations, ever.
2. **Explainability.** Every ranking decomposes into named components, each on a 0–100 scale, each shown to the user. No unexplained black-box output.
3. **Reproducibility.** Same dataset + same config + same model version ⇒ same result. Fixed seeds; versioned config; `as_of_date` in config (never `now()`) for anything that feeds a stored score.
4. **Modularity.** Ingestion, analytics, ML, optimization, services and UI are separate modules. Modular monolith; no microservices.
5. **No unnecessary complexity.** Use advanced techniques only where they improve the actual problem.
6. **No leakage.** A model may only use information that would have been available at the point it claims to estimate (Section 10.4).
7. **Honest about missing data.** A null means "not observed". It is never silently turned into zero or an average (Section 8).
8. **Correctness and explainability over breadth and over model complexity.**

## 2.2 Explicitly out of scope — do NOT add

Chatbots, LLMs, generative AI, AI scouting assistants, natural-language query interpreters, LLM-generated scouting reports, conversational interfaces, computer vision, facial/image recognition, betting or gambling functionality, guaranteed transfer predictions, real-time negotiation systems, agent/contact management, **salary prediction** (no reliable dataset), **player medical/injury-risk prediction** (no reliable dataset).

Observed attributes that happen to arrive in the data (e.g. SoFIFA wage, release clause) may be stored as nullable facts but must not be modelled in the MVP.

---

# 3. Scope, Final Decisions and Release Tiers

## 3.1 Final decisions

| ID | Topic | Decision |
|---|---|---|
| D1 | Starting point | **Greenfield.** There is no existing code, squad table or database. Every table starts empty. |
| D2 | Product season | **2024-25 full-season performance stats and squads — the same season supplies both**, superseding the earlier 2025-26-stats-on-2026-27-squads design (see the version note above). This removes the season/squad mismatch entirely. 2024-25 also predates Opta's license termination, so its advanced-stat coverage is likely far more complete than 2025-26's would have been — confirm in the P1.2 audit (Section 4.3). |
| D3 | Validation-only season | The source dataset also ships **2025-26**. Load it into the same fact tables (the `season` column already supports it) but **never surface it in the UI** — no squads, no profiles, no scores displayed for it. It is used only to (a) validate the valuation model out-of-time (train on 2024-25, test on 2025-26 — Section 10.4) and (b) check feature-coverage consistency. This is *not* the "historical seasons" Advanced feature. |
| D4 | Client side vs candidate pool | **Premier League clubs' 2024-25 squad membership is the client side**: squad analysis, needs, recruitment and optimization run *for* a PL club, as it stood in 2024-25. **All players whose 2024-25 club is in one of the five tracked leagues are the candidate pool** (PL, La Liga, Bundesliga, Serie A, Ligue 1). Players outside the five leagues in 2024-25 are out of the candidate pool. |
| D5 | Currency | **EUR throughout.** Transfermarkt is natively EUR. If any figure arrives in another currency or period (e.g. SoFIFA weekly wage), convert and record the rate/factor and date in config; never normalize silently. |
| D6 | Valuation baseline | Transfermarkt market value is the **reference value**; our XGBoost output is the **model value**; their gap drives the undervaluation feature. |
| D7 | Release tiers | Three tiers — MVP, Complete, Deferred (Section 3.2). |
| D8 | Goalkeepers | Goalkeeper stats post-Opta are thin (no post-shot xG, no sweeper actions). **MVP:** goalkeepers appear in squad lists, depth and age analysis only, flagged "limited metrics". They are excluded from valuation, similarity, clustering and recruitment scoring. |
| D9 | Cross-league comparability | Percentiles and performance scores are computed on the **pooled top-5 pool** by position, with a league-relative percentile shown alongside. League is a feature in the valuation model. An optional per-league adjustment multiplier exists in config but defaults to 1.0 (off). The caveat is stated in the README. |
| D10 | Deployment | **Undecided; not blocking.** Build against local PostgreSQL in Docker. Candidates for later: Streamlit Community Cloud + Neon or Supabase. The DB access layer must stay swappable. Do not silently commit to a host — confirm first. |
| D11 | Configuration | All thresholds, weights and role definitions live in version-controlled YAML under `config/`, validated at load by Pydantic (Section 13). |
| D12 | Missing data | The database never stores imputed values. Models use complete-case rows or native NaN handling only (Section 8.3). |
| D13 | Positioning | Resume project: *Data Analytics + Machine Learning + SQL + Optimization + Decision Support*. |
| D14 | Schema | `schema.sql` is the v1.1 baseline. The schema is `schema.sql` plus the numbered migrations in `db/migrations/`, applied in order with `psql -f` (never a loader that splits on semicolons). Current head: migration 001. |

## 3.2 Release tiers

The original documents contradicted each other: the "MVP" list excluded role fit and optimization, while the development phases and acceptance criteria required them. This is resolved as follows.

| Tier | Contents | Gate |
|---|---|---|
| **Release 1 — MVP** | PL squads in PostgreSQL; player profiles and percentiles; squad analysis (depth, position strength, needs); cosine similarity; K-Means archetypes; XGBoost valuation + undervaluation ranking; basic recruitment scoring and ranked shortlist (no role-fit component); basic model versioning; Streamlit dashboard for these. | MVP acceptance criteria (Section 17.1) |
| **Release 2 — Complete** | Role fit (roles only, not club tactical fit); OR-Tools budget optimization with alternative plans; transfer simulator and scenario comparison; league analytics page; full model-evaluation page; deployment. | Full acceptance criteria (Section 17.2) |
| **Deferred** | Club tactical-compatibility profiles; historical seasons in the UI; automated scheduled refresh; multi-objective optimization; contract-expiry analysis; player development trajectories; goalkeeper valuation/scoring; salary or injury modelling (only if a reliable dataset appears). | Not planned |

**Do not start Release 2 work until Release 1 is stable and demonstrably working end to end.**

---

# 4. Data

## 4.1 Why the data stack looks like this

1. **Opta terminated FBref's data license on 20 January 2026.** FBref's advanced tables (`possession`, `gca`, `passing`, `defense`, `keeper_adv`) are empty or near-empty at source. Basic stats (goals, assists, minutes, cards) are unaffected.
2. **No existing squad/player dataset exists** — the build is greenfield.
3. **Transfermarkt blocks naive scraping**, so it cannot be pulled live.

## 4.2 Sources (locked)

| Source | Location | Provides | License note |
|---|---|---|---|
| **Performance stats** | `github.com/m-mahadi/top5-football-dataset` | ~5,693 player-seasons × ~220 columns, top-5 leagues, 2024/25 + 2025/26, merged from FBref + Understat + SofaScore + SoFIFA, with possession-adjusted variants `[VERIFY]` | Scripts are MIT. The underlying data belongs to each upstream source. **Verify terms before any commercial use or public redistribution**; fine for a private portfolio build. |
| **Market values and transfers** | `kaggle.com/datasets/davidcariboo/player-scores` (also `dcaribou/transfermarkt-datasets`) | ~12 tables: `players`, `player_valuations` (500K+ EUR records), `transfers` (87K+), `clubs`, `appearances`, `games`, … `[VERIFY]` | Check current Kaggle/GitHub terms. |

**Not used:** `sergionefedov/global-football-transfer-market-2010-2026` (too few players, overlaps davidcariboo) and `sergionefedov/football-player-analytics-5k-players` (likely redundant with m-mahadi; inspect only if a specific gap appears that neither primary source fills).

**Repository hygiene:** raw data is **never committed**. `data/raw/` is git-ignored; a `scripts/download_data.py` fetches both sources. Tests use tiny synthetic fixtures under `tests/fixtures/`.

## 4.3 Known data gaps (accept; never fabricate)

These feature groups were, in the original (2025-26-primary) design, unavailable or only partly recoverable. Every one is **nullable** in the schema. A null means "not observed", not zero.

**Important given the 2024-25 pivot (D2):** the table below describes 2025-26-style partial coverage. 2024-25 ended in mid-2025, entirely before Opta's 20 January 2026 license termination, so m-mahadi's 2024-25 columns were very likely captured while FBref still had full access. These gaps may be **largely or entirely absent for the product season (2024-25)** and apply mainly to 2025-26, which is now validation-only (D3) and never displayed. **Do not assume either way — confirm per-column in the P1.2 data audit before finalizing the feature set in Section 9.4.**

| Feature group | Status (as documented pre-pivot; re-verify specifically for 2024-25 in the audit) |
|---|---|
| Shot-/goal-creating actions (SCA/GCA) | Possibly incomplete for 2025-26 only; closest proxies `xa`, `xg_chain`, `xg_buildup`, `key_passes` if still needed for either season. |
| Touches by pitch zone (`touches_att_third`, `touches_def_third`, `touches_box`) | Opta-only; check 2024-25 coverage specifically — may be fully present. |
| Pressures | Not in the schema; Opta-derived upstream `[VERIFY]`. |
| Goalkeeper post-shot xG (`psxg`, `psxg_minus_ga`), sweeper actions/90 | Opta-only; check 2024-25 coverage specifically. |
| Progressive passes / progressive carries / passes into final third | Partially recoverable via SofaScore zone-split passing `[VERIFY]` — measure real 2024-25 coverage before the role-fit module leans on them. |

Surface whatever gaps remain in the UI as a **data-completeness / confidence indicator** (Section 8.5), never as a blank or a zero.

## 4.4 Season and squad alignment (simplified under D2)

Because performance stats and squad membership now come from the same season (2024-25), the dual-club display, "is the pull actually current" freshness check, and summer-transfer reconciliation that a 2025-26-stats-on-2026-27-squads design would have needed are **no longer necessary**. A player's club for the product season comes from `squad_membership` (one row per player, club and season; `is_primary_club` marks the club with the most minutes). There is no live "current club" anywhere in the schema (`players.current_club_id` was removed in migration 001). A mid-season mover has two membership rows and appears in both squads; the primary club is the one shown, with the other as "also played for".

What still needs care:

- **Promotion/relegation between 2024-25 and 2025-26** still matters for attributing the *validation-only* 2025-26 stats correctly. `player_season_stats.league_id` always holds the league at the time of that row's season, independent of `clubs.league_id` (which reflects the club's 2024-25 membership) — this now only affects the validation pipeline's correctness, not anything displayed.
- **Squad completeness:** "2024-25 squad" is whatever Transfermarkt's historical records show for each club that season, reconstructed into `squad_membership` (Section 7.1 step 4) from appearances **and** valuation-record clubs, so players with zero appearances are included — not a live pull. The Phase 1 audit must compare per-club headcounts against any squad-size field in the source and flag PL clubs below ~20 players for 2024-25.
- **Players who only have 2025-26 stats** (debuts after 2024-25, moves into the tracked leagues) simply have no 2024-25 squad entry and don't appear in squad analysis — expected, not an error.

## 4.5 Cross-season and temporal-coverage rules (2025-26, validation-only)

2025-26 is loaded only for out-of-time model validation (D3) and is never surfaced in the UI — but the Opta cutoff still fell **mid-2025-26**, so an at-risk column in that season's data may cover only part of the season while `minutes_played` covers all of it (`[VERIFY]`). Dividing a half-season count by full-season minutes would silently deflate the per-90 rate and corrupt the validation check.

1. For every at-risk column, the audit must establish whether its 2025-26 coverage window matches the minutes window (compare against 2024-25, which per Section 4.3 should have full-season coverage).
2. A 2025-26 column that is partially covered in time is treated as **unavailable for that season**, not "low" — exclude it from the validation feature set rather than let it silently bias the out-of-time test.
3. A feature may enter the **valuation model** only if it has a **consistent definition and comparable coverage in both 2024-25 and 2025-26** (required for the out-of-time split in Section 10.4 to mean anything). A feature present only in one season (e.g. SofaScore physical metrics `top_speed_kmh`, `distance_covered_km`, `sprints`, if confirmed season-specific) is display-only and excluded from the model.

## 4.6 Source licensing and use

Verify the license/terms of both datasets before pushing anything to a public repo or deploying publicly, and state this in the README Limitations section. If terms are unclear, deploy the dashboard against derived aggregates only, or keep the deployment private.

---

# 5. Architecture and Stack

```text
   DATA SOURCES  (m-mahadi CSV  +  davidcariboo/Transfermarkt tables)
                           |
                           v
        RAW LAYER  (data/raw — immutable, hashed, git-ignored)
                           |
                           v
   INGESTION: club mapping -> player ID mapping -> validation
          (src/data/: id_mapping, loaders, validation, review queue)
                           |
                           v
                  PostgreSQL  (schema v1.1 + migrations)
                           |
                           v
   FEATURE LAYER  (per-90, percentiles, scores; versioned Parquet cache)
                           |
        +------------------+------------------+
        v                  v                  v
  Squad Engine       Player Engine       Market Engine
        |                  |                  |
        +------------------+------------------+
                           v
          ML PIPELINE: similarity | clustering | valuation
                           |
                           v
          Recruitment scoring  ->  [R2] Role Fit engine, Optimization
                           |
                           v
              SERVICE LAYER (src/services)
                           |
                           v
                     Streamlit UI
```

**Data layers:** Raw (original files) → Clean (validated, canonical rows in PostgreSQL) → Feature (derived metrics used by models; Parquet in `data/processed/`, versioned) → Analytical (model outputs, scores, plans; stored in PostgreSQL with `model_version`).

**Stack:** Python 3.11+, PostgreSQL (Docker locally), SQL, pandas, NumPy, scikit-learn, XGBoost, Google OR-Tools *(R2; `scipy.optimize` only if the problem stays trivial)*, Plotly, Streamlit, Pydantic (config and row validation; Pandera optional), pytest, ruff + black, mypy optional, Docker Compose, GitHub Actions for lint + tests. Database access via SQLAlchemy Core or psycopg — keep it behind `src/db/`.

**Database access rules:** the schema lives in the `recruitment` schema, so every connection must `SET search_path TO recruitment, public` (or schema-qualify names). Migration 001 also sets this as the database default, but the connection layer still sets it explicitly. **Apply SQL files with `psql -v ON_ERROR_STOP=1 -f` (or send each file as one script); never split on `;`**, because the files contain semicolons inside comments and dollar-quoted function bodies. PostgreSQL 15+ (16 in Docker Compose); 12 is the hard minimum (generated columns). Streamlit pages never contain SQL. Training never runs inside UI code. Training and inference are separate entry points.

---

# 6. Database (schema v1.1 + migrations)

`schema.sql` (the v1.1 baseline) plus the numbered migrations in `db/migrations/` are authoritative. Read them; do not re-derive them. Orientation (as of migration 001):

- **Reference:** `leagues`, `clubs`, `seasons` (mirror of the config season roles and snapshot dates, seeded at bootstrap), `config_versions` (one row per loaded config, at most one active), `schema_migrations`
- **Identity:** `players` (canonical) + `player_source_mapping` (resolves every external source's player ID to one `player_id`, with `match_confidence`, `match_method`, `match_rule`, `review_status`) and `player_mapping_candidates`. Unmatched, tied and manually rejected rows are stored with `player_id` NULL. `players.position_group` and `is_versatile` are generated columns; `players.name_normalized` holds the 7.2 output
- **Squads:** `squad_membership` (which clubs a player belonged to in each season; a mid-season mover has one row per club)
- **Stats:** `player_season_stats` (outfield), `player_season_gk_stats` (goalkeepers, separate to avoid a table that is mostly null), optional `player_season_stats_padj`
- **Valuation:** `player_valuations_market` (raw Transfermarkt time series, immutable), `player_valuations_model` (versioned predictions with `reference_value_date`; `value_delta_eur` / `value_delta_pct` are generated columns), `transfers` (natural-key unique; clubs outside the five leagues kept as raw Transfermarkt id and name)
- **Analytics:** `player_similarity`, `player_clusters` (per primary position), `player_scores` (config-versioned performance score, percentiles, completeness, confidence tier and undervalued flag — the stored home for everything the dashboard reads at query time, so a hosted deployment needs no local Parquet)
- **Recruitment / optimization:** `squad_needs`, `recruitment_scores`, `optimization_runs`, `optimization_plans` (one row per alternative plan), `optimization_results`
- **System:** `data_ingestion_log`, `model_runs`
- **Views:** `v_player_per90_stats`, `v_latest_market_value`, `v_market_value_at_snapshot`, `v_undervalued_players`, `v_pl_squads_product_season`, `v_club_summary`. Views that show players or scores are restricted to the product season through `seasons`, so 2025-26 never surfaces (D3), and none of them uses `now()`.

**Rules**

1. **First database task:** apply `schema.sql` and every migration, in order, to a real Postgres instance and confirm they run clean, then run `tests/test_migration_001.sql` (`tests/test_schema.py` does the same in CI against a throwaway container). Do this before writing ingestion code.
2. Raw tables (`player_valuations_market`, `transfers`, stats) are **facts**: never overwritten by model output.
3. Derived metrics (per-90, percentiles, scores) are **not stored as stat columns**. They are views, feature-layer outputs, or rows in `player_scores`, which is keyed by `config_version` so a config change never silently rewrites stored values. Anything that depends on config (completeness, confidence tier, undervalued flag) lives there, never on a fact table.
4. Model outputs are always keyed by `model_version`; retraining never destroys history.
5. Two Transfermarkt values are deliberately distinct and must never be conflated:
   - `reference_value_eur` — the last TM value **on or before** the stats-season snapshot date (`seasons.snapshot_date`), no older than `max_valuation_staleness_days` before it, stored with its date in `reference_value_date`; used for the model-vs-market delta. A later value is never used, because it would leak post-snapshot market movement into the target.
   - **current market value** (`v_latest_market_value`) — the most recent TM value; used as the **acquisition-cost proxy** in recruitment and optimization (times a configurable `fee_premium`, default 1.0; may be calibrated from `transfers` as `transfer_fee / market_value_at_transfer`). It must be no older than `max_cost_value_staleness_days` (default 365) before the dataset's last valuation date (`v_latest_market_value.days_before_dataset_end`); an older value counts as no usable cost.
6. Players with no usable market value are **excluded from cost-based features** (value score, optimization). Never assume zero cost.
7. **Register before you write.** A `model_runs` row must exist before any row that references its `model_version` can be inserted: `player_valuations_model`, `player_clusters`, `player_similarity` and `recruitment_scores` all have a foreign key to it. Training pipelines register the run first, then write outputs.
8. **Register the season and config too.** `seasons` and `config_versions` rows must exist before rows that reference them. Bootstrap seeds `seasons` from config (`product_season`, `validation_only_seasons`, `valuation.snapshot_dates`); `settings.as_of_date` must equal the product season's `snapshot_date` (checked at config load). Every config load registers its hash in `config_versions`.
9. **Model kinds.** Each `model_runs` row has a `model_kind` (`valuation`, `similarity`, `clustering`) and each output table accepts only its own kind (a database foreign key). `recruitment_scores.model_version` and `player_scores.valuation_model_version` are valuation runs. At most one run per `model_name` is active (database-enforced); the pipeline asserts exactly one before serving.
10. **Deletes.** Foreign keys from facts and model outputs to `players` are `ON DELETE RESTRICT`. Duplicate players are merged by repointing their rows to the surviving `player_id` in one transaction and then deleting the duplicate. Only children owned by their parent (`optimization_plans`, `optimization_results`, `player_mapping_candidates`) cascade.

---

# 7. Ingestion and ID Mapping

This is the most error-prone part of the project. It is a first-class module (`src/data/`), not an afterthought.

## 7.1 Order of operations

0. **Seasons and config.** Seed `seasons` from config (product season, validation-only seasons, snapshot dates) and register the config in `config_versions`.
1. **Leagues.** Seed the five tracked leagues (`in_scouting_pool = TRUE`; Premier League also `is_client_league = TRUE`). Also seed any other league needed to hold relegated or newly promoted clubs, with `in_scouting_pool = FALSE`.
2. **Clubs and club mapping — before players.** Load clubs for the **2024-25** membership of the five leagues (the product season), plus every club that appears in the **2025-26** validation-only stats data (including relegated/promoted clubs — needed only for correct stat attribution in validation, not for display). Resolve source club names to `source_club_id_tm` using `data/reference/club_aliases.csv` (e.g. "Manchester Utd" → Manchester United). A club that cannot be resolved is reported and blocks player matching for that club; do not guess.
3. **Players backbone.** Load Transfermarkt `players` into `players` + `player_source_mapping` (`source_system = 'transfermarkt'`). Load scope: players whose **2024-25** club (per `squad_membership`, step 4) is a tracked club, plus any player later matched to a stats row. Do not load the full ~30K-player table.
4. **Season-time club membership (`squad_membership`).** For each stats season, record *which clubs each player belonged to*: the union of Transfermarkt `appearances` aggregates (`membership_source = 'appearances'`, with appearances and minutes `[VERIFY]`) and the club on the valuation record nearest season end (`membership_source = 'valuation_record'`), so squad members with zero appearances are not lost. `is_primary_club` is the club with the most minutes (ties: the later one). This is the join key for matching (see 7.3) and the authoritative source for squads, depth and club summaries (Section 4.4) — there is no separate live-club pull to reconcile against.
5. **Match stats rows** to the backbone (7.3), recording every outcome.
6. **Manual-review loop** (7.5).
7. **Load facts** for accepted mappings only: `player_season_stats`, `player_season_gk_stats` (2025-26 and 2024-25).
8. **Load valuations and transfers** for loaded players only. `player_valuations_market`: from a configurable start date (default 2023-01-01) — enough for both seasons' snapshots and current value, and small enough for free-tier hosts. `transfers`: all rows for loaded players, upserted with `ON CONFLICT` on the natural key (`player_id`, date, from/to Transfermarkt club id) so re-runs add nothing. Clubs outside the five leagues are kept as raw Transfermarkt id and name (`from_club_tm_id`, `from_club_name_raw`, and the `to_` pair), not as `clubs` rows; `from_club_id`/`to_club_id` are set only when the club exists. The source has no transfer-type column: set `transfer_type` only where the audit shows a reliable inference rule, otherwise `unknown`.
9. **Validate** (Section 18, P1.7) and write `data_ingestion_log` entries.

## 7.2 Name normalization

Lowercase; Unicode NFKD and strip diacritics; hyphens/apostrophes/periods → space; collapse whitespace; drop suffix tokens (`jr`, `sr`, `ii`, `iii`); token-sort comparison; handle single-name players (compare the one token to either name field); maintain a hand-curated `data/reference/name_aliases.csv` for transliteration variants that rules cannot solve. Unit-test these rules (Section 15). The result is stored in `players.name_normalized` (and `player_source_mapping.source_name_norm`); search and matching use it, not `full_name`.

## 7.3 Matching cascade

Rules are applied in order; the first matching rule sets `match_method` and `match_confidence`. Confidence values are **rule-based scores, not probabilities**, and live in config.

**Join key.** Stats rows are matched on the player's clubs *in that row's own season* (`squad_membership` for that season, Section 7.1 step 4; any club the player belonged to that season counts), never on one club per player, so a 2025-26 validation row of a summer mover is matched against his 2025-26 clubs.

| Rule | Condition | Method | Default confidence |
|---|---|---|---|
| A | Normalized name exact **and** season-time club matches **and** DOB matches (or age within ±1) | `name_club_age` | 0.99 |
| B | Fuzzy name (token-set similarity ≥ 0.90) **and** season-time club matches **and** age within ±1 | `name_club_age` | 0.92 |
| C | Name exact **and** season-time club matches; no DOB/age on one side | `name_club` | 0.90 |
| D | Name exact **and** DOB matches; club differs (e.g. mid-season mover) | `exact_name` | 0.88 |
| E | Name exact only, unique within the pool | `exact_name` | 0.70 |
| F | More than one candidate ties | — | not auto-accepted; all candidates go to the review queue |
| — | No candidate | — | rejected; goes to the review queue |

`auto_accept_threshold` defaults to **0.85** (configurable). Rows at or above it get `review_status = 'auto_accepted'`; below it, `'needs_review'`. **Stats for `needs_review` rows are held in staging and are not loaded into fact tables** until resolved — this is what keeps a bad join from ever corrupting a fact table.

**Storage of every outcome.** Each stats row gets one `player_source_mapping` row, failures included: tied, unmatched and rejected rows have `player_id` NULL (up to three candidates go in `player_mapping_candidates`). `match_rule` records the exact rule (`A`–`F`, `NONE`, `MANUAL`), because `match_method` alone cannot tell rule A from B or D from E. For `top5_merged`, `source_player_id` is the source's own player id if the audit finds one, otherwise a deterministic stats-row key (hash of normalized name, raw club and birth year or age); it is unique per `source_season`. Rule E (0.70) is below the default threshold on purpose, so it is always reviewed by hand.

**Expected failure rate.** The 4–6% figure quoted for the source repo is *their* internal cross-source join rate. It is a prior, not a forecast for this join. Measure ours, report the queue size per league, and if any league exceeds ~10%, fix aliases before reviewing by hand.

## 7.4 Independent validation of matches

The source repo reports r = 0.967 goal-count agreement across its own sources; do not rely on that. After matching, **cross-check accepted matches against Transfermarkt `appearances`** aggregated for the same season and league competitions: minutes, goals, assists. Defaults: minutes within ±10% or ±90, goals/assists within ±1 (all configurable). A match that fails is downgraded to `needs_review`. The outcome is stored in `player_source_mapping.appearances_check_passed`. Report the pass rate by league. If `appearances` does not cover a season `[VERIFY]`, skip with a logged warning and rely on name/club/age.

## 7.5 Manual-review queue

Export `data/reference/manual_review/review_queue_<date>.csv` with: source row key, raw name, raw club, season, age/DOB, up to three candidate `player_id`s with scores, and an empty `decision` column (a `player_id` or `REJECT`). Import decisions with `match_method = 'manual_review'`, `review_status = 'manual_accepted'` (or `'rejected'`), and a timestamp. A `REJECT` is stored with `player_id` NULL. Automatic re-runs **never overwrite** manual decisions: the database enforces it (an `UPDATE` that would replace a `manual_review` row with a non-manual one is a no-op). A human glance at a few hundred ambiguous rows is cheap; do not engineer fuzzy matching toward 100%.

## 7.6 Position mapping

Canonical positions: `GK, CB, FB, DM, CM, AM, W, ST` → groups `GK` / `DEF` (CB, FB) / `MID` (DM, CM, AM) / `FWD` (W, ST). The mapping lives in `config/positions.yaml`.

| Transfermarkt `sub_position` `[VERIFY]` | Canonical |
|---|---|
| Goalkeeper | GK |
| Centre-Back | CB |
| Left-Back, Right-Back | FB (includes wing-backs; document the caveat) |
| Defensive Midfield | DM |
| Central Midfield | CM |
| Attacking Midfield | AM |
| Left Midfield, Right Midfield, Left Winger, Right Winger | W |
| Second Striker, Centre-Forward | ST |

Transfermarkt is authoritative for `primary_position`. The stats source's position codes are used to populate `secondary_position` (`is_versatile` is derived from it in the database) and `player_season_stats.position_in_season`, and to log group disagreements; they never override Transfermarkt's `primary_position`. `primary_position` is Transfermarkt's *latest* classification, so it can differ from the position a player actually played in 2024-25. The audit reports how often it disagrees with `position_in_season`; percentile pools use `primary_position` by default (config `percentile_position_source`; switching is an owner decision, Section 21.1).

## 7.7 Idempotency and logging

Every load is an upsert on natural unique keys; re-running must produce identical row counts. Raw files are hashed (SHA-256) and the hash is stored in `data_ingestion_log` with rows ingested, rows rejected (with reason codes), timestamps and status. Reproducibility depends on this.

---

# 8. Data Quality, Missing Data and Confidence

## 8.1 Checks before a row enters any model

Player ID exists; club ID exists; position is canonical (a row with no resolvable position is rejected with reason `position_unknown`, never defaulted); minutes ≥ 0; goals, assists and other counts ≥ 0; percentages within [0, 100]; completed ≤ attempted; `nineties ≈ minutes / 90`; duplicates handled (unique constraints; duplicates logged with reason).

## 8.2 Minimum sample

`scouting.min_minutes` (default **450**) is configurable and is **not hardcoded in SQL**. Players below it are still shown but marked **low-sample** and are excluded from rankings, percentile pools and model training.

## 8.3 Null handling (D12)

- **The database never stores an imputed value.** A blank in the source is stored as NULL unless the field is on the config `zero_fill_allowlist`, which may contain only basic counting stats that the audit has confirmed the source reports fully (e.g. goals, assists, cards). Everything else stays NULL.
- **Percentages are recomputed from raw counts** (`passes_completed / passes_attempted`); never average percentages across rows.
- **Similarity and clustering:** use only features with coverage ≥ `min_feature_coverage` (default 0.90) within the position group; train/score on complete-case players; others display "insufficient data for similarity".
- **XGBoost:** native NaN handling, no imputation. **Baseline models** (linear, random forest) use the core feature set, which excludes at-risk columns, so they have no NaNs; otherwise complete-case.
- **Performance score:** if a player lacks some features, renormalize the weights over the present features only when present-weight coverage ≥ `min_weight_coverage` (default 0.85); otherwise the score is null ("insufficient data").

## 8.4 Multi-club seasons

A player who changes club mid-season has more than one row for a season. **Sum raw counts across rows, then recompute rates.** Show the club with the most minutes (`squad_membership.is_primary_club`) as the player's club, with the other club(s) as "also played for".

## 8.5 Data completeness and confidence indicator

`data_completeness_score` = fraction of the player's **position-group scoring features** (the config list, including at-risk ones) that are non-null. It is **not** a fraction of all ~220 columns. It, the confidence tier and the undervalued flag are stored in `player_scores` (config-versioned), not on the stats rows.

Confidence tiers (config defaults):

| Tier | Rule |
|---|---|
| **High** | minutes ≥ 1350 **and** completeness ≥ 0.85 **and** (mapping confidence ≥ 0.95, or `manual_accepted`, or mapping confidence ≥ 0.90 with the 7.4 appearances cross-check passed) |
| **Medium** | minutes ≥ 450 **and** completeness ≥ 0.60 **and** mapping accepted |
| **Low** | everything else — shown, but excluded from undervalued flags and default top-N lists |

Mapping confidence ≥ 0.95 is reachable only through rule A, which needs a DOB or age on both sides; the third route keeps the High tier populated if the audit finds no DOB/age in the stats source. Report the tier distribution at P1.7: an empty High tier is an audit finding, not a silent outcome.

For valuation, additionally show the cross-validated MAE for the player's value bucket. Label it a **data/model reliability indicator, not statistical certainty**.

---

# 9. Feature Engineering and Position Analysis

## 9.1 Rate features

`metric_per90 = metric / minutes * 90`, computed only when `minutes > 0`, from summed raw counts (Section 8.4). Rates are computed in the feature layer; the SQL view covers only a convenience subset.

## 9.2 Age

Age is computed from `date_of_birth` at the config `as_of_date` (stats-season-relative where a model needs age at snapshot). Views compute age at the season's `snapshot_date` (`seasons` table), never `now()`; **nothing that feeds a stored score or a view may use `now()`.**

## 9.3 Possession adjustment

Defensive volume is team-style dependent. If the stats source supplies possession-adjusted variants `[VERIFY]`, defensive features for DEF/DM/CM use them (stored in `player_season_stats_padj`: a commented-out block in `schema.sql`, to be created only if the P1.2 audit confirms the adjusted columns exist). There is deliberately no `is_possession_adjusted` flag on `player_season_stats`: it would imply duplicate rows per player-season, which the unique constraint forbids.

## 9.4 Starting feature sets per position (config; finalize after the audit)

Names are per-90 unless stated. `*` = at-risk (Section 4.3): include only if the audit shows ≥ `min_feature_coverage` **and** temporal consistency (Section 4.5). `(−)` = lower is better. Weights default to equal within a set and live in `config/features.yaml`; they must sum to 1.0 (enforced at config load).

| Position | Candidate features |
|---|---|
| ST | npxg, non_penalty_goals, xa, shots_total, shots_on_target, key_passes, aerial_duels_won, dribbles_completed, touches_box* |
| W | npxg, xa, key_passes, dribbles_completed, crosses_completed, xg_chain, progressive_carries*, dispossessed (−) |
| AM | xa, key_passes, npxg, xg_chain, xg_buildup, dribbles_completed, passes_final_third* |
| CM | pass_completion_pct, xg_buildup, key_passes, tackles_won, interceptions, ball_recoveries, dribbles_completed, progressive_passes* |
| DM | tackles_won, interceptions, ball_recoveries, pass_completion_pct, xg_buildup, aerial_duels_won, progressive_passes* |
| CB | aerial_duels_won, aerial_win_pct, interceptions, clearances, blocks, tackles_won, pass_completion_pct, progressive_passes*, errors_leading_to_shot (−) |
| FB | crosses_completed, key_passes, xa, dribbles_completed, tackles_won, interceptions, xg_buildup, progressive_carries* |
| GK | Display only (D8): save_pct, goals_conceded per 90, clean sheets |

A striker and a centre-back must never be judged on the same feature weights.

## 9.5 Percentiles and performance score

- **Percentile:** rank-based within `(season, position_pool)` (`primary_position` by default, Section 7.6) among players meeting the minimum-minutes rule, pooled across the five leagues (D9). Ties get average rank; `(−)` features are flipped. Also compute the league-relative percentile for display.
- **Performance score (0–100):** `Σ (feature_weight × feature_percentile)` using that position's weights. Percentile-ranking (not raw z-scores) keeps outliers from dominating and puts every feature on a common 0–100 scale (original normalization rule: never add raw goals, value, age or similarity together).
- **Optional league adjustment:** `performance_score × league_multiplier`, where `league_multiplier` is 1.0 unless changed in config. If changed, document the source of the multipliers.

---

# 10. Analytical Modules

## 10.1 Squad Intelligence Engine *(Release 1)*

**Purpose:** show where a PL club is strong and weak and what it should prioritize.
**Inputs:** the club's 2024-25 squad (every `squad_membership` row for the club and season at or above `squad.membership_min_minutes`, default 0, which keeps zero-appearance squad players), each player's 2024-25 performance score, age (at `as_of_date`), minutes.
**Config defaults (all in `config/squad.yaml`):**

| Setting | Defaults |
|---|---|
| `ideal_depth` | GK 2, CB 4, FB 4, DM 2, CM 3, AM 2, W 4, ST 2 |
| `starter_slots` | GK 1, CB 2, FB 2, DM 1, CM 2, AM 1, W 2, ST 1 |
| `age_risk_threshold` (years) | GK 34, CB 32, FB 31, DM 32, CM 32, AM 31, W 30, ST 32 |
| `depth_weights` (top 3) | 0.50 / 0.30 / 0.20, applied to the top `k = min(ideal_depth, 3)` slots and renormalized to sum to 1 over those k |
| `membership_min_minutes` | 0 |
| `need_weights` | weakness 0.35, depth_risk 0.25, age_risk 0.15, performance_gap 0.25 |
| `target_percentile` | 75 (of PL clubs' position strengths) |

**Components** (each on 0–100):

- **Position Strength.** Take the top `starter_slots` *scored* players at the position (performance score exists and minutes ≥ threshold). Strength = minutes-weighted average of their performance scores. Never use headcount alone; two elite players beat three weak ones.
- **Positional Depth Score** = `100 × (0.4 × Quantity + 0.6 × Quality)`.
  *Quantity* = `min(n_players, ideal_depth) / ideal_depth`, counting **all** squad players at the position, scored or not.
  *Quality* = `Σ w_i × performance_i / 100` over the top `k = min(ideal_depth, 3)` slots, where `w_i` are the first k `depth_weights` renormalized to sum to 1 (so a position with `ideal_depth` 2 is not penalized for a third slot it was never meant to have). A slot within those k with **no player** contributes 0 (thin squad → penalty). A slot held by a player **with no stats** is excluded and the remaining weights renormalized (missing data is not weakness).
- **Weakness** = `100 − percentile rank` of the club's position strength among the 20 PL clubs.
- **Depth Risk** = `100 − Depth Score`.
- **Age Risk** = `100 ×` the share of weight, using the same renormalized k weights, held by the top-k players by minutes at the position (ties broken by performance score) who are aged ≥ `age_risk_threshold` at `as_of_date`.
- **Performance Gap** = `100 × max(0, target_strength − club_strength) / target_strength`, where `target_strength` is the `target_percentile` of PL club strengths for that position.

**Need Score** = `w1·Weakness + w2·DepthRisk + w3·AgeRisk + w4·PerformanceGap`. Weakness and Performance Gap are correlated by construction; both are kept because the spec requires them, and weights are configurable. Run a sensitivity check before finalizing defaults. **Recruitment priority** = rank of need score across a club's positions (`squad_needs.priority`, 1 = highest).

**Data-limited positions:** if a position has no scored players (e.g. a promoted club's new signings), strength and need are shown as "insufficient data", the position is flagged, and Low confidence is displayed — it is never rendered as weak or as zero. Stored as `squad_needs.data_limited = TRUE` with `need_score` and `priority` both NULL (enforced by constraint). In recruitment scoring, a candidate for a data-limited position has the Position Need component omitted and the remaining weights renormalized (10.7).

**Outputs:** squad size, average age, average market value (at the season snapshot, as in `v_club_summary`), depth per position, strength per position, strongest/weakest positions, need score with component breakdown, recruitment priorities, data-limited flags.

## 10.2 Player Scouting Engine *(Release 1)*

**Search filters:** name, club, primary position, age, minutes, performance score, estimated value, nationality, league, confidence tier.

**Profile:** *Identity* (name, product-season club and league — the primary club, plus "also played for" where `squad_membership` has a second club — age at the season snapshot, position, nationality, foot) · *Performance* (minutes, matches, goals, assists, xG, xA, key metrics) · *Relative performance* (percentile vs same position pooled, and vs same league) · *Archetype* (cluster) · *Estimated value* vs reference · *Confidence* with data-completeness. Use radar, bar, percentile and scatter charts; no decorative charts. Every number carries a provenance tag: **Observed**, **Derived**, **Model**, or **Optimization** (Section 20, Rule 10).

## 10.3 Similarity and Clustering *(Release 1)*

### Cosine similarity
`player → position-relevant features → standardize (z-score within position group) → complete-case vector → cosine similarity → filter (same primary position by default; cross-position optional) → top N`.
Persist top **25** per anchor per season in `player_similarity` (`method = 'cosine_knn'`, with the `model_version` of a similarity-kind run; `model_version` is part of the unique key, so a new run adds rows instead of overwriting). The pool is the full candidate pool (five leagues) at the same position. For each result show the three features where the pair is closest and the three where they differ most (by standardized difference). Caveat on the page: statistical similarity does not guarantee identical playing style.

### K-Means archetypes
Per **primary position** (CB, FB, DM, CM, AM, W, ST, matching the per-position feature sets of 9.4; goalkeepers are excluded, D8): `eligible players → feature set (coverage ≥ threshold) → StandardScaler → K-Means for K ∈ {3…8} → silhouette + elbow + football interpretability → choose K`. Store K in config; fix `random_state` and `n_init`. **Do not assume clusters are meaningful.** Inspect centroids, then assign human-readable names in `config/cluster_labels.yaml` keyed by `(model_version, position, cluster_label)`; leave any unsupported cluster as "Cluster n (unlabeled)". Silhouette scores on football data are often low; treat silhouette as a guide, not a pass/fail gate.

## 10.4 Valuation Engine *(Release 1)*

**Purpose:** estimate a player's market value from observable attributes. It is an analytical estimate, **not a predicted transfer fee**, and it is labelled **"estimated value at the season snapshot date"**, not a historical forecasting experiment.

### Training set
- Outfield players (D8), season *s*, minutes ≥ `scouting.min_minutes`, mapping accepted, with a Transfermarkt value at the snapshot date for *s* and staleness ≤ `max_valuation_staleness_days` (default 270).
- **Snapshot dates** (config): `2024-25 → 2025-06-01`, `2025-26 → 2026-06-01` — after the final league matchday and before the summer window and the 2026 World Cup. Use the last TM value **on or before** the snapshot date, at most `max_valuation_staleness_days` older than it. The window is one-sided: a later value is never used, and the date used is stored in `reference_value_date`.
- **Training on the full top-5 pool**, not PL-only. The source holds about 5,693 player-seasons over two seasons, roughly 2,800 per season including goalkeepers `[VERIFY]`; after the goalkeeper, minutes and snapshot-value filters expect noticeably fewer. Report the actual training size per season.

### Target
`log1p(market_value_eur)` by default; validate empirically against the raw target. Invert with `expm1`.

### Features
Age at snapshot; primary position (one-hot); stats-season league (one-hot) or a documented league-strength number; log-minutes; core per-90 and rate features that are **consistent across both seasons** (Section 4.5); height. **Forbidden as features:** club identity; any Transfermarkt-derived value (including lagged value, highest-ever value) because it is the target; **contract expiry** (the source holds only the latest contract date, so using it for a past snapshot leaks the future); SoFIFA overall/potential ratings (a derived composite that partly encodes market perception) unless explicitly documented; SoFIFA-sourced `wage_eur_per_year` and `release_clause_eur` (both track market value closely, and 2.2 forbids modelling them); `transfer_fee_eur` and `market_value_at_transfer_eur`; any 2025-26-only feature.

### Models and evaluation
Candidates: Ridge/linear regression, Random Forest, Gradient Boosting, XGBoost. Plus a **context-only baseline** (age + position + league + minutes, no performance features) so the lift from performance data is measurable.

1. **Primary evaluation — out-of-time:** train on 2024-25 → test on 2025-26. Report every metric twice: on all test rows, and on the subset of players **not** in the training season (the same players appearing in both seasons make the all-rows number optimistic). Also report the mean signed log error on the test season as the market-inflation indicator. No season feature is added: a model trained on one season has no season variation to learn from.
2. **Secondary (diagnostic only):** `GroupKFold` grouped by `player_id` over the pooled seasons. Its predictions are never stored as valuations, because folds that train on 2025-26 labels would feed 2026 market information into 2024-25 values (principle 6).
3. **Report:** MAE (€M, the headline), median absolute % error, RMSE, R² (log and EUR space), error by value bucket (<€5M, €5–20M, €20–50M, >€50M), test-set size, validation method, feature list, `model_version`.
4. **Never tune on the test season or fold.** Hyperparameter search uses inner grouped CV on training data only.
5. Choose the final model on validation results; do not claim it "predicts exact transfer fees".

### Stored model values must be out-of-fold
In-sample predictions understate residuals and would corrupt undervaluation. `player_valuations_model.model_value_eur` for the product season (2024-25) is the **out-of-fold prediction of a model trained on 2024-25 rows only** (5-fold `GroupKFold` within that season, fixed seed, grouped by `player_id`), so no 2025-26 label or 2026 market value can influence a stored 2024-25 value. Stored values for 2025-26, if any, come from the 2024-25-trained model (out-of-time). Players without a reference value are scored by a model fitted on all labeled 2024-25 rows. A final refit is saved as an artifact for what-if inference only. Each stored row carries its `reference_value_date`; the undervalued flag lives in `player_scores`, not on the valuation row.

### Explainability
Show model estimate, reference value, and top contributing features per player (tree-model feature attributions, e.g. SHAP `TreeExplainer`; deterministic, not generative).

## 10.5 Undervalued Player Detector *(Release 1)*

`value_gap = model_value − reference_value` (generated column `value_delta_eur`); `value_gap_pct = 100 × value_gap / reference_value` (`value_delta_pct`). **Positive = model above market = potentially undervalued.**

`undervalued_flag = TRUE` only if all of: `value_delta_pct ≥ undervalued_min_pct` (default 25), `value_delta_eur ≥ undervalued_min_eur` (default €2M), minutes ≥ minimum, confidence ≠ Low, reference value present. Rank by `value_delta_eur` within confidence tier and show the performance score alongside. The flag is stored in `player_scores` with the `config_version` and `valuation_model_version` that produced it, so changing a threshold creates a new set of rows instead of silently rewriting old ones.

Language is always **"Potentially undervalued according to the model."** The residual also contains factors the model cannot see — reputation, contract length, injuries, potential, nationality premiums — so it is a screening signal, never proof that a club should buy.

## 10.6 Role Fit Engine *(Release 2)*

Roles and weights live in `config/roles.yaml` (version-controlled; weights per role must sum to **1.0**, enforced at load). `role_fit = Σ (feature_percentile × role_weight)`, scaled 0–100, always with the strongest and weakest contributing attributes shown. A role is **enabled only if every weighted feature meets coverage**; an unsupported role is disabled, never approximated.

Candidate roles from the original spec: Inside Forward, Inverted Winger, Traditional Winger, Deep-Lying Playmaker, Ball-Winning Midfielder, Box-to-Box Midfielder, Ball-Playing Centre-Back, Full Back, Pressing Forward, Target Forward. **Pressures do not exist in this data**, so the original example weights (which gave pressures 0.10 for the Ball-Winning Midfielder) are invalid; rebase on available proxies (e.g. tackles won, interceptions, ball recoveries, pass completion, xG buildup). Pressing Forward in particular may have to be disabled.

Club-level tactical compatibility is **Deferred**. If ever built, call it a *statistical tactical compatibility score*; statistics are only a proxy for tactics.

## 10.7 Recruitment Scoring Engine *(Release 1 basic; Release 2 adds role fit)*

For a (client club, candidate) pair:

```text
Recruitment Score = Σ ( effective_weight_c × component_c )      each component in 0–100
```

**Default weights (full model):** Performance 0.25 · Role Fit 0.20 · Value 0.20 · Position Need 0.15 · Age Fit 0.10 · Similarity 0.10. These are starting defaults, not universal truths.

**Missing components.** Role Fit (until Release 2), Similarity (when no reference player is chosen) and Position Need (when the client's position is data-limited, 10.1) are omitted, and the remaining weights are **rescaled to sum to 1.0**; `overall_score` is therefore always defined. With Role Fit and Similarity omitted the effective weights are ≈ Performance 0.357, Value 0.286, Need 0.214, Age 0.143. The UI shows the effective weights it used.

| Component | Definition (0–100) |
|---|---|
| **Performance** | The candidate's performance score for his primary position (Section 9.5). |
| **Value** | `0.5 × Undervaluation + 0.5 × Efficiency` (weights configurable). *Undervaluation* = percentile rank, within primary position, of `value_delta_pct` clipped to [−100, +300]. *Efficiency* = percentile rank, within primary position, of `performance_score / log10(1 + max(cost, cost_floor)/€1M)` (default `cost_floor` €2M). Cheapness alone must not win, within a stated range: with every other component equal, a poor player (performance ≤ 40) costing at least €10M must not have a higher Efficiency than an elite player (performance ≥ 75) costing at most 5× as much (this is the property test). Below roughly €4M the formula deliberately favours cheap players (a 20-rated player at the €2M floor scores 41.9 against 36.7 for an 80-rated player at €150M); `cost_floor` and the 50/50 `value_split` bound that effect, and it is documented rather than tested. |
| **Age Fit** | 100 inside the user's `[age_min, age_max]` (default 18–32); linear decay to 0 over `age_decay_years` (default 4) outside it. |
| **Position Need** | The client club's `need_score` for the candidate's primary position × position-match factor (1.0 same primary position; 0.5 same group; otherwise ineligible by default). |
| **Similarity** | Cosine similarity to the reference player, clipped to [0, 1] × 100. Present only if a reference player is chosen. |
| **Role Fit** | `role_fit_score` for the chosen role (Release 2). |

**Cost** = current market value × `fee_premium`, no older than `max_cost_value_staleness_days` (Section 6, rule 5). Never raw-add goals, value, age or similarity; every component has a documented normalization.

**Eligibility filters** (applied *before* scoring, for speed and clarity): position match; minutes ≥ threshold; age band; confidence ≠ Low (default); reference value and cost present; cost ≤ budget; candidate has no `squad_membership` row at the client club for the product season; candidate's primary club in the product season is in a tracked league; any user-specified exclusions.

**Explainability.** Always display the exact breakdown, e.g. `Performance 22.8/25 · Role 18.5/20 · Value 16.4/20 · Need 13.5/15 · Age 8.8/10 · Similarity 8.1/10 · Total 88.1/100` (denominators are the effective weights × 100).

**Persistence.** `recruitment_scores` is a **batch snapshot under default config** (no reference player, default age band), tagged with `config_version` and `weights_json`; `model_version` is the valuation run, and `config_version` is part of the unique key, so two configs can coexist. Interactive scenarios (custom age band, reference player, budget) are recomputed in memory by the service layer from stored model outputs and are not persisted, apart from optimization runs.

## 10.8 Recruitment Recommendation Engine *(Release 1; optimization step in Release 2)*

**Input:** client club, budget, positions needed, max players, age min/max, minimum minutes, minimum performance, preferred roles (R2), optional reference player.

```text
1. analyze squad (needs)           7. cost and value score
2. filter eligible candidates      8. recruitment score
3. performance score               9. rank candidates + breakdown
4. role fit (R2)                  10. [R2] budget optimization
5. similarity (if reference)      11. return shortlist / plan
6. model value + reference value
```

## 10.9 Transfer Optimization Engine *(Release 2)*

**Model:** choose a subset of eligible candidates that maximizes total recruitment score subject to constraints. Binary `x_i ∈ {0,1}`.

- **Objective:** maximize `Σ round(100 × score_i) × x_i` (OR-Tools **CP-SAT** needs integer coefficients).
- **Budget:** `Σ cost_i × x_i ≤ budget`, with costs in integer units of €100k.
- **Count:** `Σ x_i ≤ max_players`.
- **Position requirements:** per position, `min ≤ Σ x_i ≤ max`.
- **Optional:** minimum average role fit. Age is handled by eligibility filtering; use hard age constraints only where necessary.

**Alternative plans** (Plan 1…K, default K=3): after each solve, add a no-good cut `Σ_{i∈S_k} x_i ≤ |S_k| − 1` for each earlier solution `S_k` and re-solve. **Reproducibility:** one solver worker, fixed `random_seed`, fixed time limit; store `solver_status`, `objective_value` and the seed. **Infeasible** requests return status `INFEASIBLE` with the reason (and, when computable, the minimum budget that would make the request feasible) — never a silent empty plan. Budget of zero returns an empty plan with a clear message.

**Output:** selected players with position, cost, score and component breakdown; total cost; remaining budget; positions filled; projected squad metric improvement (10.10); alternatives. Stored in `optimization_runs` (inputs, `config_version`, `model_version`, seed), `optimization_plans` (one row per plan, each with its own `solver_status`, `objective_value` and `total_cost_eur`) and `optimization_results` (the players in each plan).

## 10.10 Transfer Simulator and Squad Improvement Estimate *(Release 2)*

The user builds a package by adding/removing candidates; the page recomputes instantly: total estimated cost, remaining budget, positions filled, average age, average performance, average role fit, recruitment score, and **projected squad metric improvement**.

`improvement = after − before`, where *before* is the club's current per-position strengths (10.1) and *after* recomputes them with the candidates added to the roster (starters = top `starter_slots` by performance). Report per-position deltas and a slot-weighted squad total. Call it **"Projected squad metric improvement"**; it is a scenario-analysis output, **not** a claim about league position or results.

---

# 11. Dashboard

## 11.1 Pages

The original documents disagreed on page count (ten pages in one place, eight files in the repo tree). Final list:

| File | Page | Tier |
|---|---|---|
| `Home.py` | **Overview** — clubs/players counts, top performers, potentially undervalued players, clubs with highest recruitment need, league-wide position trends | R1 |
| `01_Squad_Analysis.py` | Select a PL club: squad list, average age, depth, position strength, strongest/weakest positions, recruitment priorities, data-limited flags | R1 |
| `02_Player_Scout.py` | Search, profile, percentiles, archetype, estimated value | R1 |
| `03_Similar_Players.py` | Target player + position + N → similar players, scores, key similarities/differences | R1 |
| `04_Valuation.py` | Model value, reference value, gap, model metrics summary, important features | R1 |
| `05_Recruitment.py` | Club, budget, positions, age, constraints → ranked shortlist with score breakdown; **Optimize** tab added in R2 | R1 / R2 |
| `06_Role_Fit.py` | Player + role → role fit, strongest/weakest metrics | R2 |
| `07_Transfer_Simulator.py` | Build and compare transfer packages | R2 |
| `08_League_Analytics.py` | Age vs value, performance vs value, position distributions, club squad values, archetypes, top performers | R2 |
| `09_Model_Evaluation.py` | Developer/admin: MAE/RMSE/R², silhouette, model/feature/dataset versions | R2 |

## 11.2 UI principles

Clean, football-themed but professional; information-dense without clutter; tables, KPI cards, sortable rankings, interactive filters and charts; no excessive animation; a consistent colour hierarchy.

**Data-honesty rules (mandatory):**

- Show a **confidence badge** (High/Medium/Low) wherever a player-level score or value appears.
- Show **"also played for: Club X (n min)"** next to the primary club for any player with more than one `squad_membership` row in the season.
- Show **provenance tags** (Observed / Derived / Model / Optimization) on every figure.
- Mark **low-sample** players; show **"insufficient data"** rather than blank or zero.
- Footer caveats on valuation, similarity, role fit, undervaluation and improvement pages (Section 19).

## 11.3 User journeys

- **A — Analyze a club:** select a club → squad analysis → a position is flagged weak → open Recruitment → filter by position → rank candidates → compare → build a plan.
- **B — Replace a player:** Player Scout → pick a target → Similar Players → apply age/value filters → check valuation (and role fit in R2) → add to shortlist.
- **C — Optimize a budget *(R2)*:** choose club → enter budget → required positions → age/performance limits → run optimization → view best package → compare alternatives.

---

# 12. Services and Repository Structure

**Service layer** (the original spec required it but omitted it from the repo tree): `data_service`, `squad_service`, `player_service`, `similarity_service`, `valuation_service`, `role_fit_service` *(R2)*, `recruitment_service`, `optimization_service` *(R2)*. Streamlit pages call services only; services call repositories; repositories hold all SQL.

```text
premier-league-recruitment-intelligence/
├── README.md
├── PROJECT_CONTEXT.md                  # this file
├── pyproject.toml   requirements.txt   .env.example   .gitignore
├── docker-compose.yml                  # local PostgreSQL
├── .github/workflows/ci.yml            # ruff + black --check + pytest (Postgres service)
│
├── config/                             # version-controlled YAML (D11)
│   ├── settings.yaml  matching.yaml  positions.yaml  features.yaml
│   ├── squad.yaml  valuation.yaml  recruitment.yaml
│   ├── cluster_labels.yaml
│   └── roles.yaml                      # R2
│
├── db/
│   ├── schema.sql                      # schema v1.1 baseline
│   └── migrations/                     # numbered, applied in order (001_review_fixes.sql)
│
├── scripts/
│   ├── download_data.py   bootstrap_db.py   run_ingestion.py
│   ├── export_review_queue.py   import_review_decisions.py
│   ├── build_features.py   run_similarity_clustering.py   train_valuation.py
│   ├── compute_squad_needs.py   run_recruitment_batch.py   run_optimization.py (R2)
│
├── app/
│   ├── Home.py
│   ├── pages/                          # per Section 11.1
│   └── components/  (charts.py tables.py filters.py cards.py)
│
├── src/
│   ├── config/        settings.py (Pydantic loaders + validation)
│   ├── data/          ingestion.py  club_mapping.py  id_mapping.py  name_normalization.py
│   │                  cleaning.py  validation.py  feature_engineering.py
│   ├── db/            connection.py  models.py  queries.py  repositories.py
│   ├── analytics/     squad_analysis.py  player_profiles.py  percentiles.py  league_analysis.py
│   ├── ml/            similarity.py  clustering.py  valuation.py  preprocessing.py  evaluation.py
│   ├── role_fit/      role_scoring.py                      # R2 (club_fit.py deferred)
│   ├── recruitment/   eligibility.py  scoring.py  shortlist.py  optimization.py (R2)
│   ├── services/      one module per service above
│   └── utils/         logging.py  caching.py  helpers.py
│
├── data/
│   ├── raw/           # git-ignored, hashed
│   ├── interim/       # staging (season-time club table, held review rows)
│   ├── processed/     # versioned feature Parquet
│   └── reference/     # club_aliases.csv  name_aliases.csv  manual_review/
│
├── models/            valuation/  clustering/  preprocessing/     # artifacts + metadata
├── notebooks/         01_data_audit  02_feature_engineering  03_similarity  04_clustering  05_valuation
├── tests/             fixtures/  test_schema.py  test_migration_001.sql  test_ingestion.py  test_matching.py  test_data.py
│                      test_squad.py  test_similarity.py  test_valuation.py  test_recruitment.py
│                      test_role_fit.py  test_optimization.py
└── docs/              architecture.md  database.md  methodology.md  model_card.md
                       data_audit.md  data_dictionary.md  decisions.md
```

---

# 13. Configuration

Nothing that is a threshold, weight, role definition, snapshot date or business rule is hardcoded. YAML files in `config/` are loaded and **validated by Pydantic at startup** (weights sum to 1.0, positions are canonical, referenced features exist). The config version/hash is recorded with every model run and stored score. Appendix A shows the key defaults.

---

# 14. Model Versioning, Reproducibility and Explainability

- Each run records: model name, `model_version` (e.g. `val_xgb_v1.0_2026-10-07`), `dataset_version` (derived from the ingestion file hashes), `feature_version`, config hash, training date, metrics, feature list, hyperparameters, artifact path — in the `model_runs` table and a JSON sidecar next to the artifact. At most one run per `model_name` is `is_active` (database-enforced); the pipeline asserts exactly one before serving. Views and the UI read the active run. Every run has a `model_kind`, and `model_version` may be up to 64 characters.
- Fixed seeds everywhere (cross-validation splits, K-Means, XGBoost, CP-SAT). Re-running with the same dataset, config and code reproduces results.
- Streamlit caches are keyed on `model_version` and `dataset_version`, so stale outputs cannot be shown after a refresh; provide an explicit refresh control.
- Valuation explainability: estimate, reference value and top contributing features. Recruitment explainability: the exact component breakdown (Section 10.7). This matters more than model complexity.

---

# 15. Testing Strategy

**Unit tests (every non-trivial scoring or transformation function):** name normalization (diacritics, hyphens, suffixes, single names); club alias resolution; each matching rule A–F; per-90 and multi-club aggregation; percentile ranking (ties, `(−)` direction); performance-score weight renormalization and null handling; config validation (weights sum to 1.0); position-strength, depth, age-risk and need scores; age-fit decay; value score (**property test:** with all other components equal, a poor player (≤ 40) costing at least €10M never has higher Efficiency than an elite player (≥ 75) costing at most 5× as much; see 10.7); recruitment weight renormalization when components are missing; cosine similarity; valuation preprocessing (snapshot date selection, staleness filter); **a guard test that forbidden features (Section 10.4) can never appear in the feature list**; OOF folds (**no `player_id` appears in both train and validation**); budget arithmetic; optimization constraints and alternative-plan cuts.

**Integration tests:** `schema.sql` and all migrations apply cleanly to a fresh Postgres, and `tests/test_migration_001.sql` passes; fixture ingestion end to end and **idempotent on re-run**; FK integrity; `database → service → dashboard data`; `club → squad analysis → candidates → (R2) optimization`.

**Edge cases:** player with 0 minutes; missing position; missing market value; duplicate players; club with too few players at a position; promoted club with no stats; player with two clubs in a season; player who changed league; no candidates meeting constraints; budget of zero; one-player squad; missing role-fit features; infeasible optimization.

**Fixtures:** small synthetic CSVs under `tests/fixtures/`. Tests never depend on the raw datasets or the network. CI runs `ruff`, `black --check`, `pytest`.

---

# 16. Performance and Indexing

- Indexes are defined in the schema; add others only from observed query patterns (profile first). Typical hot paths: `squad_membership(club_id, season)`, `players(position_group)`, `player_season_stats(player_id, season)`, `player_valuations_market(player_id, valuation_date DESC)`, `recruitment_scores(target_club_id, overall_score DESC)`.
- Cache expensive work (feature frames, similarity matrices, cluster outputs, model loading) with `st.cache_data` / `st.cache_resource`, keyed per Section 14. Static feature transforms must not rerun per interaction. Model inference must be fast.

---

# 17. Acceptance Criteria

## 17.1 Release 1 — MVP

- **Data:** all five leagues' clubs loaded; all 20 PL 2024-25 clubs present with plausible squads (audit-checked for completeness); players link to clubs; 2024-25 stats queryable (2025-26 loaded for validation only); mapping coverage and manual-review queue size reported; validation passes (FKs, duplicates, ranges, null rates); ingestion is idempotent.
- **Squad analysis:** any PL club can be selected; depth, position strength, and need (with components) are shown; data-limited positions are flagged.
- **Scouting:** a player can be searched; profile metrics and percentiles shown; similar players retrieved.
- **ML:** K-Means runs with a stored K; similarity ranking works; the valuation model trains; temporal-holdout and grouped-CV metrics are available; undervalued list built from out-of-fold values.
- **Recruitment:** user sets budget and constraints; candidates are filtered and ranked with a score breakdown.
- **UI:** all R1 pages accessible; no unhandled errors; charts respond to filters; confidence badges and provenance tags present; understandable without reading source.
- **Quality:** CI green; README with Limitations (Opta gap, licenses, season scope: 2024-25 product season with 2025-26 validation-only).

## 17.2 Release 2 — Complete

R1 plus: role fit with enabled/disabled role logic; optimization produces a best plan and K alternatives, handles infeasibility, is reproducible; simulator; league analytics; model-evaluation page; deployed dashboard; full README (Section 22) with screenshots, model evaluation table, data dictionary, methodology and model card.

---

# 18. Development Order

Do not start the dashboard before Phase P1 is fully validated, and do not build pages for analytics that do not yet exist (a throwaway inspection notebook is fine). Each phase ends at an **exit gate**; do not proceed past a failed gate.

## Release 1 — MVP

**P1 — Data Foundation** *(expanded: a real two-source ingestion problem)*

| Step | Task |
|---|---|
| P1.1 | Stand up PostgreSQL (Docker). Apply `schema.sql` and all migrations in order with `psql -f`; run `tests/test_migration_001.sql`. Confirm it runs clean. |
| P1.2 | **Data audit** — download both datasets and write `docs/data_audit.md` answering: row grain of the stats CSV (player-season vs player-season-club); per-season/league row counts; null rate per column per season (**specifically: does 2024-25 have materially better at-risk-column coverage than 2025-26, per Section 4.3?**); temporal coverage of at-risk columns within 2025-26 (Section 4.5); which player-ID, DOB/age and possession-adjusted columns exist; actual coverage of progressive passes/carries; position vocabularies in both sources; season label formats; Transfermarkt tables present, date ranges of `player_valuations` and `appearances`, 2024-25 squad completeness per PL club, promoted/relegated-club coverage between 2024-25 and 2025-26. Every `[VERIFY]` in this file gets resolved here, and any contradiction is reported back before continuing. |
| P1.3 | Seed seasons, config version and leagues; build club alias file; load clubs; resolve club names. |
| P1.4 | Load Transfermarkt players backbone + `player_source_mapping` (`transfermarkt`). |
| P1.5 | Build `squad_membership`; run the matching cascade; validate against `appearances`; export the review queue; import decisions. Report queue size per league. |
| P1.6 | Load `player_season_stats` / `player_season_gk_stats` (2025-26 and 2024-25), `player_valuations_market`, `transfers`. |
| P1.7 | **Validate:** row counts per league and season; null rates; duplicates; FK integrity; value ranges; per-club squad sizes; mapping-coverage and confidence distribution; idempotent re-run. |
| P1.8 | Write `src/db/repositories.py` (reusable queries) before any analytics touches raw SQL. |

*Exit gate:* P1.7 passes and results are documented; open items from the audit are reported (Section 21).

**P2 — Analytics Foundation:** per-90 features; finalize feature sets from audit results; percentiles; performance scores; squad strength, depth and need scores. *Gate:* squad analysis runs for all 20 PL clubs and handles data-limited positions.

**P3 — Player Intelligence:** profiles; similarity (stored top-25); K-Means with K selection and labels. *Gate:* similarity and clustering reproducible; silhouette/elbow documented.

**P4 — Valuation:** build snapshot dataset; baselines; model comparison; temporal + grouped evaluation; OOF values; undervaluation flags; `model_runs` entry. *Gate:* metrics reported with the context-only baseline; forbidden-feature and group-leak tests pass.

**P5 — Basic Recruitment:** eligibility, cost, value/age/need scores, recruitment score and breakdown; batch `recruitment_scores`. *Gate:* end-to-end `club → needs → ranked candidates` works; property tests pass.

**P6 — Dashboard (MVP pages)** wired through services. **P7 — MVP hardening:** tests, CI, README, MVP deployment decision (Section 21). *Gate:* Section 17.1.

## Release 2 — Complete

**P8 — Role fit** (roles, config, availability gating). **P9 — Optimization** (CP-SAT, alternatives, infeasibility handling, persistence). **P10 — Simulator, league analytics, model-evaluation page.** **P11 — Final testing, deployment, documentation, screenshots.** *Gate:* Section 17.2.

---

# 19. Football-Analytics Caveats (wording rules)

Never overclaim. Use these framings in code, UI and README:

- **Market value:** model-estimated value is not a guaranteed transfer price.
- **Role fit:** statistics are only a proxy for tactical compatibility.
- **Similarity:** statistical similarity does not guarantee identical playing style.
- **Squad improvement:** "projected squad metric improvement" is scenario analysis, not a forecast of league position.
- **Undervaluation:** "Potentially undervalued according to the model"; a gap does not prove a club should buy.
- **Cross-league:** pooled percentiles do not adjust for league strength unless a documented multiplier is applied.
- **Season scope:** both stats and squads are 2024-25; 2025-26 is loaded only for model validation and is never shown.
- **Missing data:** a lower-completeness or Low-confidence player is not a worse player; it is a less-observed one.

---

# 20. Agent Operating Rules (binding)

1. Read this file in full, then `schema.sql` and the migrations, before making architectural decisions.
2. **Verify, don't assume.** Every `[VERIFY]` statement must be checked against the real files and recorded in `docs/data_audit.md`. If reality contradicts this document, stop work on the affected module, report it, and propose an amendment — do not silently work around it.
3. Do not redesign the schema without a documented reason in `docs/decisions.md`. After v1.1, change it only through numbered migrations.
4. Prefer extending working code over rewriting it.
5. No database logic inside Streamlit page code.
6. No ML training inside user-interaction code.
7. Keep training and inference separate.
8. Every important threshold and weight is configurable and version-controlled.
9. Write tests for every non-trivial scoring or transformation function.
10. **Never fabricate missing football data.** Clearly distinguish *observed data*, *derived statistics*, *model predictions*, and *optimization outputs* (UI provenance tags).
11. Never describe a model output as guaranteed real-world truth.
12. **Do not add** an LLM, chatbot, AI assistant, generative AI, or natural-language scouting of any kind.
13. No unnecessary microservices — modular monolith.
14. Prioritize correctness and explainability over model complexity.
15. Document all major assumptions.
16. Do not build Release 2 features before Release 1 is stable and passes its gate.
17. Do not silently decide the open items in Section 21 — flag them back.

---

# 21. Open Items and Decision Register

## 21.1 Report back; do not silently decide

| Item | Action |
|---|---|
| **Deployment host** | Build locally first. Do not choose Neon vs Supabase vs Render without confirmation; keep the DB layer swappable. |
| **Dataset licenses** | Verify both before any public push or public deployment; record the outcome in the README Limitations. |
| **SofaScore progression coverage** (progressive passes/carries, final-third passes) | Report the real coverage figure after P1.2, and before feature sets are finalized (P2) and before role fit (P8). |
| **Match-confidence threshold** (0.85 suggested) | Report the resulting manual-review queue size per league so the threshold can be tuned. |
| **Temporal coverage of at-risk columns** | Report whether any 2025-26 advanced column covers only part of the season (Section 4.5). |
| **Squad completeness** | Report any PL club with fewer than ~20 players, and how promoted-club players are covered. |
| **Acquisition-cost timing** | Section 6 rule 5 prices candidates at the latest Transfermarkt value (the dataset's last records, mid-2026), while stats and squads are 2024-25 (snapshot 2025-06-01). Implement as written, then report whether cost should instead be the 2024-25 snapshot value so the whole product world sits at one point in time. `v_club_summary` already uses snapshot values. |
| **Position source for percentile pools** | Pools use Transfermarkt's latest `primary_position` by default (`percentile_position_source`). After the audit, report how often it disagrees with the stats source's `position_in_season`, by group and by exact position, and whether switching is warranted. Do not switch without confirmation. |

## 21.2 Decisions the owner may veto

| Decision | Alternative if vetoed |
|---|---|
| **D2** — the audit shows 2024-25 advanced stats are also missing or partial | Keep 2024-25 and restrict every feature set to core columns (drop all `*` features, so the 9.4 sets shrink), and let the lower completeness show in the confidence tier. Revisit the season choice only if core coverage also falls below `min_feature_coverage`. |
| **D3** — load 2025-26 as validation-only data | Skip loading 2025-26; evaluate with grouped K-fold on 2024-25 only and label the valuation strictly "estimated value at the season snapshot date"; the out-of-time test disappears. |
| **D8** — goalkeepers excluded from valuation/similarity/clustering/scoring in MVP | Add a minimal goalkeeper model in R2 using the few reliable metrics (save %, goals conceded, clean sheets), flagged Low confidence. |
| **D9** — pooled cross-league percentiles, no league adjustment by default | Per-league z-scores or documented league-strength multipliers. |
| **Out-of-fold stored valuations** | In-sample predictions (not recommended; inflates undervaluation signals). |
| **Two-tier release split (3.2)** | One release with everything; higher risk of an unfinished dashboard. |

---

# 22. Resume Positioning, Deliverables, README

**Positioning:** *Data Analytics + Machine Learning + SQL + Optimization + Decision Support* — not "a football ML project". Title: *Premier League Recruitment Intelligence Platform*. Technology line: *Python, Pandas, NumPy, PostgreSQL, SQL, scikit-learn, XGBoost, OR-Tools, Plotly, Streamlit*.

**Deliverables:** deployed dashboard; GitHub repository; clean README; architecture diagram; ER diagram; screenshots; model-evaluation table; data dictionary; methodology document; sample recruitment scenario; tests; model/version metadata.

**README structure:** 1 Project Overview · 2 Problem Statement · 3 Key Features · 4 Architecture · 5 Tech Stack · 6 Data Model · 7 ML Methodology · 8 Recruitment Scoring · 9 Optimization Method · 10 Dashboard Screenshots · 11 Installation · 12 Environment Variables · 13 Running Locally · 14 Model Training · 15 Testing · 16 Deployment · 17 **Limitations** (Opta data gap, dataset licenses, season scope, pooled-league caveat, goalkeeper scope) · 18 Future Scope (club tactical profiles, historical seasons, scheduled refresh, contract-expiry analysis, development trajectories, multi-objective optimization).

**One-sentence summary:**

> A Premier League data intelligence platform that combines squad analytics, player similarity, machine-learning valuation, role-fit scoring and budget-constrained optimization to generate explainable football recruitment recommendations — built on 2024-25 top-five-league performance data and squads (2025-26 held out for validation) and real Transfermarkt valuations and transfers.

**Definition of success:** a user can go from *"this club needs a new midfielder"* to *"these are the strongest eligible candidates, this is how they compare statistically, this is their estimated and market value, this is their role fit, this is their value-for-money score, and this is the best combination within budget"* — every step backed by stored data, transparent calculations, validated models, configurable scoring, reproducible optimization and an understandable UI.

---

# Appendix A — Default Configuration (starting values)

```yaml
# config/settings.yaml
settings:
  as_of_date: "2025-06-01"          # product-season reference date (2024-25 season end); must equal seasons.snapshot_date of the product season (checked at load); never now() for anything that feeds a stored score
  product_season: "2024-25"
  validation_only_seasons: ["2025-26"]
  currency: EUR
  random_seed: 42
tracked_leagues: [Premier League, La Liga, Bundesliga, Serie A, Ligue 1]
client_league: Premier League

scouting:
  min_minutes: 450
  default_top_n: 10
  min_feature_coverage: 0.90        # similarity / clustering feature selection
  min_weight_coverage: 0.85         # performance-score renormalization
  percentile_position_source: primary_position   # or position_in_season (owner decision, 21.1)

# config/matching.yaml
matching:
  auto_accept_threshold: 0.85
  scores: {A: 0.99, B: 0.92, C: 0.90, D: 0.88, E: 0.70}
  fuzzy_name_min_similarity: 0.90
  age_tolerance_years: 1
  appearances_check: {minutes_rel_tol: 0.10, minutes_abs_tol: 90, goals_abs_tol: 1}
  zero_fill_allowlist: []           # populate only after the audit confirms source conventions

confidence:
  high:   {min_minutes: 1350, min_completeness: 0.85, min_mapping_confidence: 0.95, alt_mapping_confidence_with_appearances_check: 0.90}
  medium: {min_minutes: 450,  min_completeness: 0.60}

# config/squad.yaml
squad:
  ideal_depth:       {GK: 2, CB: 4, FB: 4, DM: 2, CM: 3, AM: 2, W: 4, ST: 2}
  starter_slots:     {GK: 1, CB: 2, FB: 2, DM: 1, CM: 2, AM: 1, W: 2, ST: 1}
  age_risk_threshold: {GK: 34, CB: 32, FB: 31, DM: 32, CM: 32, AM: 31, W: 30, ST: 32}
  depth_weights: [0.50, 0.30, 0.20]   # the first k = min(ideal_depth, 3) are used, renormalized to sum to 1
  depth_blend: {quantity: 0.4, quality: 0.6}
  need_weights: {weakness: 0.35, depth_risk: 0.25, age_risk: 0.15, performance_gap: 0.25}
  target_percentile: 75
  membership_min_minutes: 0         # 0 keeps zero-appearance squad players

# config/valuation.yaml
valuation:
  target_transform: log1p           # validate against raw
  snapshot_dates: {"2024-25": "2025-06-01", "2025-26": "2026-06-01"}
  max_valuation_staleness_days: 270   # counted back from the snapshot date (one-sided)
  max_cost_value_staleness_days: 365  # cost proxy vs dataset end (v_latest_market_value.days_before_dataset_end)
  candidate_models: [ridge, random_forest, gradient_boosting, xgboost]
  context_only_baseline: true
  oof: {n_splits: 5, group_by: player_id, train_seasons: [product_season]}
  undervalued: {min_pct: 25, min_eur: 2000000}
  forbidden_features: [club_id, contract_expiry_date, market_value_eur,
                       highest_market_value_eur, sofifa_overall, sofifa_potential,
                       wage_eur_per_year, release_clause_eur,
                       transfer_fee_eur, market_value_at_transfer_eur]

similarity: {top_n_stored: 25, default_scope: same_primary_position}
clustering: {candidate_k: [3, 4, 5, 6, 7, 8], n_init: 20}

# config/recruitment.yaml
recruitment:
  weights: {performance: 0.25, role_fit: 0.20, value: 0.20, need: 0.15, age: 0.10, similarity: 0.10}
  renormalize_missing_components: true
  value_split: {undervaluation: 0.5, efficiency: 0.5}
  cost_floor_eur: 2000000
  fee_premium: 1.0
  age: {min: 18, max: 32, decay_years: 4}
  position_match_factor: {same_primary: 1.0, same_group: 0.5}
  exclude_low_confidence: true

optimization:                        # Release 2
  solver: cp_sat
  num_workers: 1
  random_seed: 42
  time_limit_seconds: 30
  cost_unit_eur: 100000
  alternative_plans: 3
```
