-- ============================================================================
-- Premier League Recruitment Intelligence -- PostgreSQL Schema v1.1
-- ============================================================================
-- This file is the sole authority for the database. Apply it as is; any later
-- change goes in a numbered migration under db/migrations/, not here.
--
-- Naming: the Release-2 scoring component is called "Role Fit" throughout
-- the plan (not "Tactical Fit") -- the column here is role_fit_score,
-- matching that terminology exactly, not tactical_fit_score.
--
-- Season scope : see PROJECT_CONTEXT.md D2/D3 for the locked product season
--                and the validation-only season.
-- Data sources : m-mahadi/top5-football-dataset (performance stats)
--                davidcariboo/player-scores (Transfermarkt: values, transfers)
-- ============================================================================

CREATE SCHEMA IF NOT EXISTS recruitment;
SET search_path TO recruitment, public;

-- ============================================================================
-- 1. REFERENCE DATA
-- ============================================================================

CREATE TABLE leagues (
    league_id SERIAL PRIMARY KEY,
    league_name VARCHAR(100) NOT NULL, -- 'Premier League'
    country VARCHAR(100) NOT NULL,
    tier SMALLINT NOT NULL DEFAULT 1,
    source_code VARCHAR(50), -- 'ENG-Premier League' (FBref code)
    is_client_league BOOLEAN NOT NULL DEFAULT FALSE, -- TRUE only for the Premier League: the recruitment-planning (client) side
    in_scouting_pool BOOLEAN NOT NULL DEFAULT FALSE, -- TRUE for the five tracked leagues: the candidate pool
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX idx_leagues_name ON leagues (league_name);

CREATE TABLE clubs (
    club_id SERIAL PRIMARY KEY,
    club_name VARCHAR(150) NOT NULL,
    league_id INTEGER NOT NULL REFERENCES leagues(league_id), -- league for the 2024-25 product-season membership; the league AT STATS TIME (incl. for 2025-26 validation rows) lives on player_season_stats.league_id
    country VARCHAR(100),
    source_club_id_tm VARCHAR(50), -- Transfermarkt club id
    source_club_id_fbref VARCHAR(50),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- squad_size and avg_market_value_eur were removed from v1.0: they are derived
-- values and belong in a view (v_club_summary, below), not stored columns.

CREATE INDEX idx_clubs_league ON clubs (league_id);
CREATE UNIQUE INDEX idx_clubs_name_league ON clubs (club_name, league_id);

-- ============================================================================
-- 2. CANONICAL PLAYER IDENTITY + CROSS-SOURCE MAPPING
-- ============================================================================

CREATE TABLE players (
    player_id SERIAL PRIMARY KEY,
    full_name VARCHAR(150) NOT NULL,
    date_of_birth DATE,
    nationality VARCHAR(100),
    second_nationality VARCHAR(100),
    height_cm SMALLINT,
    preferred_foot VARCHAR(10) CHECK (preferred_foot IN ('left','right','both')),
    primary_position VARCHAR(10) NOT NULL
        CHECK (primary_position IN ('GK','CB','FB','DM','CM','AM','W','ST')),
    secondary_position VARCHAR(10)
        CHECK (secondary_position IS NULL OR secondary_position IN ('GK','CB','FB','DM','CM','AM','W','ST')),
    position_group VARCHAR(5) NOT NULL CHECK (position_group IN ('GK','DEF','MID','FWD')),
    current_club_id INTEGER REFERENCES clubs(club_id), -- the player's 2024-25 (product-season) club, populated from the season-time club staging table -- not a live pull (see PROJECT_CONTEXT.md Section 4.4)
    contract_expiry_date DATE,
    wage_eur_per_year NUMERIC(14,2), -- observed attribute only, never modelled; annualized -- if source is weekly, multiply by 52 [VERIFY]
    release_clause_eur NUMERIC(14,2),
    is_versatile BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_players_club ON players (current_club_id);
CREATE INDEX idx_players_position_group ON players (position_group);
CREATE INDEX idx_players_name ON players (full_name);

-- Resolves every external source's own player identifier to one player_id.
-- This table is the ONLY place fuzzy-match logic and confidence scores live.
CREATE TABLE player_source_mapping (
    mapping_id SERIAL PRIMARY KEY,
    player_id INTEGER NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
    source_system VARCHAR(30) NOT NULL
        CHECK (source_system IN ('transfermarkt','top5_merged','fbref','understat','sofascore','sofifa')),
    source_player_id VARCHAR(100) NOT NULL,
    source_name_raw VARCHAR(200),
    source_club_raw VARCHAR(150),
    match_confidence NUMERIC(4,3) CHECK (match_confidence BETWEEN 0 AND 1),
    match_method VARCHAR(30)
        CHECK (match_method IN ('exact_name','name_club_age','name_club','manual_review')),
    review_status VARCHAR(20) NOT NULL DEFAULT 'auto_accepted'
        CHECK (review_status IN ('auto_accepted','needs_review','manual_accepted','rejected')),
    reviewed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX idx_mapping_source ON player_source_mapping (source_system, source_player_id);
CREATE INDEX idx_mapping_player ON player_source_mapping (player_id);
CREATE INDEX idx_mapping_review ON player_source_mapping (review_status) WHERE review_status = 'needs_review';

-- ============================================================================
-- 3. MODEL VERSIONING (created before anything that references it)
-- ============================================================================

CREATE TABLE model_runs (
    model_run_id SERIAL PRIMARY KEY,
    model_name VARCHAR(50) NOT NULL, -- 'valuation_xgb', 'cluster_kmeans_mid'
    model_version VARCHAR(30) NOT NULL UNIQUE, -- e.g. 'val_xgb_v1.0_2026-10-07'
    dataset_version VARCHAR(64),
    feature_version VARCHAR(30),
    config_hash VARCHAR(64),
    training_date TIMESTAMPTZ NOT NULL DEFAULT now(),
    metrics_json JSONB,
    feature_list_json JSONB,
    parameters_json JSONB,
    artifact_path VARCHAR(255),
    is_active BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE UNIQUE INDEX idx_model_runs_active ON model_runs (model_name) WHERE is_active;

-- RULE: a model_runs row must exist BEFORE any row referencing its
-- model_version can be inserted into player_valuations_model, player_clusters,
-- player_similarity, or recruitment_scores (all FK to model_runs below).
-- Training pipelines must create/register the run first, then write outputs.

-- ============================================================================
-- 4. PERFORMANCE STATS (season fact tables)
-- ============================================================================

CREATE TABLE player_season_stats (
    stat_id SERIAL PRIMARY KEY,
    player_id INTEGER NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
    club_id INTEGER NOT NULL REFERENCES clubs(club_id), -- club AT TIME of these stats
    league_id INTEGER NOT NULL REFERENCES leagues(league_id), -- league AT TIME of these stats
    season VARCHAR(10) NOT NULL, -- '2024-25' (product season) or '2025-26' (validation-only)

    -- Playing time
    matches_played SMALLINT,
    matches_started SMALLINT,
    minutes_played INTEGER,
    nineties NUMERIC(6,2), -- minutes / 90

    -- Attacking output
    goals SMALLINT,
    assists SMALLINT,
    non_penalty_goals SMALLINT,
    penalty_goals SMALLINT,
    xg NUMERIC(6,3),
    npxg NUMERIC(6,3),
    xa NUMERIC(6,3),
    xg_chain NUMERIC(6,3),
    xg_buildup NUMERIC(6,3),
    shots_total SMALLINT,
    shots_on_target SMALLINT,

    -- Passing / creation
    key_passes SMALLINT,
    passes_completed INTEGER,
    passes_attempted INTEGER,
    progressive_passes SMALLINT, -- nullable: at-risk feature (Opta-dependent)
    progressive_carries SMALLINT, -- nullable: at-risk feature
    passes_final_third SMALLINT, -- nullable: at-risk feature
    crosses_attempted SMALLINT,
    crosses_completed SMALLINT,

    -- Carrying / dribbling
    dribbles_attempted SMALLINT,
    dribbles_completed SMALLINT,
    dispossessed SMALLINT,

    -- Defending
    tackles SMALLINT,
    tackles_won SMALLINT,
    interceptions SMALLINT,
    clearances SMALLINT,
    blocks SMALLINT,
    aerial_duels_won SMALLINT,
    aerial_duels_total SMALLINT,
    ball_recoveries SMALLINT,
    errors_leading_to_shot SMALLINT,

    -- Discipline
    fouls_committed SMALLINT,
    fouls_won SMALLINT,
    yellow_cards SMALLINT,
    red_cards SMALLINT,

    -- Touches (nullable: at-risk feature)
    touches INTEGER,
    touches_att_third INTEGER,
    touches_def_third INTEGER,
    touches_box INTEGER,

    -- Physical (measured; 2025-26 only, per m-mahadi -- display-only until a second season exists, see valuation feature rules)
    top_speed_kmh NUMERIC(5,2),
    distance_covered_km NUMERIC(6,2),
    sprints SMALLINT,

    -- Provenance
    data_completeness_score NUMERIC(4,3), -- fraction of the position group's scoring features (config list) that are non-null; NOT a fraction of all ~220 columns
    source_system VARCHAR(30) NOT NULL DEFAULT 'top5_merged',

    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT uq_player_season_club UNIQUE (player_id, season, club_id)
);
-- is_possession_adjusted was removed from v1.0: it implied a duplicate row
-- per player-season, which the unique constraint above forbids. Possession-
-- adjusted variants, if the data audit confirms they exist, belong in the
-- separate player_season_stats_padj table sketched at the bottom of this file.

CREATE INDEX idx_pss_player ON player_season_stats (player_id);
CREATE INDEX idx_pss_season ON player_season_stats (season);
CREATE INDEX idx_pss_league ON player_season_stats (league_id);
CREATE INDEX idx_pss_minutes ON player_season_stats (minutes_played);

-- Goalkeeper-specific stats kept separate to avoid a table full of nulls.
-- Per D8, goalkeepers are display-only in the MVP (squad lists, depth, age) --
-- excluded from valuation, similarity, clustering and recruitment scoring.
CREATE TABLE player_season_gk_stats (
    gk_stat_id SERIAL PRIMARY KEY,
    player_id INTEGER NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
    club_id INTEGER REFERENCES clubs(club_id),
    season VARCHAR(10) NOT NULL,
    matches_played SMALLINT,
    minutes_played INTEGER,
    goals_conceded SMALLINT,
    saves SMALLINT,
    save_pct NUMERIC(5,2),
    clean_sheets SMALLINT,
    psxg NUMERIC(6,3), -- nullable: at-risk feature
    psxg_minus_ga NUMERIC(6,3), -- nullable: at-risk feature
    gk_pass_completion_pct NUMERIC(5,2),
    gk_long_pass_pct NUMERIC(5,2),
    sweeper_actions_per90 NUMERIC(5,2), -- nullable: at-risk feature
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT uq_gk_player_season UNIQUE (player_id, season)
);

CREATE INDEX idx_gk_player ON player_season_gk_stats (player_id);

-- OPTIONAL -- create only if the Phase 1 data audit (P1.2) confirms the
-- source actually supplies possession-adjusted variants. One nullable
-- column per confirmed adjusted metric; do not create speculatively.
--
-- CREATE TABLE player_season_stats_padj (
--     stat_id INTEGER PRIMARY KEY REFERENCES player_season_stats(stat_id) ON DELETE CASCADE,
--     tackles_padj NUMERIC(8,3),
--     interceptions_padj NUMERIC(8,3),
--     blocks_padj NUMERIC(8,3),
--     clearances_padj NUMERIC(8,3),
--     ball_recoveries_padj NUMERIC(8,3)
-- );

-- ============================================================================
-- 5. VALUATION
-- ============================================================================

-- Raw Transfermarkt time series -- this is FACT data, never overwritten.
CREATE TABLE player_valuations_market (
    valuation_id BIGSERIAL PRIMARY KEY,
    player_id INTEGER NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
    valuation_date DATE NOT NULL,
    market_value_eur NUMERIC(14,2) NOT NULL,
    source VARCHAR(30) NOT NULL DEFAULT 'transfermarkt',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT uq_market_valuation UNIQUE (player_id, valuation_date, source)
);

CREATE INDEX idx_pvm_player_date ON player_valuations_market (player_id, valuation_date DESC);

-- Our own model's predicted values -- versioned, so re-training never
-- destroys history and the dashboard can diff model versions.
-- TRAINING TARGET RULE (locked): reference_value_eur for a given (player, season)
-- is the player_valuations_market row with valuation_date closest to that
-- season's snapshot date (config valuation.snapshot_dates: 2024-25 -> 2025-06-01,
-- 2025-26 -> 2026-06-01), within max_valuation_staleness_days (default 270).
-- No match within that window -> excluded from training, never imputed.
-- Stored model_value_eur for the product season must be the OUT-OF-FOLD
-- prediction (grouped K-fold by player_id), never an in-sample prediction.
CREATE TABLE player_valuations_model (
    valuation_id BIGSERIAL PRIMARY KEY,
    player_id INTEGER NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
    season VARCHAR(10) NOT NULL,
    model_version VARCHAR(30) NOT NULL REFERENCES model_runs(model_version),
    model_value_eur NUMERIC(14,2) NOT NULL,
    reference_value_eur NUMERIC(14,2), -- TM value at the season snapshot date
    value_delta_eur NUMERIC(14,2)
        GENERATED ALWAYS AS (model_value_eur - reference_value_eur) STORED,
    value_delta_pct NUMERIC(14,2)
        GENERATED ALWAYS AS (
            CASE WHEN reference_value_eur > 0
                 THEN round(100 * (model_value_eur - reference_value_eur) / reference_value_eur, 2)
                 ELSE NULL END
        ) STORED,
    undervalued_flag BOOLEAN,
    scored_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT uq_model_valuation UNIQUE (player_id, season, model_version)
);

CREATE INDEX idx_pvmod_player ON player_valuations_model (player_id);
CREATE INDEX idx_pvmod_version ON player_valuations_model (model_version);
CREATE INDEX idx_pvmod_undervalued ON player_valuations_model (undervalued_flag) WHERE undervalued_flag = TRUE;

-- Actual transfer fees paid -- a secondary analysis ("was this fee fair
-- relative to market value at the time?"), never the primary valuation target.
CREATE TABLE transfers (
    transfer_id BIGSERIAL PRIMARY KEY,
    player_id INTEGER NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
    from_club_id INTEGER REFERENCES clubs(club_id),
    to_club_id INTEGER REFERENCES clubs(club_id),
    transfer_date DATE,
    season VARCHAR(10),
    transfer_fee_eur NUMERIC(14,2),
    market_value_at_transfer_eur NUMERIC(14,2),
    transfer_type VARCHAR(20)
        CHECK (transfer_type IN ('permanent','loan','free','loan_with_option')),
    source_transfer_id VARCHAR(50),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_transfers_player ON transfers (player_id);
CREATE INDEX idx_transfers_date ON transfers (transfer_date);

-- ============================================================================
-- 6. ANALYTICS / ML OUTPUT (similarity, clustering)
-- ============================================================================

CREATE TABLE player_similarity (
    similarity_id BIGSERIAL PRIMARY KEY,
    player_id INTEGER NOT NULL REFERENCES players(player_id) ON DELETE CASCADE, -- anchor
    similar_player_id INTEGER NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
    season VARCHAR(10) NOT NULL,
    similarity_score NUMERIC(5,4) NOT NULL, -- 0 to 1
    rank SMALLINT NOT NULL, -- 1 = closest
    method VARCHAR(30) NOT NULL DEFAULT 'cosine_knn',
    model_version VARCHAR(30) REFERENCES model_runs(model_version),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT uq_similarity UNIQUE (player_id, similar_player_id, season, method),
    CONSTRAINT chk_not_self CHECK (player_id <> similar_player_id)
);

CREATE INDEX idx_sim_anchor ON player_similarity (player_id, season, rank);

CREATE TABLE player_clusters (
    cluster_assignment_id BIGSERIAL PRIMARY KEY,
    player_id INTEGER NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
    season VARCHAR(10) NOT NULL,
    position_group VARCHAR(5) NOT NULL,
    cluster_label SMALLINT NOT NULL,
    cluster_name VARCHAR(100), -- 'Box-to-box ball-winner'
    model_version VARCHAR(30) NOT NULL REFERENCES model_runs(model_version),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT uq_cluster_assignment UNIQUE (player_id, season, model_version)
);

CREATE INDEX idx_clusters_label ON player_clusters (position_group, cluster_label);

-- ============================================================================
-- 7. RECRUITMENT & OPTIMIZATION
-- ============================================================================

CREATE TABLE squad_needs (
    need_id SERIAL PRIMARY KEY,
    club_id INTEGER NOT NULL REFERENCES clubs(club_id),
    season VARCHAR(10) NOT NULL DEFAULT '2024-25',
    position_group VARCHAR(5) NOT NULL CHECK (position_group IN ('GK','DEF','MID','FWD')),
    specific_position VARCHAR(10),
    priority SMALLINT NOT NULL DEFAULT 1, -- 1 = highest
    need_score NUMERIC(5,2),
    components_json JSONB, -- {weakness, depth_risk, age_risk, performance_gap}
    config_version VARCHAR(30) NOT NULL DEFAULT 'unversioned',
    data_limited BOOLEAN NOT NULL DEFAULT FALSE, -- TRUE when the position has no scored players (e.g. promoted club's new signings)
    notes TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_needs_club ON squad_needs (club_id);
CREATE UNIQUE INDEX idx_needs_unique ON squad_needs
    (club_id, season, position_group, (COALESCE(specific_position, '')), config_version);

-- Six scoring components per Section 10.7: Performance, Role Fit, Value,
-- Age Fit, Position Need (need_score here), Similarity. This is a batch
-- snapshot under DEFAULT config (no reference player, default age band) --
-- interactive scenarios are recomputed in memory by the service layer and
-- are not persisted here (optimization_results is the exception).
CREATE TABLE recruitment_scores (
    score_id BIGSERIAL PRIMARY KEY,
    target_club_id INTEGER NOT NULL REFERENCES clubs(club_id), -- PL club scouting
    candidate_player_id INTEGER NOT NULL REFERENCES players(player_id),
    season VARCHAR(10) NOT NULL,
    performance_score NUMERIC(5,2),
    role_fit_score NUMERIC(5,2), -- Release 2; NULL in Release 1 batch runs
    similarity_score NUMERIC(5,2), -- NULL when no reference player was supplied for this run
    value_score NUMERIC(5,2), -- undervaluation + efficiency blend
    age_fit_score NUMERIC(5,2),
    need_score NUMERIC(5,2), -- position-need component
    overall_score NUMERIC(5,2) NOT NULL,
    confidence_level VARCHAR(10) CHECK (confidence_level IN ('high','medium','low')),
    config_version VARCHAR(30),
    weights_json JSONB, -- the EFFECTIVE weights used (after renormalizing for any missing component)
    model_version VARCHAR(30) NOT NULL REFERENCES model_runs(model_version),
    scored_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT uq_recruitment_score UNIQUE (target_club_id, candidate_player_id, season, model_version)
);

CREATE INDEX idx_rec_target ON recruitment_scores (target_club_id, overall_score DESC);
CREATE INDEX idx_rec_candidate ON recruitment_scores (candidate_player_id);

CREATE TABLE optimization_runs (
    run_id SERIAL PRIMARY KEY,
    target_club_id INTEGER NOT NULL REFERENCES clubs(club_id),
    budget_eur NUMERIC(14,2) NOT NULL,
    constraints JSONB, -- e.g. {"max_per_position": {"ST": 1}}
    objective VARCHAR(50) NOT NULL DEFAULT 'maximize_overall_score',
    status VARCHAR(20) NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending','running','completed','failed','infeasible')),
    config_version VARCHAR(30),
    model_version VARCHAR(30),
    random_seed INTEGER,
    solver_status VARCHAR(20),
    objective_value NUMERIC(14,2),
    total_cost_eur NUMERIC(14,2),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ
);

CREATE TABLE optimization_results (
    result_id BIGSERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES optimization_runs(run_id) ON DELETE CASCADE,
    player_id INTEGER NOT NULL REFERENCES players(player_id),
    recommended BOOLEAN NOT NULL DEFAULT TRUE,
    allocated_budget_eur NUMERIC(14,2),
    rank SMALLINT,
    plan_number SMALLINT NOT NULL DEFAULT 1, -- 1 = best plan, 2.. = alternatives
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_opt_results_run ON optimization_results (run_id);

-- ============================================================================
-- 8. SYSTEM / INGESTION METADATA
-- ============================================================================

CREATE TABLE data_ingestion_log (
    log_id SERIAL PRIMARY KEY,
    source_system VARCHAR(30) NOT NULL,
    file_name VARCHAR(255),
    file_sha256 VARCHAR(64),
    dataset_version VARCHAR(64),
    rows_ingested INTEGER,
    rows_rejected INTEGER,
    rejection_summary JSONB, -- e.g. {"position_unknown": 12, "club_unresolved": 4}
    ingestion_started_at TIMESTAMPTZ NOT NULL,
    ingestion_completed_at TIMESTAMPTZ,
    status VARCHAR(20) CHECK (status IN ('running','success','failed')),
    notes TEXT
);

-- ============================================================================
-- 9. CONVENIENCE VIEWS (derived metrics computed on read, never stored)
-- ============================================================================

-- One row per STATS ROW (a mid-season mover has two). Sum raw counts per
-- player-season in the feature layer before computing rates there; this view
-- is a convenience subset for simple lookups, not the feature-engineering path.
CREATE OR REPLACE VIEW v_player_per90_stats AS
SELECT
    s.stat_id,
    s.player_id,
    p.full_name,
    p.position_group,
    s.club_id,
    s.season,
    s.minutes_played,
    s.nineties,
    ROUND(s.goals / NULLIF(s.nineties, 0), 3) AS goals_per90,
    ROUND(s.assists / NULLIF(s.nineties, 0), 3) AS assists_per90,
    ROUND(s.npxg / NULLIF(s.nineties, 0), 3) AS npxg_per90,
    ROUND(s.xa / NULLIF(s.nineties, 0), 3) AS xa_per90,
    ROUND(s.key_passes / NULLIF(s.nineties, 0), 3) AS key_passes_per90,
    ROUND(s.tackles / NULLIF(s.nineties, 0), 3) AS tackles_per90,
    ROUND(s.interceptions / NULLIF(s.nineties, 0), 3) AS interceptions_per90
FROM player_season_stats s
JOIN players p ON p.player_id = s.player_id;
-- NOTE: no hardcoded minutes threshold here (v1.0 had "minutes_played >= 450"
-- baked into this view, violating configuration-over-hardcoding). The
-- scouting.min_minutes threshold is applied in the service/feature layer from
-- config, not in SQL.

-- Latest Transfermarkt value per player (avoids a subquery in every app query)
CREATE OR REPLACE VIEW v_latest_market_value AS
SELECT DISTINCT ON (player_id)
    player_id,
    valuation_date,
    market_value_eur
FROM player_valuations_market
ORDER BY player_id, valuation_date DESC;

-- Club summary: squad size and average market value are DERIVED here, not
-- stored on clubs (see Section 1 note above).
CREATE OR REPLACE VIEW v_club_summary AS
SELECT
    c.club_id,
    c.club_name,
    c.league_id,
    COUNT(p.player_id) AS squad_size,
    ROUND(AVG(v.market_value_eur), 2) AS avg_market_value_eur
FROM clubs c
LEFT JOIN players p ON p.current_club_id = c.club_id
LEFT JOIN v_latest_market_value v ON v.player_id = p.player_id
GROUP BY c.club_id, c.club_name, c.league_id;

-- Undervalued players from the ACTIVE model run only. Positive value_delta_eur
-- means the model is ABOVE the reference value, i.e. potentially undervalued --
-- sort DESC in the querying code; no hardcoded ORDER BY here (v1.0 had
-- "ORDER BY value_delta_pct ASC" with a comment claiming it showed the most
-- undervalued first, which was backwards).
CREATE OR REPLACE VIEW v_undervalued_players AS
SELECT
    p.player_id,
    p.full_name,
    p.primary_position,
    p.position_group,
    c.club_name,
    l.league_name,
    vm.season,
    vm.model_value_eur,
    vm.reference_value_eur,
    vm.value_delta_eur,
    vm.value_delta_pct,
    vm.model_version
FROM player_valuations_model vm
JOIN model_runs mr ON mr.model_version = vm.model_version AND mr.is_active
JOIN players p ON p.player_id = vm.player_id
LEFT JOIN clubs c ON c.club_id = p.current_club_id
LEFT JOIN leagues l ON l.league_id = c.league_id
WHERE vm.undervalued_flag = TRUE;

-- Premier League squads for the product season (2024-25), i.e. the "client"
-- side of recruitment. "Current" here means players.current_club_id, which is
-- the player's 2024-25 club (PROJECT_CONTEXT.md Section 4.4), not a live club.
CREATE OR REPLACE VIEW v_current_pl_squads AS
SELECT
    p.player_id,
    p.full_name,
    p.primary_position,
    p.position_group,
    c.club_name,
    p.contract_expiry_date,
    EXTRACT(YEAR FROM age(p.date_of_birth))::INT AS age -- display only; nothing feeding a stored score may use now()/age() -- see config.as_of_date
FROM players p
JOIN clubs c ON c.club_id = p.current_club_id
JOIN leagues l ON l.league_id = c.league_id
WHERE l.is_client_league = TRUE;

-- ============================================================================
-- END OF SCHEMA v1.1
-- ============================================================================
