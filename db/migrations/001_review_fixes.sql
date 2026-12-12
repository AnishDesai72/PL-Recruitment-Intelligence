-- ============================================================================
-- Migration 001 -- fixes from the schema/doc review, applied on top of schema v1.1
-- ============================================================================
-- Apply with:  psql -v ON_ERROR_STOP=1 -f db/migrations/001_review_fixes.sql
-- Do NOT feed this file to a loader that splits on semicolons: it contains
-- dollar-quoted function bodies. Use psql -f, or send the whole file as one
-- script. The whole migration runs in ONE transaction: it applies fully or
-- not at all.
--
-- Assumes the P1.1 state: schema v1.1 applied, all tables still EMPTY
-- (greenfield, D1). Several changes add NOT NULL columns or new foreign keys
-- and will abort, rolling everything back, if rows are already present.
--
-- Review item numbers (A1..C27, minor) refer to the review of v2.2 / schema v1.1.
-- ============================================================================

BEGIN;

DO $$
BEGIN
    IF current_setting('server_version_num')::int < 120000 THEN
        RAISE EXCEPTION 'PostgreSQL 12 or later required (generated columns). Use 15+ (16 in Docker).';
    END IF;
END $$;

SET search_path TO recruitment, public;

-- Persist the search path for every future session on this database (A7).
DO $$
BEGIN
    EXECUTE format('ALTER DATABASE %I SET search_path TO recruitment, public', current_database());
END $$;

-- Views depend on columns changed below (types, dropped columns). All five are
-- dropped here and recreated, redefined, in section 12.
DROP VIEW IF EXISTS v_player_per90_stats;
DROP VIEW IF EXISTS v_latest_market_value CASCADE;
DROP VIEW IF EXISTS v_club_summary;
DROP VIEW IF EXISTS v_undervalued_players;
DROP VIEW IF EXISTS v_current_pl_squads;

-- ============================================================================
-- 1. NEW REFERENCE TABLES: migrations log, seasons, config versions
-- ============================================================================

CREATE TABLE IF NOT EXISTS schema_migrations (
    version VARCHAR(10) PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
INSERT INTO schema_migrations (version, name)
VALUES ('000', 'schema v1.1 baseline (schema.sql)')
ON CONFLICT (version) DO NOTHING;

-- Mirror of config (settings.product_season, validation_only_seasons,
-- valuation.snapshot_dates). Seeded from config at bootstrap (P1.3), never
-- hand-edited. Gives every season column a valid-value check (A23) and lets
-- views filter to the product season without hardcoding it (A4, A10).
CREATE TABLE seasons (
    season VARCHAR(10) PRIMARY KEY CHECK (season ~ '^[0-9]{4}-[0-9]{2}$'),
    season_role VARCHAR(12) NOT NULL CHECK (season_role IN ('product','validation')),
    snapshot_date DATE NOT NULL -- as_of_date for the product season, valuation snapshot for both
);
CREATE UNIQUE INDEX idx_seasons_one_product ON seasons ((TRUE)) WHERE season_role = 'product';

-- One row per loaded config (hash of the validated YAML set). Everything that
-- depends on config thresholds or weights references a row here (A23, A24).
CREATE TABLE config_versions (
    config_version VARCHAR(64) PRIMARY KEY,
    config_hash VARCHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    is_active BOOLEAN NOT NULL DEFAULT FALSE,
    notes TEXT
);
CREATE UNIQUE INDEX idx_config_one_active ON config_versions ((TRUE)) WHERE is_active;

-- ============================================================================
-- 2. MODEL VERSIONING: wider key, model kind (A1, A3)
-- ============================================================================

ALTER TABLE player_valuations_model DROP CONSTRAINT player_valuations_model_model_version_fkey;
ALTER TABLE player_similarity       DROP CONSTRAINT player_similarity_model_version_fkey;
ALTER TABLE player_clusters         DROP CONSTRAINT player_clusters_model_version_fkey;
ALTER TABLE recruitment_scores      DROP CONSTRAINT recruitment_scores_model_version_fkey;

ALTER TABLE model_runs              ALTER COLUMN model_version TYPE VARCHAR(64);
ALTER TABLE player_valuations_model ALTER COLUMN model_version TYPE VARCHAR(64);
ALTER TABLE player_similarity       ALTER COLUMN model_version TYPE VARCHAR(64);
ALTER TABLE player_clusters         ALTER COLUMN model_version TYPE VARCHAR(64);
ALTER TABLE recruitment_scores      ALTER COLUMN model_version TYPE VARCHAR(64);
ALTER TABLE optimization_runs       ALTER COLUMN model_version TYPE VARCHAR(64);

-- Every model run declares what kind it is, and every referencing table pins
-- the kind it accepts, so a clustering run can never be written into a
-- valuation table or vice versa (A3).
ALTER TABLE model_runs
    ADD COLUMN model_kind VARCHAR(20) NOT NULL
        CHECK (model_kind IN ('valuation','similarity','clustering')),
    ADD CONSTRAINT uq_model_runs_version_kind UNIQUE (model_version, model_kind);

ALTER TABLE player_valuations_model
    ADD COLUMN model_kind VARCHAR(20) GENERATED ALWAYS AS ('valuation') STORED,
    ADD CONSTRAINT fk_pvmod_model_run FOREIGN KEY (model_version, model_kind)
        REFERENCES model_runs (model_version, model_kind);

ALTER TABLE player_similarity
    ALTER COLUMN model_version SET NOT NULL,
    ADD COLUMN model_kind VARCHAR(20) GENERATED ALWAYS AS ('similarity') STORED,
    ADD CONSTRAINT fk_sim_model_run FOREIGN KEY (model_version, model_kind)
        REFERENCES model_runs (model_version, model_kind);

ALTER TABLE player_clusters
    ADD COLUMN model_kind VARCHAR(20) GENERATED ALWAYS AS ('clustering') STORED,
    ADD CONSTRAINT fk_clusters_model_run FOREIGN KEY (model_version, model_kind)
        REFERENCES model_runs (model_version, model_kind);

-- recruitment_scores.model_version is the VALUATION run whose model values fed
-- the Value component. Nothing else is ambiguous about it any more.
ALTER TABLE recruitment_scores
    ADD COLUMN model_kind VARCHAR(20) GENERATED ALWAYS AS ('valuation') STORED,
    ADD CONSTRAINT fk_rec_model_run FOREIGN KEY (model_version, model_kind)
        REFERENCES model_runs (model_version, model_kind);

ALTER TABLE optimization_runs
    ADD COLUMN model_kind VARCHAR(20) GENERATED ALWAYS AS ('valuation') STORED,
    ADD CONSTRAINT fk_optruns_model_run FOREIGN KEY (model_version, model_kind)
        REFERENCES model_runs (model_version, model_kind);

COMMENT ON COLUMN model_runs.is_active IS
    'At most one active run per model_name is enforced here. Exactly-one is asserted by the pipeline at startup, because no declarative constraint can require a row to exist.';

-- ============================================================================
-- 3. PLAYERS: drop the live-club concept, derive what can be derived (A9, A23, A24, A25)
-- ============================================================================

-- Club membership per season now lives in squad_membership (section 6).
-- current_club_id invited live-club assumptions and could not represent
-- mid-season movers. Greenfield: no code depends on it yet.
DROP INDEX IF EXISTS idx_players_club;
ALTER TABLE players DROP COLUMN current_club_id;

-- position_group is derived from primary_position, so it can never disagree.
DROP INDEX IF EXISTS idx_players_position_group;
ALTER TABLE players DROP COLUMN position_group;
ALTER TABLE players
    ADD COLUMN position_group VARCHAR(5) GENERATED ALWAYS AS (
        CASE primary_position
            WHEN 'GK' THEN 'GK'
            WHEN 'CB' THEN 'DEF' WHEN 'FB' THEN 'DEF'
            WHEN 'DM' THEN 'MID' WHEN 'CM' THEN 'MID' WHEN 'AM' THEN 'MID'
            WHEN 'W'  THEN 'FWD' WHEN 'ST' THEN 'FWD'
        END) STORED;
CREATE INDEX idx_players_position_group ON players (position_group);

-- is_versatile is a pure function of the two position columns.
ALTER TABLE players DROP COLUMN is_versatile;
ALTER TABLE players
    ADD COLUMN is_versatile BOOLEAN GENERATED ALWAYS AS (
        secondary_position IS NOT NULL AND secondary_position <> primary_position
    ) STORED;

-- Output of the Section 7.2 normalization, written by the loader. Search and
-- fuzzy matching use this column, not full_name.
ALTER TABLE players ADD COLUMN name_normalized VARCHAR(150) NOT NULL;
CREATE INDEX idx_players_name_norm_prefix ON players (name_normalized text_pattern_ops);

-- Trigram index for substring search, only where the extension is available.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_available_extensions WHERE name = 'pg_trgm') THEN
        CREATE EXTENSION IF NOT EXISTS pg_trgm WITH SCHEMA public;
        EXECUTE 'CREATE INDEX idx_players_name_norm_trgm ON players USING gin (name_normalized public.gin_trgm_ops)';
    ELSE
        RAISE NOTICE 'pg_trgm not available: substring name search falls back to the prefix index.';
    END IF;
END $$;

COMMENT ON COLUMN players.primary_position IS
    'Transfermarkt LATEST classification (identity). Per-season position, where the stats source gives one, is player_season_stats.position_in_season.';

-- updated_at maintained automatically (minor).
CREATE FUNCTION set_updated_at() RETURNS trigger AS $$
BEGIN
    NEW.updated_at := now();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_players_updated_at BEFORE UPDATE ON players
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();
CREATE TRIGGER trg_clubs_updated_at BEFORE UPDATE ON clubs
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- Source club ids identify a club: unique when present (minor).
CREATE UNIQUE INDEX idx_clubs_source_tm ON clubs (source_club_id_tm) WHERE source_club_id_tm IS NOT NULL;
CREATE UNIQUE INDEX idx_clubs_source_fbref ON clubs (source_club_id_fbref) WHERE source_club_id_fbref IS NOT NULL;

-- ============================================================================
-- 4. PLAYER SOURCE MAPPING: store failures, rules, candidates (A6, A17)
-- ============================================================================

ALTER TABLE player_source_mapping DROP CONSTRAINT player_source_mapping_player_id_fkey;
ALTER TABLE player_source_mapping ALTER COLUMN player_id DROP NOT NULL;
ALTER TABLE player_source_mapping
    ADD CONSTRAINT player_source_mapping_player_id_fkey
        FOREIGN KEY (player_id) REFERENCES players(player_id) ON DELETE RESTRICT;

-- An unmatched row, a tied row and a manual REJECT have no player_id.
ALTER TABLE player_source_mapping
    ADD CONSTRAINT chk_mapping_player_present
        CHECK (player_id IS NOT NULL OR review_status IN ('needs_review','rejected'));

ALTER TABLE player_source_mapping
    ADD COLUMN source_season VARCHAR(10) REFERENCES seasons(season),
    ADD COLUMN source_name_norm VARCHAR(200),
    ADD COLUMN match_rule VARCHAR(10)
        CHECK (match_rule IN ('A','B','C','D','E','F','NONE','MANUAL')),
    ADD COLUMN appearances_check_passed BOOLEAN; -- NULL = check not run (Section 7.4)

-- For top5_merged, source_player_id is the source's own player id if the audit
-- finds one, otherwise the deterministic stats-row key defined in Section 7.3.
-- A stats row is per season, so the season is part of the identity.
DROP INDEX idx_mapping_source;
CREATE UNIQUE INDEX idx_mapping_source ON player_source_mapping
    (source_system, source_player_id, COALESCE(source_season, ''));

CREATE TABLE player_mapping_candidates (
    candidate_id SERIAL PRIMARY KEY,
    mapping_id INTEGER NOT NULL REFERENCES player_source_mapping(mapping_id) ON DELETE CASCADE,
    player_id INTEGER NOT NULL REFERENCES players(player_id) ON DELETE RESTRICT,
    candidate_score NUMERIC(4,3) CHECK (candidate_score BETWEEN 0 AND 1),
    candidate_rank SMALLINT NOT NULL CHECK (candidate_rank >= 1),
    CONSTRAINT uq_mapping_candidate UNIQUE (mapping_id, player_id)
);
CREATE INDEX idx_mapcand_player ON player_mapping_candidates (player_id);

-- Automatic re-runs never overwrite a manual decision (Section 7.5): an UPDATE
-- that would replace a manual_review row with a non-manual one is turned into a no-op.
CREATE FUNCTION protect_manual_mapping() RETURNS trigger AS $$
BEGIN
    RETURN OLD;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_protect_manual_mapping
    BEFORE UPDATE ON player_source_mapping
    FOR EACH ROW
    WHEN (OLD.match_method = 'manual_review' AND NEW.match_method IS DISTINCT FROM 'manual_review')
    EXECUTE FUNCTION protect_manual_mapping();

-- ============================================================================
-- 5. SQUAD MEMBERSHIP: who played for which club in which season (A9, A18)
-- ============================================================================

-- Replaces players.current_club_id and the data/interim staging table as the
-- stored answer to "which club(s) was this player at in season s". A
-- mid-season mover has one row per club. Built from Transfermarkt
-- appearances UNION valuation-record clubs, so zero-appearance squad
-- members are included (Section 7.1 step 4).
CREATE TABLE squad_membership (
    membership_id BIGSERIAL PRIMARY KEY,
    player_id INTEGER NOT NULL REFERENCES players(player_id) ON DELETE RESTRICT,
    club_id INTEGER NOT NULL REFERENCES clubs(club_id) ON DELETE RESTRICT,
    season VARCHAR(10) NOT NULL REFERENCES seasons(season),
    appearances SMALLINT CHECK (appearances IS NULL OR appearances >= 0),
    minutes_played INTEGER CHECK (minutes_played IS NULL OR minutes_played >= 0),
    membership_source VARCHAR(20) NOT NULL
        CHECK (membership_source IN ('appearances','valuation_record')),
    is_primary_club BOOLEAN NOT NULL DEFAULT FALSE, -- club with most minutes that season
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_squad_membership UNIQUE (player_id, season, club_id)
);
CREATE UNIQUE INDEX idx_squad_one_primary ON squad_membership (player_id, season) WHERE is_primary_club;
CREATE INDEX idx_squad_club_season ON squad_membership (club_id, season);

-- ============================================================================
-- 6. STATS TABLES (A22, A23, A27)
-- ============================================================================

ALTER TABLE player_season_stats DROP CONSTRAINT player_season_stats_player_id_fkey;
ALTER TABLE player_season_stats
    ADD CONSTRAINT player_season_stats_player_id_fkey
        FOREIGN KEY (player_id) REFERENCES players(player_id) ON DELETE RESTRICT,
    ADD CONSTRAINT fk_pss_season FOREIGN KEY (season) REFERENCES seasons(season),
    ADD COLUMN position_in_season VARCHAR(10)
        CHECK (position_in_season IS NULL OR position_in_season IN ('GK','CB','FB','DM','CM','AM','W','ST'));

-- Config-dependent, so it moves to player_scores (A24).
ALTER TABLE player_season_stats DROP COLUMN data_completeness_score;
CREATE INDEX idx_pss_club ON player_season_stats (club_id);

COMMENT ON COLUMN player_season_stats.position_in_season IS
    'Canonical position mapped from the stats source for THIS season. NULL when unmapped. Whether percentile pools use it or players.primary_position is a config choice (percentile_position_source).';

-- Goalkeepers: same grain as outfield (player, season, club), plus league (A22).
ALTER TABLE player_season_gk_stats DROP CONSTRAINT player_season_gk_stats_player_id_fkey;
ALTER TABLE player_season_gk_stats DROP CONSTRAINT uq_gk_player_season;
ALTER TABLE player_season_gk_stats ALTER COLUMN club_id SET NOT NULL;
ALTER TABLE player_season_gk_stats
    ADD COLUMN league_id INTEGER NOT NULL REFERENCES leagues(league_id),
    ADD CONSTRAINT player_season_gk_stats_player_id_fkey
        FOREIGN KEY (player_id) REFERENCES players(player_id) ON DELETE RESTRICT,
    ADD CONSTRAINT fk_gk_season FOREIGN KEY (season) REFERENCES seasons(season),
    ADD CONSTRAINT uq_gk_player_season_club UNIQUE (player_id, season, club_id);
CREATE INDEX idx_gk_club ON player_season_gk_stats (club_id);
CREATE INDEX idx_gk_league ON player_season_gk_stats (league_id);

-- ============================================================================
-- 7. VALUATION (A2, A3, A8, A24, A27)
-- ============================================================================

ALTER TABLE player_valuations_market DROP CONSTRAINT player_valuations_market_player_id_fkey;
ALTER TABLE player_valuations_market
    ADD CONSTRAINT player_valuations_market_player_id_fkey
        FOREIGN KEY (player_id) REFERENCES players(player_id) ON DELETE RESTRICT,
    ADD CONSTRAINT chk_pvm_nonneg CHECK (market_value_eur >= 0);

ALTER TABLE player_valuations_model DROP CONSTRAINT player_valuations_model_player_id_fkey;

-- undervalued_flag depends on config thresholds and confidence: it moves to
-- player_scores where it is tied to a config_version (A24).
DROP INDEX idx_pvmod_undervalued;
ALTER TABLE player_valuations_model DROP COLUMN undervalued_flag;

-- value_delta_pct was NUMERIC(6,2): a 100k reference against a 10M model value
-- is +9900% and values beyond +-9999.99% aborted the whole insert (A8).
ALTER TABLE player_valuations_model DROP COLUMN value_delta_pct;
ALTER TABLE player_valuations_model
    ADD COLUMN value_delta_pct NUMERIC(14,2) GENERATED ALWAYS AS (
        CASE WHEN reference_value_eur > 0
             THEN round(100 * (model_value_eur - reference_value_eur) / reference_value_eur, 2)
             ELSE NULL END
    ) STORED;

ALTER TABLE player_valuations_model
    ADD COLUMN reference_value_date DATE,
    ADD CONSTRAINT player_valuations_model_player_id_fkey
        FOREIGN KEY (player_id) REFERENCES players(player_id) ON DELETE RESTRICT,
    ADD CONSTRAINT fk_pvmod_season FOREIGN KEY (season) REFERENCES seasons(season),
    ADD CONSTRAINT chk_pvmod_reference_pair
        CHECK ((reference_value_eur IS NULL) = (reference_value_date IS NULL)),
    ADD CONSTRAINT chk_pvmod_reference_positive
        CHECK (reference_value_eur IS NULL OR reference_value_eur > 0);

COMMENT ON TABLE player_valuations_model IS
    'Versioned model outputs. reference_value_eur is the LAST player_valuations_market value ON OR BEFORE the season snapshot date (seasons.snapshot_date) and no older than max_valuation_staleness_days before it, never a later one, so post-snapshot market movement cannot leak into the target. reference_value_date records the date of the value used. No qualifying value means the player is excluded from training and reference is NULL, never imputed. Stored product-season model_value_eur is an out-of-fold prediction from a model trained on that season only (Section 10.4).';

-- ============================================================================
-- 8. transfers: natural key, raw club identity, honest transfer_type (A5)
-- ============================================================================

ALTER TABLE transfers DROP CONSTRAINT transfers_player_id_fkey;
ALTER TABLE transfers DROP CONSTRAINT transfers_transfer_type_check;
ALTER TABLE transfers DROP COLUMN source_transfer_id; -- the source has no transfer id: the natural key below replaces it
ALTER TABLE transfers
    ADD CONSTRAINT transfers_player_id_fkey
        FOREIGN KEY (player_id) REFERENCES players(player_id) ON DELETE RESTRICT,
    -- Only five-league clubs exist in clubs, so origin/destination clubs outside
    -- them are kept as raw Transfermarkt id + name instead of a clubs row.
    ADD COLUMN from_club_tm_id VARCHAR(50),
    ADD COLUMN to_club_tm_id VARCHAR(50),
    ADD COLUMN from_club_name_raw VARCHAR(150),
    ADD COLUMN to_club_name_raw VARCHAR(150),
    -- The Transfermarkt transfers table has no type column. Loaders infer it
    -- from the fee and record 'unknown' when it cannot be inferred.
    ADD CONSTRAINT transfers_transfer_type_check
        CHECK (transfer_type IS NULL OR transfer_type IN ('permanent','loan','free','loan_with_option','unknown')),
    ADD CONSTRAINT chk_transfers_season_format
        CHECK (season IS NULL OR season ~ '^[0-9]{4}-[0-9]{2}$');

-- Idempotent loads (Section 7.7): COALESCE makes NULL clubs/dates compare equal.
CREATE UNIQUE INDEX idx_transfers_natural_key ON transfers (
    player_id,
    COALESCE(transfer_date, DATE '0001-01-01'),
    COALESCE(from_club_tm_id, ''),
    COALESCE(to_club_tm_id, '')
);
CREATE INDEX idx_transfers_from_club ON transfers (from_club_id);
CREATE INDEX idx_transfers_to_club ON transfers (to_club_id);

-- ============================================================================
-- 9. PLAYER SCORES: the stored, config-versioned home for scores (A20, A17, A24)
-- ============================================================================

-- Performance scores, percentiles, completeness, confidence tier and the
-- undervalued flag all depend on config (feature weights, thresholds, tier
-- rules). They are stored here, keyed by config_version, so the Streamlit
-- app can read them from the database (no local Parquet needed) and a
-- config change never silently rewrites old rows.
CREATE TABLE player_scores (
    player_score_id BIGSERIAL PRIMARY KEY,
    player_id INTEGER NOT NULL REFERENCES players(player_id) ON DELETE RESTRICT,
    season VARCHAR(10) NOT NULL REFERENCES seasons(season),
    config_version VARCHAR(64) NOT NULL REFERENCES config_versions(config_version),
    feature_version VARCHAR(30) NOT NULL,
    position_pool VARCHAR(10) NOT NULL
        CHECK (position_pool IN ('CB','FB','DM','CM','AM','W','ST')), -- outfield only (D8)
    minutes_total INTEGER CHECK (minutes_total IS NULL OR minutes_total >= 0),
    is_low_sample BOOLEAN NOT NULL,
    performance_score NUMERIC(5,2) CHECK (performance_score BETWEEN 0 AND 100), -- NULL = insufficient data
    league_relative_score NUMERIC(5,2) CHECK (league_relative_score BETWEEN 0 AND 100),
    percentiles_json JSONB, -- {feature: {"pooled": x, "league": y}}
    data_completeness_score NUMERIC(4,3) CHECK (data_completeness_score BETWEEN 0 AND 1),
    confidence_level VARCHAR(10) CHECK (confidence_level IN ('high','medium','low')),
    valuation_model_version VARCHAR(64),
    valuation_model_kind VARCHAR(20) GENERATED ALWAYS AS ('valuation') STORED,
    undervalued_flag BOOLEAN,
    scored_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_player_scores UNIQUE (player_id, season, config_version, feature_version),
    CONSTRAINT fk_pscores_model_run FOREIGN KEY (valuation_model_version, valuation_model_kind)
        REFERENCES model_runs (model_version, model_kind),
    CONSTRAINT chk_pscores_flag_needs_model
        CHECK (undervalued_flag IS NULL OR valuation_model_version IS NOT NULL)
);
CREATE INDEX idx_pscores_season_config ON player_scores (season, config_version);
CREATE INDEX idx_pscores_model ON player_scores (valuation_model_version);
CREATE INDEX idx_pscores_undervalued ON player_scores (season, config_version) WHERE undervalued_flag;

-- ============================================================================
-- 10. SIMILARITY, CLUSTERS (A3, A26, A27)
-- ============================================================================

ALTER TABLE player_similarity DROP CONSTRAINT player_similarity_player_id_fkey;
ALTER TABLE player_similarity DROP CONSTRAINT player_similarity_similar_player_id_fkey;
ALTER TABLE player_similarity DROP CONSTRAINT uq_similarity;
ALTER TABLE player_similarity
    ADD CONSTRAINT player_similarity_player_id_fkey
        FOREIGN KEY (player_id) REFERENCES players(player_id) ON DELETE RESTRICT,
    ADD CONSTRAINT player_similarity_similar_player_id_fkey
        FOREIGN KEY (similar_player_id) REFERENCES players(player_id) ON DELETE RESTRICT,
    ADD CONSTRAINT fk_sim_season FOREIGN KEY (season) REFERENCES seasons(season),
    -- model_version is part of the key: retraining keeps history.
    ADD CONSTRAINT uq_similarity UNIQUE (player_id, similar_player_id, season, method, model_version),
    ADD CONSTRAINT uq_similarity_rank UNIQUE (player_id, season, method, model_version, rank);
CREATE INDEX idx_sim_similar ON player_similarity (similar_player_id);
CREATE INDEX idx_sim_model ON player_similarity (model_version);

-- Clusters are per PRIMARY POSITION, matching the per-position feature sets
-- (a DEF group would mix CB and FB, a FWD group W and ST) (A26).
ALTER TABLE player_clusters DROP CONSTRAINT player_clusters_player_id_fkey;
DROP INDEX idx_clusters_label;
ALTER TABLE player_clusters DROP COLUMN position_group;
ALTER TABLE player_clusters
    ADD COLUMN position VARCHAR(10) NOT NULL
        CHECK (position IN ('CB','FB','DM','CM','AM','W','ST')),
    ADD CONSTRAINT player_clusters_player_id_fkey
        FOREIGN KEY (player_id) REFERENCES players(player_id) ON DELETE RESTRICT,
    ADD CONSTRAINT fk_clusters_season FOREIGN KEY (season) REFERENCES seasons(season);
CREATE INDEX idx_clusters_label ON player_clusters (model_version, position, cluster_label);
CREATE INDEX idx_clusters_player ON player_clusters (player_id);

-- ============================================================================
-- 11. RECRUITMENT AND OPTIMIZATION (A3, A13, A21, A23)
-- ============================================================================

-- squad_needs: season and config come from config, not from column defaults.
ALTER TABLE squad_needs ALTER COLUMN season DROP DEFAULT;
ALTER TABLE squad_needs ALTER COLUMN config_version DROP DEFAULT;
ALTER TABLE squad_needs ALTER COLUMN config_version TYPE VARCHAR(64);
ALTER TABLE squad_needs ALTER COLUMN priority DROP NOT NULL;
ALTER TABLE squad_needs ALTER COLUMN priority DROP DEFAULT;
ALTER TABLE squad_needs
    ADD CONSTRAINT fk_needs_season FOREIGN KEY (season) REFERENCES seasons(season),
    ADD CONSTRAINT fk_needs_config FOREIGN KEY (config_version) REFERENCES config_versions(config_version),
    ADD CONSTRAINT chk_needs_score_range CHECK (need_score BETWEEN 0 AND 100),
    ADD CONSTRAINT chk_needs_specific_position
        CHECK (specific_position IS NULL OR specific_position IN ('GK','CB','FB','DM','CM','AM','W','ST')),
    -- A data-limited position has no need score and no priority: it is never
    -- rendered as weak or as top priority (Section 10.1).
    ADD CONSTRAINT chk_needs_data_limited
        CHECK (data_limited = (need_score IS NULL)),
    ADD CONSTRAINT chk_needs_priority_data_limited
        CHECK (NOT data_limited OR priority IS NULL);

-- recruitment_scores: config is part of the key, scores are range-checked.
ALTER TABLE recruitment_scores ALTER COLUMN config_version TYPE VARCHAR(64);
ALTER TABLE recruitment_scores ALTER COLUMN config_version SET NOT NULL;
ALTER TABLE recruitment_scores DROP CONSTRAINT uq_recruitment_score;
ALTER TABLE recruitment_scores
    ADD CONSTRAINT fk_rec_season FOREIGN KEY (season) REFERENCES seasons(season),
    ADD CONSTRAINT fk_rec_config FOREIGN KEY (config_version) REFERENCES config_versions(config_version),
    ADD CONSTRAINT uq_recruitment_score
        UNIQUE (target_club_id, candidate_player_id, season, model_version, config_version),
    ADD CONSTRAINT chk_rec_ranges CHECK (
        overall_score BETWEEN 0 AND 100
        AND (performance_score IS NULL OR performance_score BETWEEN 0 AND 100)
        AND (role_fit_score    IS NULL OR role_fit_score    BETWEEN 0 AND 100)
        AND (similarity_score  IS NULL OR similarity_score  BETWEEN 0 AND 100)
        AND (value_score       IS NULL OR value_score       BETWEEN 0 AND 100)
        AND (age_fit_score     IS NULL OR age_fit_score     BETWEEN 0 AND 100)
        AND (need_score        IS NULL OR need_score        BETWEEN 0 AND 100));
CREATE INDEX idx_rec_model ON recruitment_scores (model_version);
CREATE INDEX idx_rec_config ON recruitment_scores (config_version);

COMMENT ON COLUMN recruitment_scores.need_score IS
    'NULL when the client position is data-limited. The Need component is then omitted and the remaining weights renormalized, as for Role Fit and Similarity. weights_json records the effective weights used.';

-- Optimization: one row per PLAN, so each alternative keeps its own
-- objective, cost and solver status (A21).
ALTER TABLE optimization_runs ALTER COLUMN config_version TYPE VARCHAR(64);
ALTER TABLE optimization_runs ALTER COLUMN config_version SET NOT NULL;
ALTER TABLE optimization_runs DROP COLUMN solver_status;
ALTER TABLE optimization_runs DROP COLUMN objective_value;
ALTER TABLE optimization_runs DROP COLUMN total_cost_eur;
ALTER TABLE optimization_runs
    ADD CONSTRAINT fk_optruns_config FOREIGN KEY (config_version) REFERENCES config_versions(config_version);
CREATE INDEX idx_optruns_club ON optimization_runs (target_club_id);
CREATE INDEX idx_optruns_model ON optimization_runs (model_version);

CREATE TABLE optimization_plans (
    plan_id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES optimization_runs(run_id) ON DELETE CASCADE,
    plan_number SMALLINT NOT NULL CHECK (plan_number >= 1), -- 1 = best, 2.. = alternatives
    solver_status VARCHAR(20),
    objective_value NUMERIC(14,2),
    total_cost_eur NUMERIC(14,2),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_opt_plan UNIQUE (run_id, plan_number)
);

ALTER TABLE optimization_results ALTER COLUMN plan_number DROP DEFAULT;
ALTER TABLE optimization_results
    ADD CONSTRAINT fk_optres_plan FOREIGN KEY (run_id, plan_number)
        REFERENCES optimization_plans (run_id, plan_number) ON DELETE CASCADE,
    ADD CONSTRAINT uq_optres_player UNIQUE (run_id, plan_number, player_id);
CREATE INDEX idx_optres_player ON optimization_results (player_id);

-- ============================================================================
-- 12. VIEWS (redefined) (A4, A10, A11)
-- ============================================================================

-- Product season only. The validation season is read from the tables by the
-- validation pipeline and is never exposed through a view (D3).
CREATE OR REPLACE VIEW v_player_per90_stats AS
SELECT
    s.stat_id,
    s.player_id,
    p.full_name,
    p.position_group,
    s.club_id,
    s.league_id,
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
JOIN seasons se ON se.season = s.season AND se.season_role = 'product'
JOIN players p ON p.player_id = s.player_id;

-- Latest value: the acquisition-cost proxy. days_before_dataset_end measures
-- staleness against the end of the dataset (never now()), so the cost proxy
-- can be bounded by config max_cost_value_staleness_days (A11).
CREATE OR REPLACE VIEW v_latest_market_value AS
SELECT DISTINCT ON (v.player_id)
    v.player_id,
    v.valuation_date,
    v.market_value_eur,
    ((SELECT max(valuation_date) FROM player_valuations_market) - v.valuation_date) AS days_before_dataset_end
FROM player_valuations_market v
ORDER BY v.player_id, v.valuation_date DESC;

-- Value at each season's snapshot: last value ON OR BEFORE the snapshot date.
-- days_stale lets consumers apply max_valuation_staleness_days from config.
CREATE OR REPLACE VIEW v_market_value_at_snapshot AS
SELECT DISTINCT ON (se.season, v.player_id)
    se.season,
    v.player_id,
    v.valuation_date,
    v.market_value_eur,
    (se.snapshot_date - v.valuation_date) AS days_stale
FROM seasons se
JOIN player_valuations_market v ON v.valuation_date <= se.snapshot_date
ORDER BY se.season, v.player_id, v.valuation_date DESC;

-- Club summary for the PRODUCT season: squad from squad_membership, value at
-- the season snapshot (not the 2026 latest value), so squad and value sit at one point in time.
CREATE OR REPLACE VIEW v_club_summary AS
SELECT
    c.club_id,
    c.club_name,
    c.league_id,
    COUNT(DISTINCT sm.player_id) AS squad_size,
    COUNT(DISTINCT sm.player_id) FILTER (WHERE mv.player_id IS NOT NULL) AS squad_size_with_value,
    ROUND(AVG(mv.market_value_eur), 2) AS avg_market_value_eur,
    MAX(mv.days_stale) AS max_value_days_stale
FROM clubs c
LEFT JOIN squad_membership sm
       ON sm.club_id = c.club_id
      AND sm.season = (SELECT season FROM seasons WHERE season_role = 'product')
LEFT JOIN v_market_value_at_snapshot mv
       ON mv.player_id = sm.player_id AND mv.season = sm.season
GROUP BY c.club_id, c.club_name, c.league_id;

-- Potentially undervalued players: active config + active valuation run +
-- product season only, with confidence from player_scores.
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
    vm.reference_value_date,
    vm.value_delta_eur,
    vm.value_delta_pct,
    vm.model_version,
    ps.performance_score,
    ps.confidence_level,
    ps.config_version
FROM player_scores ps
JOIN config_versions cv ON cv.config_version = ps.config_version AND cv.is_active
JOIN seasons se ON se.season = ps.season AND se.season_role = 'product'
JOIN player_valuations_model vm
       ON vm.player_id = ps.player_id
      AND vm.season = ps.season
      AND vm.model_version = ps.valuation_model_version
JOIN model_runs mr ON mr.model_version = vm.model_version AND mr.is_active
JOIN players p ON p.player_id = ps.player_id
LEFT JOIN squad_membership sm
       ON sm.player_id = p.player_id AND sm.season = ps.season AND sm.is_primary_club
LEFT JOIN clubs c ON c.club_id = sm.club_id
LEFT JOIN leagues l ON l.league_id = c.league_id
WHERE ps.undervalued_flag = TRUE;

-- Premier League squads in the product season (client side). Age is at the
-- season snapshot date, matching the as_of_date ages the model uses, so
-- the view is not time-dependent (A10). A mid-season mover appears in both squads.
CREATE OR REPLACE VIEW v_pl_squads_product_season AS
SELECT
    p.player_id,
    p.full_name,
    p.primary_position,
    p.position_group,
    c.club_id,
    c.club_name,
    sm.is_primary_club,
    sm.minutes_played AS minutes_at_club,
    p.contract_expiry_date,
    EXTRACT(YEAR FROM age(se.snapshot_date, p.date_of_birth))::INT AS age_at_snapshot
FROM squad_membership sm
JOIN seasons se ON se.season = sm.season AND se.season_role = 'product'
JOIN players p ON p.player_id = sm.player_id
JOIN clubs c ON c.club_id = sm.club_id
JOIN leagues l ON l.league_id = c.league_id
WHERE l.is_client_league = TRUE;

-- ============================================================================
-- 13. RECORD THE MIGRATION
-- ============================================================================

INSERT INTO schema_migrations (version, name) VALUES ('001', 'review fixes');

COMMIT;
