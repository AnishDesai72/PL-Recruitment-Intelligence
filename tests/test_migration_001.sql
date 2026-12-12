-- ============================================================================
-- tests/test_migration_001.sql
-- Run on a FRESH database after applying db/schema.sql and
-- db/migrations/001_review_fixes.sql:
--
--     psql -v ON_ERROR_STOP=1 -f tests/test_migration_001.sql
--
-- Everything runs in one transaction that is ROLLED BACK at the end, so the
-- script is re-runnable. Any failed assertion raises an exception.
-- Each test cites the review item it covers (A1..C27).
-- ============================================================================

BEGIN;
SET search_path TO recruitment, public;

CREATE FUNCTION pg_temp.expect_fail(stmt text, label text) RETURNS void AS $$
BEGIN
    BEGIN
        EXECUTE stmt;
    EXCEPTION WHEN OTHERS THEN
        RAISE NOTICE 'PASS (rejected as expected): %  [%]', label, left(SQLERRM, 90);
        RETURN;
    END;
    RAISE EXCEPTION 'FAIL (statement succeeded but must be rejected): %', label;
END $$ LANGUAGE plpgsql;

CREATE FUNCTION pg_temp.expect_ok(stmt text, label text) RETURNS void AS $$
BEGIN
    EXECUTE stmt;
    RAISE NOTICE 'PASS: %', label;
EXCEPTION WHEN OTHERS THEN
    RAISE EXCEPTION 'FAIL (unexpected error): % -- %', label, SQLERRM;
END $$ LANGUAGE plpgsql;

CREATE FUNCTION pg_temp.assert(cond boolean, label text) RETURNS void AS $$
BEGIN
    IF cond IS DISTINCT FROM TRUE THEN
        RAISE EXCEPTION 'FAIL: %', label;
    END IF;
    RAISE NOTICE 'PASS: %', label;
END $$ LANGUAGE plpgsql;

-- ---------------------------------------------------------------- seed ----
INSERT INTO seasons VALUES ('2024-25','product','2025-06-01'), ('2025-26','validation','2026-06-01');
INSERT INTO leagues (league_name, country, is_client_league, in_scouting_pool)
VALUES ('Premier League','England',TRUE,TRUE), ('La Liga','Spain',FALSE,TRUE);
INSERT INTO clubs (club_name, league_id, source_club_id_tm) VALUES
    ('Club A', (SELECT league_id FROM leagues WHERE league_name='Premier League'), 'tm1'),
    ('Club B', (SELECT league_id FROM leagues WHERE league_name='Premier League'), 'tm2'),
    ('Club C', (SELECT league_id FROM leagues WHERE league_name='La Liga'), 'tm3');
INSERT INTO config_versions (config_version, config_hash, is_active) VALUES ('cfg-a','h1',TRUE), ('cfg-b','h2',FALSE);
INSERT INTO model_runs (model_name, model_version, model_kind, is_active) VALUES
    ('valuation_xgb',      'val_xgb_v1.0_2026-10-07',                 'valuation',  TRUE),
    ('valuation_xgb',      'val_xgb_v1.1_2026-10-08',                 'valuation',  FALSE),
    ('cluster_kmeans_mid', 'cluster_kmeans_mid_v1.0_2026-10-07',      'clustering', TRUE),
    ('similarity_cosine',  'sim_cosine_knn_v1.0_2026-10-07',          'similarity', TRUE),
    ('similarity_cosine',  'sim_cosine_knn_v1.1_2026-10-08',          'similarity', FALSE);
INSERT INTO players (full_name, name_normalized, date_of_birth, primary_position, secondary_position) VALUES
    ('Alpha One',  'alpha one',  '2000-01-01', 'ST', NULL),
    ('Beta Two',   'beta two',   '1995-03-10', 'CB', 'ST'),
    ('Gamma Three','gamma three','1990-07-07', 'GK', NULL),
    ('Delta Four', 'delta four', '2001-09-09', 'CM', 'CM');

CREATE FUNCTION pg_temp.pid(n text) RETURNS int AS $$ SELECT player_id FROM players WHERE name_normalized = n $$ LANGUAGE sql;
CREATE FUNCTION pg_temp.cid(n text) RETURNS int AS $$ SELECT club_id FROM clubs WHERE club_name = n $$ LANGUAGE sql;
CREATE FUNCTION pg_temp.lid(n text) RETURNS int AS $$ SELECT league_id FROM leagues WHERE league_name = n $$ LANGUAGE sql;

-- ------------------------------------------------------------- A1 -------
SELECT pg_temp.assert(length('cluster_kmeans_mid_v1.0_2026-10-07') = 34, 'A1 fixture really is >30 chars');
SELECT pg_temp.assert((SELECT count(*) FROM model_runs WHERE length(model_version) > 30) >= 1,
    'A1 model_version longer than 30 chars is accepted');

-- ------------------------------------------------------------- A3 -------
-- model kind is enforced by FK: a clustering run cannot back a valuation row.
SELECT pg_temp.expect_fail(format($f$
    INSERT INTO player_valuations_model (player_id, season, model_version, model_value_eur)
    VALUES (%s, '2024-25', 'cluster_kmeans_mid_v1.0_2026-10-07', 1000000)$f$, pg_temp.pid('alpha one')),
    'A3 clustering run rejected in player_valuations_model');
SELECT pg_temp.expect_fail(format($f$
    INSERT INTO player_clusters (player_id, season, position, cluster_label, model_version)
    VALUES (%s, '2024-25', 'ST', 1, 'val_xgb_v1.0_2026-10-07')$f$, pg_temp.pid('alpha one')),
    'A3 valuation run rejected in player_clusters');
SELECT pg_temp.expect_fail(format($f$
    INSERT INTO recruitment_scores (target_club_id, candidate_player_id, season, overall_score, config_version, model_version)
    VALUES (%s, %s, '2024-25', 50, 'cfg-a', 'sim_cosine_knn_v1.0_2026-10-07')$f$, pg_temp.cid('Club A'), pg_temp.pid('alpha one')),
    'A3 recruitment_scores.model_version must be a valuation run');

-- player_similarity: model_version required, and part of the key (history kept).
SELECT pg_temp.expect_fail(format($f$
    INSERT INTO player_similarity (player_id, similar_player_id, season, similarity_score, rank)
    VALUES (%s, %s, '2024-25', 0.9, 1)$f$, pg_temp.pid('alpha one'), pg_temp.pid('beta two')),
    'A3 player_similarity.model_version is NOT NULL');
SELECT pg_temp.expect_ok(format($f$
    INSERT INTO player_similarity (player_id, similar_player_id, season, similarity_score, rank, model_version)
    VALUES (%1$s, %2$s, '2024-25', 0.9, 1, 'sim_cosine_knn_v1.0_2026-10-07'),
           (%1$s, %2$s, '2024-25', 0.8, 1, 'sim_cosine_knn_v1.1_2026-10-08')$f$,
    pg_temp.pid('alpha one'), pg_temp.pid('beta two')),
    'A3 two similarity model versions coexist for the same pair');

-- recruitment_scores: two config versions coexist.
SELECT pg_temp.expect_ok(format($f$
    INSERT INTO recruitment_scores (target_club_id, candidate_player_id, season, overall_score, config_version, model_version)
    VALUES (%1$s, %2$s, '2024-25', 50, 'cfg-a', 'val_xgb_v1.0_2026-10-07'),
           (%1$s, %2$s, '2024-25', 55, 'cfg-b', 'val_xgb_v1.0_2026-10-07')$f$,
    pg_temp.cid('Club A'), pg_temp.pid('alpha one')),
    'A3 two config versions coexist in recruitment_scores');

-- ------------------------------------------------------------- A8 -------
INSERT INTO player_valuations_model (player_id, season, model_version, model_value_eur, reference_value_eur, reference_value_date)
VALUES (pg_temp.pid('alpha one'), '2024-25', 'val_xgb_v1.0_2026-10-07', 10000000, 100000, '2025-05-20');
SELECT pg_temp.assert((SELECT value_delta_pct FROM player_valuations_model WHERE player_id = pg_temp.pid('alpha one')) = 9900.00,
    'A8 value_delta_pct +9900% stored (used to overflow NUMERIC(6,2))');
SELECT pg_temp.expect_fail(format($f$
    INSERT INTO player_valuations_model (player_id, season, model_version, model_value_eur, reference_value_eur)
    VALUES (%s, '2024-25', 'val_xgb_v1.1_2026-10-08', 1000000, 500000)$f$, pg_temp.pid('beta two')),
    'A2 reference value without its date is rejected');

-- ------------------------------------------------------------- A5 -------
INSERT INTO transfers (player_id, transfer_date, from_club_tm_id, to_club_tm_id, from_club_name_raw, to_club_name_raw, transfer_fee_eur, transfer_type)
VALUES (pg_temp.pid('beta two'), '2024-07-01', 'tm900', NULL, 'Outside Club', NULL, 5000000, 'permanent');
SELECT pg_temp.expect_ok(format($f$
    INSERT INTO transfers (player_id, transfer_date, from_club_tm_id, to_club_tm_id, transfer_fee_eur)
    VALUES (%s, DATE '2024-07-01', 'tm900', NULL, 5000000)
    ON CONFLICT (player_id, COALESCE(transfer_date, DATE '0001-01-01'), COALESCE(from_club_tm_id, ''), COALESCE(to_club_tm_id, ''))
    DO NOTHING$f$, pg_temp.pid('beta two')),
    'A5 re-loading a transfer with a NULL club is a no-op (upsert pattern)');
SELECT pg_temp.assert((SELECT count(*) FROM transfers) = 1, 'A5 no duplicate row after re-load (NULL club compared equal)');
SELECT pg_temp.expect_fail(format($f$
    INSERT INTO transfers (player_id, transfer_date, from_club_tm_id, to_club_tm_id)
    VALUES (%s, DATE '2024-07-01', 'tm900', NULL)$f$, pg_temp.pid('beta two')),
    'A5 plain duplicate rejected by the natural key');
SELECT pg_temp.expect_ok(format($f$
    INSERT INTO transfers (player_id, transfer_date, from_club_tm_id, to_club_tm_id, transfer_type)
    VALUES (%s, DATE '2023-01-01', 'tm1', 'tm2', 'unknown')$f$, pg_temp.pid('beta two')),
    'A5 transfer_type unknown allowed (type is inferred, not in the source)');

-- ------------------------------------------------------------- A6 -------
-- failures are storable
SELECT pg_temp.expect_ok($f$
    INSERT INTO player_source_mapping (player_id, source_system, source_player_id, source_season, match_rule, review_status)
    VALUES (NULL, 'top5_merged', 'rowkey-unmatched-1', '2024-25', 'NONE', 'needs_review')$f$,
    'A6 unmatched stats row stored with player_id NULL (needs_review)');
SELECT pg_temp.expect_ok($f$
    INSERT INTO player_source_mapping (player_id, source_system, source_player_id, source_season, match_rule, match_method, review_status)
    VALUES (NULL, 'top5_merged', 'rowkey-rejected-1', '2024-25', 'MANUAL', 'manual_review', 'rejected')$f$,
    'A6 manual REJECT stored');
SELECT pg_temp.expect_fail($f$
    INSERT INTO player_source_mapping (player_id, source_system, source_player_id, source_season, review_status)
    VALUES (NULL, 'top5_merged', 'rowkey-bad-1', '2024-25', 'auto_accepted')$f$,
    'A6 an accepted mapping must still have a player_id');
-- the same source id in two seasons is two stats rows, but the same row twice is a duplicate
SELECT pg_temp.expect_ok(format($f$
    INSERT INTO player_source_mapping (player_id, source_system, source_player_id, source_season, match_rule, review_status)
    VALUES (%1$s, 'top5_merged', 'k-alpha', '2024-25', 'A', 'auto_accepted'),
           (%1$s, 'top5_merged', 'k-alpha', '2025-26', 'A', 'auto_accepted')$f$, pg_temp.pid('alpha one')),
    'A6 same stats-row key in two seasons is allowed');
SELECT pg_temp.expect_fail(format($f$
    INSERT INTO player_source_mapping (player_id, source_system, source_player_id, source_season, review_status)
    VALUES (%s, 'top5_merged', 'k-alpha', '2024-25', 'auto_accepted')$f$, pg_temp.pid('alpha one')),
    'A6 duplicate (source, id, season) rejected');
-- candidates for a tie
SELECT pg_temp.expect_ok(format($f$
    INSERT INTO player_mapping_candidates (mapping_id, player_id, candidate_score, candidate_rank)
    SELECT mapping_id, %s, 0.91, 1 FROM player_source_mapping WHERE source_player_id = 'rowkey-unmatched-1'$f$, pg_temp.pid('delta four')),
    'A6 candidate list stored for a review row');
-- automatic re-runs never overwrite manual decisions
INSERT INTO player_source_mapping (player_id, source_system, source_player_id, source_season, match_rule, match_method, review_status, match_confidence)
VALUES (pg_temp.pid('alpha one'), 'top5_merged', 'k-manual', '2024-25', 'MANUAL', 'manual_review', 'manual_accepted', 1.0);
UPDATE player_source_mapping
   SET player_id = pg_temp.pid('beta two'), match_method = 'name_club', review_status = 'auto_accepted', match_confidence = 0.9
 WHERE source_player_id = 'k-manual';
SELECT pg_temp.assert((SELECT player_id = pg_temp.pid('alpha one') AND review_status = 'manual_accepted'
                         FROM player_source_mapping WHERE source_player_id = 'k-manual'),
    'A6 automatic UPDATE cannot overwrite a manual decision');
-- but a human can change their own decision
UPDATE player_source_mapping SET player_id = pg_temp.pid('beta two'), match_method = 'manual_review'
 WHERE source_player_id = 'k-manual';
SELECT pg_temp.assert((SELECT player_id = pg_temp.pid('beta two') FROM player_source_mapping WHERE source_player_id = 'k-manual'),
    'A6 a manual re-decision is still allowed');

-- ------------------------------------------------------------- A4 / A10 / A11 : views
INSERT INTO squad_membership (player_id, club_id, season, appearances, minutes_played, membership_source, is_primary_club) VALUES
    (pg_temp.pid('alpha one'),  pg_temp.cid('Club A'), '2024-25', 30, 2500, 'appearances',     TRUE),
    (pg_temp.pid('beta two'),   pg_temp.cid('Club A'), '2024-25', 5,  300,  'appearances',     FALSE),
    (pg_temp.pid('beta two'),   pg_temp.cid('Club B'), '2024-25', 20, 1700, 'appearances',     TRUE),
    (pg_temp.pid('delta four'), pg_temp.cid('Club A'), '2024-25', NULL, NULL, 'valuation_record', TRUE);  -- zero-appearance squad player

SELECT pg_temp.assert((SELECT squad_size FROM v_club_summary WHERE club_name = 'Club A') = 3,
    'A18 zero-appearance squad member and mid-season mover both count in the squad');
SELECT pg_temp.assert((SELECT count(*) FROM squad_membership WHERE player_id = pg_temp.pid('beta two')) = 2,
    'A9/A18 a mid-season mover has one membership row per club');
SELECT pg_temp.expect_fail(format($f$
    INSERT INTO squad_membership (player_id, club_id, season, membership_source, is_primary_club)
    VALUES (%s, %s, '2024-25', 'appearances', TRUE)$f$, pg_temp.pid('beta two'), pg_temp.cid('Club C')),
    'A9 only one primary club per player-season');

-- market values: one before and one AFTER the 2025-06-01 snapshot
INSERT INTO player_valuations_market (player_id, valuation_date, market_value_eur) VALUES
    (pg_temp.pid('alpha one'), '2025-05-01', 20000000),
    (pg_temp.pid('alpha one'), '2026-03-01', 60000000),
    (pg_temp.pid('beta two'),  '2025-06-01', 8000000);
SELECT pg_temp.assert((SELECT market_value_eur FROM v_market_value_at_snapshot
                        WHERE player_id = pg_temp.pid('alpha one') AND season = '2024-25') = 20000000,
    'A2 snapshot value is the last value ON OR BEFORE the snapshot date (the 2026 value is ignored)');
SELECT pg_temp.assert((SELECT days_stale FROM v_market_value_at_snapshot
                        WHERE player_id = pg_temp.pid('alpha one') AND season = '2024-25') = 31,
    'A2 days_stale exposed so config staleness can be applied');
SELECT pg_temp.assert((SELECT market_value_eur FROM v_latest_market_value WHERE player_id = pg_temp.pid('alpha one')) = 60000000,
    'A11 v_latest_market_value still returns the latest value (cost proxy)');
SELECT pg_temp.assert((SELECT days_before_dataset_end FROM v_latest_market_value WHERE player_id = pg_temp.pid('beta two')) = 273,
    'A11 cost-proxy staleness measured against dataset end, not now()');
SELECT pg_temp.assert((SELECT avg_market_value_eur FROM v_club_summary WHERE club_name = 'Club A') = 14000000.00,
    'A11 v_club_summary averages SNAPSHOT values (20M and 8M) not the 2026 latest (60M)');
SELECT pg_temp.assert((SELECT squad_size_with_value FROM v_club_summary WHERE club_name = 'Club A') = 2,
    'A11 squad_size_with_value reports how many squad members have a value');

-- age view: deterministic, at the snapshot date
SELECT pg_temp.assert((SELECT age_at_snapshot FROM v_pl_squads_product_season WHERE player_id = pg_temp.pid('alpha one')) = 25,
    'A10 age is at the 2025-06-01 snapshot (born 2000-01-01 -> 25), independent of today');
SELECT pg_temp.assert((SELECT count(*) FROM v_pl_squads_product_season WHERE player_id = pg_temp.pid('beta two')) = 2,
    'A18 mid-season mover appears in both PL squads');

-- the validation season must never leak through a view (D3)
INSERT INTO player_season_stats (player_id, club_id, league_id, season, minutes_played, nineties, goals)
VALUES (pg_temp.pid('alpha one'), pg_temp.cid('Club A'), pg_temp.lid('Premier League'), '2024-25', 2500, 27.78, 10),
       (pg_temp.pid('alpha one'), pg_temp.cid('Club A'), pg_temp.lid('Premier League'), '2025-26', 2000, 22.22, 8);
SELECT pg_temp.assert((SELECT count(*) FROM v_player_per90_stats) = 1 AND
                      (SELECT season FROM v_player_per90_stats) = '2024-25',
    'A4 v_player_per90_stats returns the product season only');

INSERT INTO player_valuations_model (player_id, season, model_version, model_value_eur, reference_value_eur, reference_value_date)
VALUES (pg_temp.pid('alpha one'), '2025-26', 'val_xgb_v1.0_2026-10-07', 30000000, 20000000, '2026-05-01');
INSERT INTO player_scores (player_id, season, config_version, feature_version, position_pool, is_low_sample,
                           performance_score, confidence_level, valuation_model_version, undervalued_flag)
VALUES (pg_temp.pid('alpha one'), '2024-25', 'cfg-a', 'f1', 'ST', FALSE, 80.5, 'high', 'val_xgb_v1.0_2026-10-07', TRUE),
       (pg_temp.pid('alpha one'), '2025-26', 'cfg-a', 'f1', 'ST', FALSE, 78.0, 'high', 'val_xgb_v1.0_2026-10-07', TRUE),
       (pg_temp.pid('alpha one'), '2024-25', 'cfg-b', 'f1', 'ST', FALSE, 60.0, 'low',  'val_xgb_v1.0_2026-10-07', TRUE);
SELECT pg_temp.assert((SELECT count(*) FROM v_undervalued_players) = 1,
    'A4 v_undervalued_players: product season + active config only (2025-26 and inactive config excluded)');
SELECT pg_temp.assert((SELECT season || confidence_level FROM v_undervalued_players) = '2024-25high',
    'A17 confidence tier is available wherever a value is shown');
UPDATE model_runs SET is_active = FALSE WHERE model_version = 'val_xgb_v1.0_2026-10-07';
SELECT pg_temp.assert((SELECT count(*) FROM v_undervalued_players) = 0, 'A4 inactive model run drops out of the view');
UPDATE model_runs SET is_active = TRUE WHERE model_version = 'val_xgb_v1.0_2026-10-07';

SELECT pg_temp.expect_fail(format($f$
    INSERT INTO player_scores (player_id, season, config_version, feature_version, position_pool, is_low_sample, undervalued_flag)
    VALUES (%s, '2024-25', 'cfg-a', 'f2', 'ST', FALSE, TRUE)$f$, pg_temp.pid('beta two')),
    'A24 undervalued_flag requires the valuation model version it came from');
SELECT pg_temp.expect_fail(format($f$
    INSERT INTO player_scores (player_id, season, config_version, feature_version, position_pool, is_low_sample, performance_score)
    VALUES (%s, '2024-25', 'cfg-a', 'f3', 'ST', FALSE, 140)$f$, pg_temp.pid('beta two')),
    'A23 performance_score outside 0-100 rejected');
SELECT pg_temp.expect_fail(format($f$
    INSERT INTO player_scores (player_id, season, config_version, feature_version, position_pool, is_low_sample)
    VALUES (%s, '2024-25', 'cfg-a', 'f3', 'GK', FALSE)$f$, pg_temp.pid('gamma three')),
    'D8 goalkeepers have no row in player_scores');

-- ------------------------------------------------------------- A22 ------
SELECT pg_temp.expect_ok(format($f$
    INSERT INTO player_season_gk_stats (player_id, club_id, league_id, season, minutes_played)
    VALUES (%1$s, %2$s, %4$s, '2024-25', 900), (%1$s, %3$s, %4$s, '2024-25', 800)$f$,
    pg_temp.pid('gamma three'), pg_temp.cid('Club A'), pg_temp.cid('Club B'), pg_temp.lid('Premier League')),
    'A22 mid-season goalkeeper mover stored as two rows with league_id');

-- ------------------------------------------------------------- A23 ------
SELECT pg_temp.assert((SELECT position_group FROM players WHERE name_normalized = 'beta two') = 'DEF'
                  AND (SELECT position_group FROM players WHERE name_normalized = 'alpha one') = 'FWD',
    'A23 position_group is derived from primary_position (cannot be CB/FWD)');
SELECT pg_temp.expect_fail($f$UPDATE players SET position_group = 'FWD' WHERE name_normalized = 'beta two'$f$,
    'A23 position_group cannot be written directly');
SELECT pg_temp.assert((SELECT is_versatile FROM players WHERE name_normalized = 'beta two') = TRUE
                  AND (SELECT is_versatile FROM players WHERE name_normalized = 'delta four') = FALSE
                  AND (SELECT is_versatile FROM players WHERE name_normalized = 'alpha one') = FALSE,
    'A24 is_versatile derived (secondary differing from primary)');
SELECT pg_temp.expect_fail(format($f$
    INSERT INTO player_clusters (player_id, season, position, cluster_label, model_version)
    VALUES (%s, '2024-25', 'DEF', 1, 'cluster_kmeans_mid_v1.0_2026-10-07')$f$, pg_temp.pid('beta two')),
    'A23/A26 clusters carry a canonical primary position, not a group');
SELECT pg_temp.expect_ok(format($f$
    INSERT INTO player_clusters (player_id, season, position, cluster_label, model_version)
    VALUES (%s, '2024-25', 'CB', 1, 'cluster_kmeans_mid_v1.0_2026-10-07')$f$, pg_temp.pid('beta two')),
    'A26 cluster stored per primary position');
SELECT pg_temp.expect_fail(format($f$
    INSERT INTO player_season_stats (player_id, club_id, league_id, season) VALUES (%s, %s, %s, '2024/25')$f$,
    pg_temp.pid('beta two'), pg_temp.cid('Club A'), pg_temp.lid('Premier League')),
    'A23 malformed season label rejected');
SELECT pg_temp.expect_fail(format($f$
    INSERT INTO player_season_stats (player_id, club_id, league_id, season) VALUES (%s, %s, %s, '2019-20')$f$,
    pg_temp.pid('beta two'), pg_temp.cid('Club A'), pg_temp.lid('Premier League')),
    'A23 season not in the seasons table rejected');
SELECT pg_temp.expect_fail(format($f$
    INSERT INTO recruitment_scores (target_club_id, candidate_player_id, season, overall_score, config_version, model_version)
    VALUES (%s, %s, '2024-25', 101, 'cfg-a', 'val_xgb_v1.0_2026-10-07')$f$, pg_temp.cid('Club B'), pg_temp.pid('alpha one')),
    'A23 overall_score above 100 rejected');
SELECT pg_temp.expect_fail(format($f$
    INSERT INTO recruitment_scores (target_club_id, candidate_player_id, season, overall_score, model_version)
    VALUES (%s, %s, '2024-25', 50, 'val_xgb_v1.0_2026-10-07')$f$, pg_temp.cid('Club B'), pg_temp.pid('alpha one')),
    'A23 config_version is required on recruitment_scores');
SELECT pg_temp.expect_fail(format($f$
    INSERT INTO squad_needs (club_id, season, position_group, config_version) VALUES (%s, '2024-25', 'MID', 'unversioned')$f$,
    pg_temp.cid('Club A')),
    'A23 squad_needs cannot use an unregistered config_version');
-- data-limited positions: no score, no priority
SELECT pg_temp.expect_ok(format($f$
    INSERT INTO squad_needs (club_id, season, position_group, config_version, data_limited, need_score, priority)
    VALUES (%s, '2024-25', 'MID', 'cfg-a', TRUE, NULL, NULL)$f$, pg_temp.cid('Club A')),
    'A13 data-limited position stored with NULL need and NULL priority');
SELECT pg_temp.expect_fail(format($f$
    INSERT INTO squad_needs (club_id, season, position_group, config_version, data_limited, need_score, priority)
    VALUES (%s, '2024-25', 'DEF', 'cfg-a', TRUE, 0, 1)$f$, pg_temp.cid('Club A')),
    'A13 data-limited position can neither be zero nor top priority');
-- at most one product season / active config / active run per name
SELECT pg_temp.expect_fail($f$INSERT INTO seasons VALUES ('2026-27','product','2027-06-01')$f$, 'A23 only one product season');
SELECT pg_temp.expect_fail($f$INSERT INTO config_versions (config_version, config_hash, is_active) VALUES ('cfg-c','h3',TRUE)$f$,
    'A23 only one active config');
SELECT pg_temp.expect_fail($f$UPDATE model_runs SET is_active = TRUE WHERE model_version = 'val_xgb_v1.1_2026-10-08'$f$,
    'A23 only one active run per model_name');

-- ------------------------------------------------------------- A21 ------
INSERT INTO optimization_runs (target_club_id, budget_eur, config_version, model_version)
VALUES (pg_temp.cid('Club A'), 50000000, 'cfg-a', 'val_xgb_v1.0_2026-10-07');
SELECT pg_temp.expect_fail(format($f$
    INSERT INTO optimization_results (run_id, plan_number, player_id)
    SELECT run_id, 1, %s FROM optimization_runs$f$, pg_temp.pid('alpha one')),
    'A21 a result needs its plan row first');
INSERT INTO optimization_plans (run_id, plan_number, solver_status, objective_value, total_cost_eur)
SELECT run_id, n, 'OPTIMAL', 1000 - n, 40000000 + n FROM optimization_runs, generate_series(1,3) n;
SELECT pg_temp.assert((SELECT count(DISTINCT objective_value) FROM optimization_plans) = 3,
    'A21 each alternative plan keeps its own objective, cost and status');
SELECT pg_temp.expect_ok(format($f$
    INSERT INTO optimization_results (run_id, plan_number, player_id)
    SELECT run_id, 2, %s FROM optimization_runs$f$, pg_temp.pid('alpha one')), 'A21 result stored under its plan');
SELECT pg_temp.expect_fail(format($f$
    INSERT INTO optimization_results (run_id, plan_number, player_id)
    SELECT run_id, 2, %s FROM optimization_runs$f$, pg_temp.pid('alpha one')), 'A21 same player twice in one plan rejected');

-- ------------------------------------------------------------- A27 ------
SELECT pg_temp.assert(NOT EXISTS (
    SELECT 1 FROM pg_constraint c
     WHERE c.contype = 'f' AND c.confrelid = 'recruitment.players'::regclass AND c.confdeltype = 'c'),
    'A27 no foreign key cascades a delete from players (facts are immutable)');
SELECT pg_temp.expect_fail(format($f$DELETE FROM players WHERE player_id = %s$f$, pg_temp.pid('alpha one')),
    'A27 a player with stats cannot be deleted');

-- ------------------------------------------------------------- minor ----
SELECT pg_temp.assert(NOT EXISTS (
    SELECT 1
      FROM pg_constraint c
     WHERE c.contype = 'f'
       AND c.conrelid::regclass::text LIKE 'recruitment.%'
       AND c.confrelid::regclass::text IN ('recruitment.players','recruitment.clubs','recruitment.leagues','recruitment.model_runs')
       AND NOT EXISTS (SELECT 1 FROM pg_index i WHERE i.indrelid = c.conrelid AND i.indkey[0] = c.conkey[1])),
    'minor every FK to players/clubs/leagues/model_runs has an index led by its column');
SELECT pg_temp.expect_fail($f$INSERT INTO clubs (club_name, league_id, source_club_id_tm) VALUES ('Dup', (SELECT min(league_id) FROM leagues), 'tm1')$f$,
    'minor source_club_id_tm is unique');
INSERT INTO players (full_name, name_normalized, primary_position, updated_at) VALUES ('Old Row','old row','CM','2000-01-01');
UPDATE players SET height_cm = 180 WHERE name_normalized = 'old row';
SELECT pg_temp.assert((SELECT updated_at > '2000-01-01' FROM players WHERE name_normalized = 'old row'),
    'minor updated_at maintained by trigger');
SELECT pg_temp.assert((SELECT count(*) FROM schema_migrations WHERE version IN ('000','001')) = 2,
    'minor migrations recorded');
SELECT pg_temp.assert(COALESCE((SELECT array_to_string(s.setconfig, ',')
                                  FROM pg_db_role_setting s JOIN pg_database d ON d.oid = s.setdatabase
                                 WHERE d.datname = current_database() AND s.setrole = 0), '') LIKE '%search_path=recruitment%',
    'A7 search_path persisted on the database');

ROLLBACK;
\echo ALL TESTS PASSED
