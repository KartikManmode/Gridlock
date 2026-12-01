-- Phase 4 Migration: Track horizon_slots, model_source, and model_version on prediction_logs
-- Note: target_timestamp already exists in schema.sql.

ALTER TABLE prediction_logs
  ADD COLUMN IF NOT EXISTS horizon_slots INTEGER DEFAULT 1,
  ADD COLUMN IF NOT EXISTS model_source VARCHAR(32) NOT NULL DEFAULT 'trained',
  ADD COLUMN IF NOT EXISTS model_version VARCHAR(64) DEFAULT 'unknown';

CREATE INDEX IF NOT EXISTS idx_prediction_logs_zone_target_ts
  ON prediction_logs (zone_id, target_timestamp);
