-- Phase 3 (v3 Day-Ahead): Daily forecasts table & evaluation columns
-- Idempotent migration: safe to run on empty DB or existing schema.

CREATE TABLE IF NOT EXISTS daily_forecasts (
    id BIGSERIAL PRIMARY KEY,
    target_date DATE NOT NULL,
    issued_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    model_version VARCHAR(64) NOT NULL,
    model_source VARCHAR(32) NOT NULL DEFAULT 'trained',
    zone_id INTEGER REFERENCES zones(id) ON DELETE CASCADE,
    geohash VARCHAR(12) NOT NULL,
    slot INTEGER NOT NULL CHECK (slot >= 0 AND slot <= 95),
    predicted DECIMAL(8, 4) NOT NULL CHECK (predicted >= 0.0 AND predicted <= 1.0),
    p10 DECIMAL(8, 4) NOT NULL CHECK (p10 >= 0.0 AND p10 <= 1.0),
    p90 DECIMAL(8, 4) NOT NULL CHECK (p90 >= 0.0 AND p90 <= 1.0),
    model_confidence DECIMAL(5, 4) DEFAULT 0.5000 CHECK (model_confidence >= 0.0 AND model_confidence <= 1.0),
    is_official BOOLEAN NOT NULL DEFAULT FALSE,
    stale_input BOOLEAN NOT NULL DEFAULT FALSE,
    input_quality VARCHAR(20) NOT NULL DEFAULT 'ok',
    fallback_features_used TEXT[] DEFAULT '{}'
);

-- Guarantees at most one official forecast per (target_date, geohash, slot)
CREATE UNIQUE INDEX IF NOT EXISTS uq_daily_forecasts_official_slot
    ON daily_forecasts (target_date, geohash, slot)
    WHERE is_official = TRUE;

CREATE INDEX IF NOT EXISTS idx_daily_forecasts_target_date
    ON daily_forecasts (target_date, geohash, slot, issued_at DESC);

ALTER TABLE forecast_evaluation
    ADD COLUMN IF NOT EXISTS rmse DECIMAL(8, 6),
    ADD COLUMN IF NOT EXISTS model_source VARCHAR(32) DEFAULT 'trained',
    ADD COLUMN IF NOT EXISTS eval_details JSONB;
