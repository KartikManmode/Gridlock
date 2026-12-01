-- Phase 5 Migration: Daily forecast evaluation & drift monitoring table

CREATE TABLE IF NOT EXISTS forecast_evaluation (
    id BIGSERIAL PRIMARY KEY,
    eval_date DATE NOT NULL,
    zone_id INTEGER NOT NULL REFERENCES zones(id) ON DELETE CASCADE,
    horizon_bucket VARCHAR(16) NOT NULL,
    sample_count INTEGER NOT NULL CHECK (sample_count >= 0),
    mae DECIMAL(8, 6) NOT NULL,
    bias DECIMAL(8, 6) NOT NULL,
    model_version VARCHAR(64),
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    UNIQUE (eval_date, zone_id, horizon_bucket)
);

CREATE INDEX IF NOT EXISTS idx_forecast_eval_date_zone
  ON forecast_evaluation (eval_date DESC, zone_id);
