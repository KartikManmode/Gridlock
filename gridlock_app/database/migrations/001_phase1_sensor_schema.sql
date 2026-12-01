-- Phase 1 Migration: Support dated weekly sensor telemetry, temperature, source tracking, and idempotent upserts

ALTER TABLE traffic_sensor_records
  ADD COLUMN IF NOT EXISTS temperature DECIMAL(5, 2) DEFAULT 26.5,
  ADD COLUMN IF NOT EXISTS source VARCHAR(20) NOT NULL DEFAULT 'sensor'
    CHECK (source IN ('synthetic', 'sensor'));

-- Deduplicate any pre-existing duplicate (zone_id, recorded_at) rows before adding unique index
DELETE FROM traffic_sensor_records a
USING traffic_sensor_records b
WHERE a.id < b.id
  AND a.zone_id = b.zone_id
  AND a.recorded_at = b.recorded_at;

CREATE UNIQUE INDEX IF NOT EXISTS uq_sensor_records_zone_recorded_at
  ON traffic_sensor_records (zone_id, recorded_at);
