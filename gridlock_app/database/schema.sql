-- Project Gridlock: PostgreSQL Production Relational Schema
-- Conforms to Claude Product Blueprint & Technical Specification

-- 1. USERS Table (P1: Authentication & Role-Based Access Control)
CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    email VARCHAR(255) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    role VARCHAR(50) NOT NULL CHECK (role IN ('admin', 'operator', 'citizen')),
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

-- 2. ZONES Table (P2: Geographic Junctions & Geohash Centers)
CREATE TABLE IF NOT EXISTS zones (
    id SERIAL PRIMARY KEY,
    geohash VARCHAR(12) UNIQUE NOT NULL,
    junction_name VARCHAR(255) NOT NULL,
    latitude DECIMAL(9, 6) NOT NULL CHECK (latitude >= -90.0 AND latitude <= 90.0),
    longitude DECIMAL(9, 6) NOT NULL CHECK (longitude >= -180.0 AND longitude <= 180.0),
    capacity INTEGER NOT NULL CHECK (capacity > 0),
    current_congestion_level VARCHAR(20) NOT NULL DEFAULT 'LOW' 
        CHECK (current_congestion_level IN ('LOW', 'MEDIUM', 'HIGH', 'SEVERE')),
    zone_tier VARCHAR(50) DEFAULT 'Core City'
);

-- 3. TRAFFIC_SENSOR_RECORDS Table (P2: Sensor Telemetry & Ingestion)
CREATE TABLE IF NOT EXISTS traffic_sensor_records (
    id BIGSERIAL PRIMARY KEY,
    zone_id INTEGER NOT NULL REFERENCES zones(id) ON DELETE CASCADE,
    recorded_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    vehicle_count INTEGER NOT NULL CHECK (vehicle_count >= 0),
    average_speed DECIMAL(5, 2) NOT NULL CHECK (average_speed >= 0.0),
    weather_condition VARCHAR(50) DEFAULT 'CLEAR',
    temperature DECIMAL(5, 2) DEFAULT 26.5,
    source VARCHAR(20) NOT NULL DEFAULT 'sensor' CHECK (source IN ('synthetic', 'sensor')),
    UNIQUE (zone_id, recorded_at)
);

-- 3.5 PREDICTION_LOGS Table (DEPRECATED in v3: replaced by daily_forecasts; retained for backward compatibility; target_timestamp and horizon_slots are deprecated)
CREATE TABLE IF NOT EXISTS prediction_logs (
    id BIGSERIAL PRIMARY KEY,
    zone_id INTEGER NOT NULL REFERENCES zones(id) ON DELETE CASCADE,
    requested_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    target_timestamp TIMESTAMP WITH TIME ZONE NOT NULL, -- DEPRECATED in v3
    horizon_slots INTEGER DEFAULT 1,                  -- DEPRECATED in v3
    predicted_volume DECIMAL(8, 4) NOT NULL CHECK (predicted_volume >= 0.0),
    congestion_index DECIMAL(5, 2) NOT NULL CHECK (congestion_index >= 0.0 AND congestion_index <= 100.0),
    model_confidence DECIMAL(5, 4) NOT NULL CHECK (model_confidence >= 0.0 AND model_confidence <= 1.0),
    model_source VARCHAR(32) NOT NULL DEFAULT 'trained',
    model_version VARCHAR(64) DEFAULT 'unknown',
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

-- 3.6 DAILY_FORECASTS Table (v3 Day-Ahead: 21 zones x 96 slots per target_date)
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

CREATE UNIQUE INDEX IF NOT EXISTS uq_daily_forecasts_official_slot
    ON daily_forecasts (target_date, geohash, slot)
    WHERE is_official = TRUE;

CREATE INDEX IF NOT EXISTS idx_daily_forecasts_target_date
    ON daily_forecasts (target_date, geohash, slot, issued_at DESC);

-- 4. INCIDENT_VIOLATIONS Table (P4: Incident Reporting & Chokepoint Tracking)
CREATE TABLE IF NOT EXISTS incident_violations (
    id BIGSERIAL PRIMARY KEY,
    zone_id INTEGER NOT NULL REFERENCES zones(id) ON DELETE CASCADE,
    reported_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    violation_type VARCHAR(50) NOT NULL CHECK (violation_type IN ('SPEEDING', 'PARKING', 'SIGNAL')),
    severity VARCHAR(20) NOT NULL CHECK (severity IN ('LOW', 'MEDIUM', 'HIGH')),
    status VARCHAR(50) NOT NULL DEFAULT 'REPORTED' 
        CHECK (status IN ('REPORTED', 'DISPATCHED', 'RESOLVED', 'DISMISSED')),
    description TEXT,
    occurred_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

-- 5. ENFORCEMENT_DISPATCHES Table (P4: One-to-One Officer Dispatching)
CREATE TABLE IF NOT EXISTS enforcement_dispatches (
    id BIGSERIAL PRIMARY KEY,
    incident_id BIGINT UNIQUE NOT NULL REFERENCES incident_violations(id) ON DELETE CASCADE,
    officer_badge_number VARCHAR(100) NOT NULL,
    dispatch_time TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    resolution_notes TEXT,
    resolved_at TIMESTAMP WITH TIME ZONE CHECK (resolved_at IS NULL OR resolved_at >= dispatch_time)
);

CREATE TABLE IF NOT EXISTS forecast_evaluation (
    id BIGSERIAL PRIMARY KEY,
    eval_date DATE NOT NULL,
    zone_id INTEGER NOT NULL REFERENCES zones(id) ON DELETE CASCADE,
    horizon_bucket VARCHAR(16) NOT NULL,
    sample_count INTEGER NOT NULL CHECK (sample_count >= 0),
    mae DECIMAL(8, 6) NOT NULL,
    rmse DECIMAL(8, 6),
    bias DECIMAL(8, 6) NOT NULL,
    model_version VARCHAR(64),
    model_source VARCHAR(32) DEFAULT 'trained',
    eval_details JSONB,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    UNIQUE (eval_date, zone_id, horizon_bucket)
);

-- Performance Indexes
CREATE INDEX IF NOT EXISTS idx_sensor_records_zone_time ON traffic_sensor_records(zone_id, recorded_at DESC);
CREATE INDEX IF NOT EXISTS idx_incidents_zone_status ON incident_violations(zone_id, status);
CREATE INDEX IF NOT EXISTS idx_incidents_status_time ON incident_violations(status, occurred_at DESC);
CREATE INDEX IF NOT EXISTS idx_zones_geohash ON zones(geohash);
CREATE INDEX IF NOT EXISTS idx_enforcement_incident ON enforcement_dispatches(incident_id);
CREATE INDEX IF NOT EXISTS idx_forecast_eval_date_zone ON forecast_evaluation(eval_date DESC, zone_id);
CREATE INDEX IF NOT EXISTS idx_prediction_logs_zone_target_ts ON prediction_logs(zone_id, target_timestamp);
