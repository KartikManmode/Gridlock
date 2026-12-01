# Project Gridlock: Polyglot Database Architecture

This directory contains the PostgreSQL 16 schema & migrations and MongoDB 7 GridFS registry layout for **Project Gridlock (v3 Day-Ahead)**.

---

## 1. Migrations (`database/migrations/`)

1. [`001_phase1_sensor_schema.sql`](migrations/001_phase1_sensor_schema.sql) — Adds `temperature`, `source` (`synthetic`/`sensor`), and unique index `(zone_id, recorded_at)` on `traffic_sensor_records`.
2. [`002_phase4_prediction_logs.sql`](migrations/002_phase4_prediction_logs.sql) — Legacy `prediction_logs` columns (`horizon_slots`, `model_source`, `model_version`).
3. [`003_phase5_forecast_evaluation.sql`](migrations/003_phase5_forecast_evaluation.sql) — Creates `forecast_evaluation` (`eval_date`, `zone_id`, `horizon_bucket`, `sample_count`, `mae`, `bias`, `model_version`).
4. [`004_v3_day_ahead_forecasts.sql`](migrations/004_v3_day_ahead_forecasts.sql) — Creates `daily_forecasts` (with unique partial index `uq_daily_forecasts_official_slot` on `(target_date, geohash, slot) WHERE is_official = TRUE`) and adds `rmse`, `model_source`, `eval_details` to `forecast_evaluation`.

All migrations use `IF NOT EXISTS` / idempotent SQL and align with [`schema.sql`](schema.sql).

### Deprecated Tables & Columns (Kept for Compatibility; Not Written by v3)
- Table: `prediction_logs` (replaced by `daily_forecasts`)
- Columns: `prediction_logs.target_timestamp`, `prediction_logs.horizon_slots`

---

## 2. Database Verification

```bash
psql "$DATABASE_URL" -f database/schema.sql
for f in database/migrations/*.sql; do psql "$DATABASE_URL" -f "$f"; done
node database/verify_database.js
```
