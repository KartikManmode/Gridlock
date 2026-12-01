# Gridlock

> Bangalore Day-Ahead (D+1) Traffic Congestion Forecasting & Enforcement Dispatch Platform.

Project Gridlock integrates:
- **Node.js + Express Backend**: Auth/RBAC, daily batch data ingestion (`/api/data/daily`), stored day-ahead forecast serving (`/api/forecast/day`), daily forecast-vs-actual evaluation (`/api/forecast/day/evaluation`), weather what-if queries, incident dispatch, and pipeline health (`/api/health/pipeline`).
- **Python FastAPI ML Service**: Stateless day-ahead (D+1) ensemble (`Signal`, `Spatial`, `Shock`, `Oracle`) evaluated via forward-chaining against 4 day-ahead baselines, with P10–P90 residual intervals, strict empty-registry health checks, and explicit `fallback_baseline` safety net (`same_slot_last_week` → `lag_24h` → `0.35`).
- **Cloud Data Stores**: PostgreSQL (`zones`, `traffic_sensor_records`, `daily_forecasts`, `forecast_evaluation`, `incident_violations`, `enforcement_dispatches`) & MongoDB Atlas GridFS (versioned model registry & pipeline state).
- **Web Frontend**: React 18, Vite, MapLibre GL, and SVG 2D fallback displaying stored D+1 predictions, Zone × Hour heatmaps, yesterday's forecast-vs-actual MAE, data-freshness badges, and weather what-if simulation (no real-time streaming).

## Structure

- [`gridlock_app/`](gridlock_app/): Application source (`backend/`, `frontend/`, `ml_service/`, `database/`, `data/`, `render.yaml`, `docker-compose.yml`).
- [`scripts/`](scripts/): Synthetic Bangalore dataset generator, Postgres seeding utilities, and `release_next_day.py` batch demo feeder.
- [`other/`](other/): Historical research experiments and design archive (unused at runtime).
