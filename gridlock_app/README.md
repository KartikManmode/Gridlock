# Gridlock Application

Bangalore Day-Ahead (`D+1`) Urban Traffic Congestion Forecasting & Enforcement Platform.

## Architecture & Daily Cycle

- **Product Scope (`D+1` only):** No real-time sensor stream or short-horizon rollout. Yesterday's batch actuals arrive once a day (`POST /api/data/daily` or `POST /api/data/daily/csv`) and feed evaluation, `D+1` forecasting, and weekly retraining.
- **Daily Job (`python -m jobs.daily --date D`, Render cron ~00:30 IST / `0 19 * * *` UTC):**
  1. Validates Day `D` readings (unknown geohash, duplicates upserted, off-grid 15m timestamps, demand outside `[0, 1]`, future timestamps; `input_quality = "degraded"` if completeness `< 95%`).
  2. Evaluates the official forecast issued for Day `D` (`daily_forecasts` where `is_official = TRUE`) against Day `D` actuals and writes per-zone MAE/RMSE/bias to `forecast_evaluation`.
  3. Issues the official `D+1` forecast (`21 zones × 96 slots = 2,016 rows`) via `POST /forecast/day` and stores it with `issued_at`, `model_version`, `model_source`, `is_official = TRUE`, `stale_input`, and `input_quality`. Re-running a date is idempotent and never overwrites official forecasts. If the ML service is unreachable, stores with `model_source = "fallback_baseline"` and logs a warning.
  4. Exports Day `D`'s ISO week CSV and updates the drift check (flag set if daily MAE `> 1.5 ×` validation MAE for 3 consecutive days).
- **Weekly Retrain (`python -m jobs.weekly_retrain`, Monday ~00:45 IST / `15 19 * * 0` UTC):** Trains a challenger on prior closed weeks, evaluates day-ahead on the just-closed week, promotes only if it beats the best baseline and is within `+2%` MAE of the champion, and reloads `gridlock-ml`.

## Known Limitations

1. **Synthetic Data (`synthetic-only`):** Historical training weeks `2026-W41`–`2026-W48` are synthetic; the `zone_dow_slot_mean` baseline currently outperforms the learned `blend` on stationary synthetic weeks (`0.0166` vs `0.0172` MAE).
2. **`D+1` Horizon Only:** Forecasts cover tomorrow's 96 IST slots (`00:00–23:45`). Sub-day or multi-day forecasts are out of scope.
3. **Weather Unknown Ahead of Time:** `/forecast/day` defaults tomorrow's temperature and weather to per-slot climatology unless explicitly overridden (e.g., via `POST /api/forecast/day/whatif`).
4. **Deprecated Schema Objects (retained, not dropped):** `prediction_logs` table (and its `target_timestamp` / `horizon_slots` columns) are deprecated in favor of `daily_forecasts` and `forecast_evaluation`.

## How the Daily Cycle Works and How to Check It

```bash
# 1. Start local Postgres & Mongo (from gridlock_app/)
docker compose up -d

# 2. Apply schema migrations idempotently
psql "$DATABASE_URL" -f database/schema.sql
for f in database/migrations/*.sql; do psql "$DATABASE_URL" -f "$f"; done

# 3. Seed zones and closed weekly history
cd backend && npm run seed:zones && node src/scripts/seed_traffic_history.js

# 4. Train initial model & inspect metrics/manifest
cd ../ml_service && python -m training.train

# 5. Start ML Service (8001) & Express Backend (8000)
uvicorn app.main:app --host 127.0.0.1 --port 8001
cd ../backend && npm start

# 6. Simulate daily batch release + jobs.daily
python scripts/release_next_day.py --date 2026-11-30

# 7. Verify stored forecasts, evaluation, model info, and pipeline status
curl -s "http://127.0.0.1:8000/api/forecast/day?date=2026-12-01" | head -c 400
curl -s "http://127.0.0.1:8000/api/forecast/day/evaluation?date=2026-11-30" | head -c 400
curl -s "http://127.0.0.1:8000/api/health/pipeline"
```
