import { db } from '../config/postgres.js';
import { mongo } from '../config/mongo.js';

export class PredictionRepository {
  /**
   * Insert day-ahead forecast rows into Postgres `daily_forecasts`.
   * Official rows (`isOfficial = true`) never overwrite or duplicate existing official rows.
   */
  static async insertDailyForecasts(rows, { isOfficial = false } = {}) {
    if (!rows || rows.length === 0) return [];

    const chunkSize = 400;
    const inserted = [];
    for (let i = 0; i < rows.length; i += chunkSize) {
      const chunk = rows.slice(i, i + chunkSize);
      const placeholders = chunk
        .map((_, idx) => {
          const base = idx * 14;
          return `($${base + 1}, $${base + 2}, $${base + 3}, $${base + 4}, $${base + 5}, $${base + 6}, $${base + 7}, $${base + 8}, $${base + 9}, $${base + 10}, $${base + 11}, $${base + 12}, $${base + 13}, $${base + 14})`;
        })
        .join(', ');

      const params = chunk.flatMap((r) => [
        r.targetDate,
        r.issuedAt,
        r.modelVersion,
        r.modelSource,
        r.zoneId,
        r.geohash,
        r.slot,
        r.predicted,
        r.p10,
        r.p90,
        r.modelConfidence ?? 0.5,
        Boolean(isOfficial),
        Boolean(r.staleInput),
        r.inputQuality || 'ok',
      ]);

      // Note: fallback_features_used defaults to '{}' unless passed explicitly;
      // insert via 15 params cleanly if present.
      const placeholders15 = chunk
        .map((_, idx) => {
          const base = idx * 15;
          return `($${base + 1}, $${base + 2}, $${base + 3}, $${base + 4}, $${base + 5}, $${base + 6}, $${base + 7}, $${base + 8}, $${base + 9}, $${base + 10}, $${base + 11}, $${base + 12}, $${base + 13}, $${base + 14}, $${base + 15})`;
        })
        .join(', ');

      const params15 = chunk.flatMap((r) => [
        r.targetDate,
        r.issuedAt,
        r.modelVersion,
        r.modelSource,
        r.zoneId,
        r.geohash,
        r.slot,
        r.predicted,
        r.p10,
        r.p90,
        r.modelConfidence ?? 0.5,
        Boolean(isOfficial),
        Boolean(r.staleInput),
        r.inputQuality || 'ok',
        Array.isArray(r.fallbackFeaturesUsed) ? r.fallbackFeaturesUsed : [],
      ]);

      void placeholders;
      void params;

      const conflictClause = isOfficial
        ? 'ON CONFLICT (target_date, geohash, slot) WHERE is_official = TRUE DO NOTHING'
        : '';

      const resRows = await db.fetchAll(
        `INSERT INTO daily_forecasts (
           target_date, issued_at, model_version, model_source,
           zone_id, geohash, slot, predicted, p10, p90,
           model_confidence, is_official, stale_input, input_quality,
           fallback_features_used
         )
         VALUES ${placeholders15}
         ${conflictClause}
         RETURNING id, target_date, zone_id, geohash, slot, is_official`,
        params15
      );
      inserted.push(...resRows);
    }
    return inserted;
  }

  /**
   * Read stored forecasts for `targetDate`.
   * Prefers `is_official = TRUE`; falls back to latest stored batch if no official rows exist.
   */
  static async findStoredDayForecasts(targetDate, zoneFilter = null) {
    const params = [targetDate];
    let zoneClause = '';
    if (zoneFilter !== null && zoneFilter !== undefined && `${zoneFilter}`.trim() !== '') {
      const zStr = `${zoneFilter}`.trim();
      if (/^\d+$/.test(zStr)) {
        params.push(parseInt(zStr, 10));
        zoneClause = `AND df.zone_id = $${params.length}`;
      } else {
        params.push(zStr);
        zoneClause = `AND df.geohash = $${params.length}`;
      }
    }

    // Prefer official forecasts first
    const officialRows = await db.fetchAll(
      `SELECT df.id, df.target_date::text AS target_date, df.issued_at, df.model_version, df.model_source,
              df.zone_id, df.geohash, z.junction_name, z.latitude, z.longitude, z.capacity, z.zone_tier,
              df.slot, df.predicted, df.p10, df.p90, df.model_confidence,
              df.is_official, df.stale_input, df.input_quality, df.fallback_features_used
       FROM daily_forecasts df
       LEFT JOIN zones z ON df.zone_id = z.id
       WHERE df.target_date = $1::date
         AND df.is_official = TRUE
         ${zoneClause}
       ORDER BY df.geohash ASC, df.slot ASC`,
      params
    );

    if (officialRows.length > 0) {
      return officialRows;
    }

    // Otherwise return the latest non-official batch per zone for that target_date
    return await db.fetchAll(
      `WITH ranked AS (
         SELECT df.id, df.target_date::text AS target_date, df.issued_at, df.model_version, df.model_source,
                df.zone_id, df.geohash, z.junction_name, z.latitude, z.longitude, z.capacity, z.zone_tier,
                df.slot, df.predicted, df.p10, df.p90, df.model_confidence,
                df.is_official, df.stale_input, df.input_quality, df.fallback_features_used,
                MAX(df.issued_at) OVER (PARTITION BY df.zone_id) AS zone_latest_issued_at
         FROM daily_forecasts df
         LEFT JOIN zones z ON df.zone_id = z.id
         WHERE df.target_date = $1::date
           ${zoneClause}
       )
       SELECT id, target_date, issued_at, model_version, model_source,
              zone_id, geohash, junction_name, latitude, longitude, capacity, zone_tier,
              slot, predicted, p10, p90, model_confidence,
              is_official, stale_input, input_quality, fallback_features_used
       FROM ranked
       WHERE issued_at = zone_latest_issued_at
       ORDER BY geohash ASC, slot ASC`,
      params
    );
  }

  /**
   * Read per-zone summary rows from `forecast_evaluation` for `evalDate`.
   */
  static async findEvaluationSummaryByDate(evalDate) {
    return await db.fetchAll(
      `SELECT fe.eval_date::text AS eval_date, fe.zone_id, z.geohash, z.junction_name,
              fe.horizon_bucket, fe.sample_count, fe.mae, fe.rmse, fe.bias,
              fe.model_version, fe.model_source, fe.created_at
       FROM forecast_evaluation fe
       JOIN zones z ON fe.zone_id = z.id
       WHERE fe.eval_date = $1::date
       ORDER BY fe.mae DESC, z.geohash ASC`,
      [evalDate]
    );
  }

  /**
   * Compare stored official forecasts vs actual sensor readings on `evalDate` per slot.
   */
  static async findForecastVsActualSlots(evalDate, { startUtcIso, endUtcIso, zoneFilter = null }) {
    const params = [startUtcIso, endUtcIso, evalDate];
    let zoneClause = '';
    if (zoneFilter !== null && zoneFilter !== undefined && `${zoneFilter}`.trim() !== '') {
      const zStr = `${zoneFilter}`.trim();
      if (/^\d+$/.test(zStr)) {
        params.push(parseInt(zStr, 10));
        zoneClause = `AND df.zone_id = $${params.length}`;
      } else {
        params.push(zStr);
        zoneClause = `AND df.geohash = $${params.length}`;
      }
    }

    return await db.fetchAll(
      `WITH slot_actuals AS (
         SELECT r.zone_id,
                ((EXTRACT(HOUR FROM (r.recorded_at AT TIME ZONE 'Asia/Kolkata'))::int * 4)
                 + (EXTRACT(MINUTE FROM (r.recorded_at AT TIME ZONE 'Asia/Kolkata'))::int / 15)) AS slot,
                AVG(r.vehicle_count) AS avg_vehicle_count
         FROM traffic_sensor_records r
         WHERE r.recorded_at >= $1::timestamptz
           AND r.recorded_at < ($2::timestamptz + INTERVAL '15 minutes')
         GROUP BY r.zone_id, slot
       )
       SELECT df.zone_id, df.geohash, z.junction_name, df.slot,
              df.predicted, df.p10, df.p90, df.model_version, df.model_source,
              ROUND((sa.avg_vehicle_count::numeric / GREATEST(1, z.capacity)), 4) AS actual
       FROM daily_forecasts df
       JOIN zones z ON df.zone_id = z.id
       LEFT JOIN slot_actuals sa
         ON sa.zone_id = df.zone_id
        AND sa.slot = df.slot
       WHERE df.target_date = $3::date
         AND df.is_official = TRUE
         ${zoneClause}
       ORDER BY df.geohash ASC, df.slot ASC`,
      params
    );
  }

  static async getLatestActualsDateIst() {
    const row = await db.fetchOne(
      `SELECT MAX((recorded_at AT TIME ZONE 'Asia/Kolkata')::date)::text AS latest_date
       FROM traffic_sensor_records`
    );
    return row ? row.latest_date : null;
  }

  static async getLatestOfficialForecastMeta() {
    return await db.fetchOne(
      `SELECT target_date::text AS target_date, MAX(issued_at) AS issued_at,
              MAX(model_version) AS model_version, MAX(model_source) AS model_source,
              BOOL_OR(stale_input) AS stale_input, MAX(input_quality) AS input_quality
       FROM daily_forecasts
       WHERE is_official = TRUE
       GROUP BY target_date
       ORDER BY target_date DESC
       LIMIT 1`
    );
  }

  // Legacy MongoDB / Postgres read compatibility (deprecated tables/collections)
  static async findRecentPostgresLogs(limit = 50) {
    return await db.fetchAll(
      `SELECT p.*, z.junction_name, z.geohash, z.latitude, z.longitude
       FROM prediction_logs p
       JOIN zones z ON p.zone_id = z.id
       ORDER BY p.created_at DESC LIMIT $1`,
      [limit]
    );
  }

  static async findRecentMongoDocs(limit = 50) {
    const col = await mongo.getPredictionLogsCollection();
    return col
      ? await col.find({}, { projection: { _id: 0 } }).sort({ created_at: -1 }).limit(limit).toArray()
      : [];
  }

  static async isMongoConnected() {
    return await mongo.isConnected();
  }
}
