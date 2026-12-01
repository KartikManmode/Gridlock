import { db } from '../config/postgres.js';

export class SensorRepository {
  static async insertReading({
    zoneId,
    vehicleCount,
    averageSpeed,
    weatherCondition,
    recordedAt = null,
    temperature = 26.5,
    source = 'sensor',
  }) {
    if (recordedAt) {
      return await db.fetchOne(
        `INSERT INTO traffic_sensor_records
           (zone_id, recorded_at, vehicle_count, average_speed, weather_condition, temperature, source)
         VALUES ($1, $2, $3, $4, $5, $6, $7)
         ON CONFLICT (zone_id, recorded_at) DO UPDATE SET
           vehicle_count = EXCLUDED.vehicle_count,
           average_speed = EXCLUDED.average_speed,
           weather_condition = EXCLUDED.weather_condition,
           temperature = EXCLUDED.temperature,
           source = EXCLUDED.source
         RETURNING *`,
        [zoneId, recordedAt, vehicleCount, averageSpeed, weatherCondition, temperature, source]
      );
    }

    return await db.fetchOne(
      `INSERT INTO traffic_sensor_records
         (zone_id, vehicle_count, average_speed, weather_condition, temperature, source)
       VALUES ($1, $2, $3, $4, $5, $6)
       RETURNING *`,
      [zoneId, vehicleCount, averageSpeed, weatherCondition, temperature, source]
    );
  }

  /**
   * Idempotent batch upsert keyed on (zone_id, recorded_at).
   */
  static async upsertBatchReadings(records) {
    if (!records || records.length === 0) return [];

    const dedupedMap = new Map();
    for (const r of records) {
      dedupedMap.set(`${r.zoneId}:${r.recordedAt}`, r);
    }
    const deduped = Array.from(dedupedMap.values());

    const chunkSize = 500;
    const upserted = [];
    for (let i = 0; i < deduped.length; i += chunkSize) {
      const chunk = deduped.slice(i, i + chunkSize);
      const placeholders = chunk
        .map(
          (_, idx) =>
            `($${idx * 7 + 1}, $${idx * 7 + 2}, $${idx * 7 + 3}, $${idx * 7 + 4}, $${idx * 7 + 5}, $${idx * 7 + 6}, $${idx * 7 + 7})`
        )
        .join(', ');
      const params = chunk.flatMap((r) => [
        r.zoneId,
        r.recordedAt,
        r.vehicleCount,
        r.averageSpeed,
        r.weatherCondition,
        r.temperature,
        r.source,
      ]);

      const rows = await db.fetchAll(
        `INSERT INTO traffic_sensor_records
           (zone_id, recorded_at, vehicle_count, average_speed, weather_condition, temperature, source)
         VALUES ${placeholders}
         ON CONFLICT (zone_id, recorded_at) DO UPDATE SET
           vehicle_count = EXCLUDED.vehicle_count,
           average_speed = EXCLUDED.average_speed,
           weather_condition = EXCLUDED.weather_condition,
           temperature = EXCLUDED.temperature,
           source = EXCLUDED.source
         RETURNING *`,
        params
      );
      upserted.push(...rows);
    }
    return upserted;
  }

  static async findRecentByZone(zoneId, limit = 20) {
    return await db.fetchAll(
      `SELECT * FROM traffic_sensor_records 
       WHERE zone_id = $1 
       ORDER BY recorded_at DESC LIMIT $2`,
      [zoneId, limit]
    );
  }

  static async findLagsForZone(zoneId, limit = 5) {
    return await db.fetchAll(
      `SELECT vehicle_count, average_speed, weather_condition, temperature, recorded_at
       FROM traffic_sensor_records
       WHERE zone_id = $1
       ORDER BY recorded_at DESC LIMIT $2`,
      [zoneId, limit]
    );
  }

  /**
   * Fetch up to `limit` sensor readings at or before `asOfIso` for timestamp-aligned lags.
   */
  static async findRecentBefore(zoneId, asOfIso, limit = 4) {
    return await db.fetchAll(
      `SELECT vehicle_count, average_speed, weather_condition, temperature, recorded_at
       FROM traffic_sensor_records
       WHERE zone_id = $1 AND recorded_at <= $2::timestamptz
       ORDER BY recorded_at DESC
       LIMIT $3`,
      [zoneId, asOfIso, limit]
    );
  }

  /**
   * Find the reading closest to `targetIso` within ±7 minutes (one 15-min slot tolerance).
   */
  static async findClosestAtTimestamp(zoneId, targetIso) {
    return await db.fetchOne(
      `SELECT vehicle_count, average_speed, weather_condition, temperature, recorded_at
       FROM traffic_sensor_records
       WHERE zone_id = $1
         AND recorded_at >= ($2::timestamptz - INTERVAL '7 minutes')
         AND recorded_at <= ($2::timestamptz + INTERVAL '7 minutes')
       ORDER BY ABS(EXTRACT(EPOCH FROM (recorded_at - $2::timestamptz))) ASC
       LIMIT 1`,
      [zoneId, targetIso]
    );
  }

  /**
   * Fetch all readings for a zone within [startIso, endIso] ordered ascending.
   */
  static async findWindowByZone(zoneId, startIso, endIso) {
    return await db.fetchAll(
      `SELECT vehicle_count, average_speed, weather_condition, temperature, recorded_at
       FROM traffic_sensor_records
       WHERE zone_id = $1
         AND recorded_at >= $2::timestamptz
         AND recorded_at <= $3::timestamptz
       ORDER BY recorded_at ASC`,
      [zoneId, startIso, endIso]
    );
  }
}
