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

    // Deduplicate within the batch keeping the last occurrence per (zoneId, recordedAt)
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
}
