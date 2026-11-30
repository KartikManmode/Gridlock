import { db } from '../config/postgres.js';

export class SensorRepository {
  static async insertReading({ zoneId, vehicleCount, averageSpeed, weatherCondition }) {
    return await db.fetchOne(
      `INSERT INTO traffic_sensor_records (zone_id, vehicle_count, average_speed, weather_condition)
       VALUES ($1, $2, $3, $4)
       RETURNING *`,
      [zoneId, vehicleCount, averageSpeed, weatherCondition]
    );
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
      `SELECT vehicle_count, average_speed, weather_condition, recorded_at
       FROM traffic_sensor_records
       WHERE zone_id = $1
       ORDER BY recorded_at DESC LIMIT $2`,
      [zoneId, limit]
    );
  }
}
