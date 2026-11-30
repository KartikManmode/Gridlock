import { db } from '../config/postgres.js';
import { mongo } from '../config/mongo.js';

export class AnalyticsRepository {
  static async getZonesForKpi() {
    return await db.fetchAll('SELECT id, junction_name, current_congestion_level FROM zones');
  }

  static async getSpeedAggregates(limit = 100) {
    return await db.fetchOne(`
      SELECT AVG(average_speed) as avg_spd, AVG(vehicle_count) as avg_cnt 
      FROM (
        SELECT average_speed, vehicle_count 
        FROM traffic_sensor_records 
        ORDER BY recorded_at DESC LIMIT $1
      ) sub
    `, [limit]);
  }

  static async getPredictionAggregates(limit = 50) {
    return await db.fetchOne(`
      SELECT AVG(congestion_index) as avg_cong, COUNT(id)::int as pred_cnt 
      FROM (
        SELECT congestion_index, id 
        FROM prediction_logs 
        ORDER BY created_at DESC LIMIT $1
      ) sub
    `, [limit]);
  }

  static async getIncidentStatusCounts() {
    return await db.fetchOne(`
      SELECT 
        SUM(CASE WHEN status IN ('REPORTED', 'DISPATCHED') THEN 1 ELSE 0 END)::int as active_inc,
        SUM(CASE WHEN status = 'DISPATCHED' THEN 1 ELSE 0 END)::int as dispatched_inc
      FROM incident_violations
    `);
  }

  static async getHighestCongestionZone() {
    return await db.fetchOne(`
      SELECT junction_name FROM zones 
      WHERE current_congestion_level IN ('SEVERE', 'HIGH')
      LIMIT 1
    `);
  }

  static async getHeatmapRawData() {
    const query = `
      SELECT z.id as zone_id, z.junction_name, z.geohash, z.latitude, z.longitude,
             z.current_congestion_level,
             COALESCE((
                 SELECT predicted_volume FROM prediction_logs 
                 WHERE zone_id = z.id ORDER BY created_at DESC LIMIT 1
             ), 0.35) as latest_forecast_volume,
             COALESCE((
                 SELECT COUNT(id)::int FROM incident_violations 
                 WHERE zone_id = z.id AND status IN ('REPORTED', 'DISPATCHED')
             ), 0) as active_violations
      FROM zones z
    `;
    return await db.fetchAll(query);
  }

  static async getActiveHotspots(limit = 10) {
    const query = `
      SELECT z.id as zone_id, z.junction_name, z.geohash, z.latitude, z.longitude,
             COUNT(i.id)::int as active_violation_count,
             SUM(CASE WHEN i.severity = 'HIGH' THEN 3 WHEN i.severity = 'MEDIUM' THEN 2 ELSE 1 END)::int as risk_score
      FROM zones z
      JOIN incident_violations i ON z.id = i.zone_id
      WHERE i.status IN ('REPORTED', 'DISPATCHED')
      GROUP BY z.id
      ORDER BY risk_score DESC, active_violation_count DESC
      LIMIT $1
    `;
    return await db.fetchAll(query, [limit]);
  }

  static async checkHealth() {
    const [pgConnected, mongoConnected] = await Promise.all([
      db.isConnected(),
      mongo.isConnected(),
    ]);
    return {
      postgres_connected: pgConnected,
      mongo_connected: mongoConnected,
    };
  }
}
