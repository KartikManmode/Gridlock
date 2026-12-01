import { db } from '../config/postgres.js';
import { mongo } from '../config/mongo.js';

export class AnalyticsRepository {
  static async getZonesForKpi() {
    return await db.fetchAll('SELECT id, junction_name, current_congestion_level FROM zones ORDER BY id ASC');
  }

  static async getSpeedAggregates(limit = 100) {
    return await db.fetchOne(
      `SELECT AVG(average_speed) AS avg_spd, COUNT(id)::int AS sample_cnt
       FROM (
         SELECT average_speed, id
         FROM traffic_sensor_records
         ORDER BY recorded_at DESC LIMIT $1
       ) sub`,
      [limit]
    );
  }

  static async getPredictionAggregates() {
    return await db.fetchOne(
      `SELECT AVG(predicted * 100.0) AS avg_cong, COUNT(id)::int AS pred_cnt
       FROM (
         SELECT predicted, id
         FROM daily_forecasts
         WHERE is_official = TRUE
           AND target_date = (SELECT MAX(target_date) FROM daily_forecasts WHERE is_official = TRUE)
       ) sub`
    );
  }

  static async getIncidentStatusCounts() {
    return await db.fetchOne(`
      SELECT
        SUM(CASE WHEN status IN ('REPORTED', 'DISPATCHED') THEN 1 ELSE 0 END)::int AS active_inc,
        SUM(CASE WHEN status = 'DISPATCHED' THEN 1 ELSE 0 END)::int AS dispatched_inc
      FROM incident_violations
    `);
  }

  static async getHighestCongestionZone() {
    return await db.fetchOne(`
      SELECT junction_name FROM zones
      WHERE current_congestion_level IN ('SEVERE', 'HIGH')
      ORDER BY CASE current_congestion_level WHEN 'SEVERE' THEN 1 WHEN 'HIGH' THEN 2 ELSE 3 END ASC, id ASC
      LIMIT 1
    `);
  }

  static async getHeatmapRawData() {
    const query = `
      SELECT z.id AS zone_id, z.junction_name, z.geohash, z.latitude, z.longitude,
             z.current_congestion_level,
             (
               SELECT df.predicted
               FROM daily_forecasts df
               WHERE df.zone_id = z.id AND df.is_official = TRUE
               ORDER BY df.target_date DESC, df.slot ASC
               LIMIT 1
             ) AS latest_forecast_volume,
             COALESCE((
               SELECT COUNT(id)::int FROM incident_violations
               WHERE zone_id = z.id AND status IN ('REPORTED', 'DISPATCHED')
             ), 0) AS active_violations
      FROM zones z
      ORDER BY z.id ASC
    `;
    return await db.fetchAll(query);
  }

  static async getActiveHotspots(limit = 10) {
    const query = `
      SELECT z.id AS zone_id, z.junction_name, z.geohash, z.latitude, z.longitude,
             COUNT(i.id)::int AS active_violation_count,
             SUM(CASE WHEN i.severity = 'HIGH' THEN 3 WHEN i.severity = 'MEDIUM' THEN 2 ELSE 1 END)::int AS risk_score
      FROM zones z
      JOIN incident_violations i ON z.id = i.zone_id
      WHERE i.status IN ('REPORTED', 'DISPATCHED')
      GROUP BY z.id
      ORDER BY risk_score DESC, active_violation_count DESC
      LIMIT $1
    `;
    return await db.fetchAll(query, [limit]);
  }

  static async getPipelineDbCounts() {
    return await db.fetchOne(`
      SELECT
        (SELECT COUNT(*)::int FROM zones) AS zones_count,
        (SELECT COUNT(*)::int FROM traffic_sensor_records) AS readings_count,
        (SELECT MAX((recorded_at AT TIME ZONE 'Asia/Kolkata')::date)::text FROM traffic_sensor_records) AS latest_actuals_date,
        (SELECT COUNT(*)::int FROM daily_forecasts WHERE is_official = TRUE) AS official_forecasts_count,
        (SELECT MAX(target_date)::text FROM daily_forecasts WHERE is_official = TRUE) AS latest_forecast_date,
        (SELECT MAX(issued_at) FROM daily_forecasts WHERE is_official = TRUE) AS latest_forecast_issued_at,
        (SELECT COUNT(*)::int FROM forecast_evaluation) AS evaluations_count,
        (SELECT MAX(eval_date)::text FROM forecast_evaluation) AS latest_eval_date
    `);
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
