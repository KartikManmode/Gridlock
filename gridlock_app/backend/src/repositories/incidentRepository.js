import { db } from '../config/postgres.js';

export class IncidentRepository {
  static async create({ zoneId, reportedBy, violationType, severity, description }) {
    return await db.fetchOne(
      `INSERT INTO incident_violations (zone_id, reported_by, violation_type, severity, status, description)
       VALUES ($1, $2, $3, $4, 'REPORTED', $5)
       RETURNING id`,
      [zoneId, reportedBy, violationType, severity, description]
    );
  }

  static async findByIdWithZone(incidentId) {
    return await db.fetchOne(
      `SELECT i.*, z.junction_name 
       FROM incident_violations i
       JOIN zones z ON i.zone_id = z.id
       WHERE i.id = $1`,
      [incidentId]
    );
  }

  static async findById(incidentId) {
    return await db.fetchOne('SELECT * FROM incident_violations WHERE id = $1', [incidentId]);
  }

  static async findAll({ status = null, limit = 50 } = {}) {
    if (status) {
      return await db.fetchAll(
        `SELECT i.*, z.junction_name, z.geohash, d.officer_badge_number, d.dispatch_time
         FROM incident_violations i
         JOIN zones z ON i.zone_id = z.id
         LEFT JOIN enforcement_dispatches d ON i.id = d.incident_id
         WHERE i.status = $1
         ORDER BY i.occurred_at DESC LIMIT $2`,
        [status, limit]
      );
    }

    return await db.fetchAll(
      `SELECT i.*, z.junction_name, z.geohash, d.officer_badge_number, d.dispatch_time
       FROM incident_violations i
       JOIN zones z ON i.zone_id = z.id
       LEFT JOIN enforcement_dispatches d ON i.id = d.incident_id
       ORDER BY i.occurred_at DESC LIMIT $1`,
      [limit]
    );
  }

  static async findActiveByZone(zoneId) {
    return await db.fetchAll(
      `SELECT id FROM incident_violations
       WHERE zone_id = $1 AND status IN ('REPORTED', 'DISPATCHED')`,
      [zoneId]
    );
  }

  static async updateStatus(incidentId, status) {
    await db.query(
      'UPDATE incident_violations SET status = $1 WHERE id = $2',
      [status, incidentId]
    );
  }
}
