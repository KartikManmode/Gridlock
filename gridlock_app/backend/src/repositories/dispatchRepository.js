import { db } from '../config/postgres.js';

export class DispatchRepository {
  static async findByIncidentId(incidentId) {
    return await db.fetchOne(
      'SELECT * FROM enforcement_dispatches WHERE incident_id = $1',
      [incidentId]
    );
  }

  static async create({ incidentId, officerBadgeNumber, notes = '' }) {
    return await db.fetchOne(
      `INSERT INTO enforcement_dispatches (incident_id, officer_badge_number, resolution_notes)
       VALUES ($1, $2, $3)
       RETURNING *`,
      [incidentId, officerBadgeNumber, notes]
    );
  }

  static async resolve({ incidentId, resolutionNotes = 'Incident cleared and verified.' }) {
    await db.query(
      `UPDATE enforcement_dispatches 
       SET resolution_notes = $1, resolved_at = NOW()
       WHERE incident_id = $2`,
      [resolutionNotes, incidentId]
    );
  }
}
