import { DispatchRepository } from '../repositories/dispatchRepository.js';
import { IncidentRepository } from '../repositories/incidentRepository.js';

export class DispatchService {
  static async dispatchUnit(req) {
    const incident = await IncidentRepository.findById(req.incident_id);
    if (!incident) {
      throw new Error(`Incident ID ${req.incident_id} does not exist.`);
    }

    const existing = await DispatchRepository.findByIncidentId(req.incident_id);
    if (existing) {
      throw new Error(`Enforcement unit already dispatched to Incident ID ${req.incident_id}.`);
    }

    const inserted = await DispatchRepository.create({
      incidentId: req.incident_id,
      officerBadgeNumber: req.officer_badge_number,
      notes: req.notes || '',
    });

    await IncidentRepository.updateStatus(req.incident_id, 'DISPATCHED');

    return inserted;
  }

  static async resolveIncident(req) {
    const incident = await IncidentRepository.findById(req.incident_id);
    if (!incident) {
      throw new Error(`Incident ID ${req.incident_id} does not exist.`);
    }

    await DispatchRepository.resolve({
      incidentId: req.incident_id,
      resolutionNotes: req.resolution_notes || 'Incident cleared and verified.',
    });

    await IncidentRepository.updateStatus(req.incident_id, 'RESOLVED');

    return {
      status: 'RESOLVED',
      incident_id: req.incident_id,
      notes: req.resolution_notes,
    };
  }
}
