import { IncidentRepository } from '../repositories/incidentRepository.js';
import { ZoneRepository } from '../repositories/zoneRepository.js';

export const SeverityLevel = {
  LOW: 'LOW',
  MEDIUM: 'MEDIUM',
  HIGH: 'HIGH',
};

export const IncidentStatus = {
  REPORTED: 'REPORTED',
  DISPATCHED: 'DISPATCHED',
  RESOLVED: 'RESOLVED',
  DISMISSED: 'DISMISSED',
};

export class IncidentService {
  static async reportViolation(req, reportedByUserId = null) {
    const zone = await ZoneRepository.findById(req.zone_id);
    if (!zone) {
      throw new Error(`Zone ID ${req.zone_id} not found.`);
    }

    const severity = req.severity || SeverityLevel.MEDIUM;
    const desc = req.description || '';

    const inserted = await IncidentRepository.create({
      zoneId: req.zone_id,
      reportedBy: reportedByUserId,
      violationType: req.violation_type,
      severity,
      description: desc,
    });

    return await IncidentRepository.findByIdWithZone(inserted.id);
  }

  static async getIncidents(status = null, limit = 50) {
    return await IncidentRepository.findAll({ status, limit });
  }

  static async getIncidentById(id) {
    return await IncidentRepository.findById(id);
  }
}
