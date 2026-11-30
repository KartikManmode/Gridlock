import { IncidentService } from '../services/incidentService.js';

export class IncidentController {
  static async reportIncident(req, res, next) {
    try {
      const userId = req.user ? req.user.sub : null;
      const incident = await IncidentService.reportViolation(req.body, userId);
      return res.status(201).json({
        status: 'REPORTED',
        message: 'Incident violation registered successfully',
        incident,
      });
    } catch (err) {
      return res.status(400).json({ detail: err.message });
    }
  }

  static async listIncidents(req, res, next) {
    try {
      const status = req.query.status_filter || null;
      const limit = req.query.limit || 50;
      const incidents = await IncidentService.getIncidents(status, limit);
      return res.json(incidents);
    } catch (err) {
      return res.status(500).json({ detail: err.message });
    }
  }
}
