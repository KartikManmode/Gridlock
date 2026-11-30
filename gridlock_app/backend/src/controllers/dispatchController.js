import { DispatchService } from '../services/dispatchService.js';

export class DispatchController {
  static async dispatchOfficer(req, res, next) {
    try {
      const dispatch = await DispatchService.dispatchUnit(req.body);
      return res.status(201).json({
        status: 'DISPATCHED',
        message: `Officer ${req.body.officer_badge_number} dispatched to incident ${req.body.incident_id}`,
        dispatch,
      });
    } catch (err) {
      return res.status(400).json({ detail: err.message });
    }
  }

  static async resolveIncident(req, res, next) {
    try {
      const result = await DispatchService.resolveIncident(req.body);
      return res.json({
        status: 'RESOLVED',
        message: `Incident ${req.body.incident_id} successfully resolved.`,
        incident_id: req.body.incident_id,
      });
    } catch (err) {
      return res.status(400).json({ detail: err.message });
    }
  }
}
