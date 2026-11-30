import { ZoneService } from '../services/zoneService.js';

export class ZoneController {
  static async listZones(req, res, next) {
    try {
      const zones = await ZoneService.getAllZones();
      return res.json(zones);
    } catch (err) {
      return res.status(500).json({ detail: err.message });
    }
  }

  static async getZoneById(req, res, next) {
    try {
      const zone = await ZoneService.getZoneById(parseInt(req.params.zone_id, 10));
      if (!zone) {
        return res.status(404).json({ detail: 'Zone not found.' });
      }
      return res.json(zone);
    } catch (err) {
      return res.status(500).json({ detail: err.message });
    }
  }

  static async createZone(req, res, next) {
    try {
      const zone = await ZoneService.createZone(req.body);
      return res.status(201).json(zone);
    } catch (err) {
      return res.status(400).json({ detail: err.message });
    }
  }
}
