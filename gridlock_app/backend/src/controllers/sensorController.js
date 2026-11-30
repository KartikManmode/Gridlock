import { SensorService } from '../services/sensorService.js';

export class SensorController {
  static async streamReading(req, res, next) {
    try {
      const inserted = await SensorService.ingestReading(req.body);
      return res.status(201).json({
        status: 'SUCCESS',
        message: 'Sensor reading recorded',
        record: inserted,
      });
    } catch (err) {
      return res.status(400).json({ detail: err.message });
    }
  }

  static async getReadings(req, res, next) {
    try {
      const zoneId = parseInt(req.params.zone_id, 10);
      const limit = req.query.limit || 20;
      const readings = await SensorService.getRecentReadings(zoneId, limit);
      return res.json(readings);
    } catch (err) {
      return res.status(500).json({ detail: err.message });
    }
  }
}
