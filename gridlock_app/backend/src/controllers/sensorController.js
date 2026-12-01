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

  static async ingestReadings(req, res, next) {
    try {
      const rows = Array.isArray(req.body) ? req.body : req.body?.readings;
      if (!Array.isArray(rows) || rows.length === 0) {
        return res.status(400).json({
          detail: 'Request body must be a non-empty array or { readings: [...] }.',
        });
      }

      const result = await SensorService.ingestReadingsBatch(rows);
      if (result.accepted_count === 0 && result.rejected_count > 0) {
        return res.status(400).json({
          status: 'REJECTED',
          ...result,
        });
      }

      const statusCode = result.rejected_count > 0 ? 207 : 201;
      return res.status(statusCode).json({
        status: result.rejected_count > 0 ? 'PARTIAL_SUCCESS' : 'SUCCESS',
        ...result,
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
