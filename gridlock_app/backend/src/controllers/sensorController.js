import { SensorService, parseDailyCsv } from '../services/sensorService.js';

export class SensorController {
  static async ingestDailyBatch(req, res, next) {
    try {
      let rows;
      let expectedDate = null;

      if (typeof req.body === 'string') {
        rows = parseDailyCsv(req.body);
      } else if (Array.isArray(req.body)) {
        rows = req.body;
      } else if (req.body && typeof req.body.csv === 'string') {
        rows = parseDailyCsv(req.body.csv);
        expectedDate = req.body.date || null;
      } else if (req.body && Array.isArray(req.body.readings)) {
        rows = req.body.readings;
        expectedDate = req.body.date || null;
      } else {
        return res.status(400).json({
          detail: 'Provide { date?, readings: [...] }, an array of readings, { csv: "..." }, or text/csv body.',
        });
      }

      if (!Array.isArray(rows) || rows.length === 0) {
        return res.status(400).json({ detail: 'Daily batch contains no readings.' });
      }

      const result = await SensorService.ingestDailyBatch(rows, { expectedDate });
      if (result.accepted_count === 0 && result.rejected_count > 0) {
        return res.status(400).json({ status: 'REJECTED', ...result });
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

  static async ingestDailyCsv(req, res, next) {
    try {
      const csvText = typeof req.body === 'string' ? req.body : req.body?.csv;
      const expectedDate = typeof req.body === 'object' ? req.body?.date || null : null;
      const rows = parseDailyCsv(csvText);
      const result = await SensorService.ingestDailyBatch(rows, { expectedDate });
      if (result.accepted_count === 0 && result.rejected_count > 0) {
        return res.status(400).json({ status: 'REJECTED', ...result });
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
