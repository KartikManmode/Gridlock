import { ForecastingService } from '../services/forecastingService.js';

export class ForecastingController {
  static async createForecast(req, res, next) {
    try {
      const userId = req.user ? req.user.sub : null;
      const forecast = await ForecastingService.generateForecast(req.body, userId);
      return res.json(forecast);
    } catch (err) {
      return res.status(400).json({ detail: err.message });
    }
  }

  static async getModelInfo(req, res, next) {
    try {
      const info = await ForecastingService.getModelInfo();
      return res.json(info);
    } catch (err) {
      return res.status(500).json({ detail: err.message });
    }
  }

  static async getForecastLogs(req, res, next) {
    try {
      const limit = req.query.limit || 50;
      const logs = await ForecastingService.getRecentPredictions(limit);
      return res.json(logs);
    } catch (err) {
      return res.status(500).json({ detail: err.message });
    }
  }

  static async getAtlasRollouts(req, res, next) {
    try {
      const targetTimestamp = req.query.target_timestamp;
      const result = await ForecastingService.getAtlasRollouts(targetTimestamp);
      return res.json(result);
    } catch (err) {
      return res.status(500).json({ detail: err.message });
    }
  }

  static async getAtlasSeries(req, res, next) {
    try {
      const zoneId = parseInt(req.params.zone_id, 10);
      const limit = req.query.limit || 96;
      const result = await ForecastingService.getAtlasSeries(zoneId, limit);
      return res.json(result);
    } catch (err) {
      return res.status(500).json({ detail: err.message });
    }
  }

  static async getZone24hCurve(req, res, next) {
    try {
      const zoneId = parseInt(req.params.zone_id, 10);
      const curve = await ForecastingService.getZone24hCurve(zoneId);
      return res.json(curve);
    } catch (err) {
      return res.status(500).json({ detail: err.message });
    }
  }
}
