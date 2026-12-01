import { ForecastingService } from '../services/forecastingService.js';

export class ForecastingController {
  static async getDayForecast(req, res) {
    try {
      const result = await ForecastingService.getStoredDayForecast({
        date: req.query.date || null,
        zone: req.query.zone || null,
      });
      return res.json(result);
    } catch (err) {
      return res.status(400).json({ detail: err.message });
    }
  }

  static async getDayEvaluation(req, res) {
    try {
      const result = await ForecastingService.getDayEvaluation({
        date: req.query.date || null,
        zone: req.query.zone || null,
      });
      return res.json(result);
    } catch (err) {
      return res.status(400).json({ detail: err.message });
    }
  }

  static async whatIfForecast(req, res) {
    try {
      const result = await ForecastingService.whatIfForecast(req.body || {});
      return res.json(result);
    } catch (err) {
      const isUnavailable =
        err.message.includes('ML service') ||
        err.message.includes('fetch failed') ||
        err.message.includes('ECONNREFUSED') ||
        err.message.includes('timeout');
      return res.status(isUnavailable ? 503 : 400).json({ detail: err.message });
    }
  }

  static async regenerateDayForecast(req, res) {
    try {
      const result = await ForecastingService.regenerateDayForecast(req.body || {});
      return res.json(result);
    } catch (err) {
      return res.status(400).json({ detail: err.message });
    }
  }

  static async getModelInfo(req, res) {
    try {
      const info = await ForecastingService.getModelInfo();
      return res.json(info);
    } catch (err) {
      return res.status(500).json({ detail: err.message });
    }
  }
}
