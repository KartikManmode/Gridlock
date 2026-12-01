import { AnalyticsService } from '../services/analyticsService.js';

export class AnalyticsController {
  static async getDashboard(req, res, next) {
    try {
      const summary = await AnalyticsService.getDashboardSummary();
      return res.json(summary);
    } catch (err) {
      return res.status(500).json({ detail: err.message });
    }
  }

  static async getHealth(req, res, next) {
    try {
      const health = await AnalyticsService.getSystemHealth();
      return res.json(health);
    } catch (err) {
      return res.status(500).json({ detail: err.message });
    }
  }

  static async getPipelineHealth(req, res) {
    try {
      const pipeline = await AnalyticsService.getPipelineHealth();
      return res.json(pipeline);
    } catch (err) {
      return res.status(500).json({ detail: err.message });
    }
  }
}
