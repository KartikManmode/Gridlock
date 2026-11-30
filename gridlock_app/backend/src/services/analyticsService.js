import { KPICalculator } from './kpiCalculator.js';
import { HeatmapGenerator } from './heatmapGenerator.js';
import { HotspotAnalyzer } from './hotspotAnalyzer.js';
import { AnalyticsRepository } from '../repositories/analyticsRepository.js';

export class AnalyticsService {
  static async getDashboardSummary() {
    const [kpis, heatmap, active_hotspots] = await Promise.all([
      KPICalculator.calculateSummaryKPIs(),
      HeatmapGenerator.generateHeatmapPoints(),
      HotspotAnalyzer.getActiveHotspots(),
    ]);

    return {
      kpis,
      heatmap,
      active_hotspots,
    };
  }

  static async getSystemHealth() {
    const health = await AnalyticsRepository.checkHealth();
    return {
      status: 'OPERATIONAL',
      postgres_connected: health.postgres_connected,
      mongo_connected: health.mongo_connected,
      uptime_seconds: Math.round(process.uptime()),
      ml_weights: {
        signal: 0.35,
        spatial: 0.25,
        shock: 0.20,
        oracle: 0.20,
      },
    };
  }
}
