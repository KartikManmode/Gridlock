import { KPICalculator } from './kpiCalculator.js';
import { HeatmapGenerator } from './heatmapGenerator.js';
import { HotspotAnalyzer } from './hotspotAnalyzer.js';
import { AnalyticsRepository } from '../repositories/analyticsRepository.js';
import { ForecastingService } from './forecastingService.js';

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
    const [health, modelInfo] = await Promise.all([
      AnalyticsRepository.checkHealth(),
      ForecastingService.getModelInfo(),
    ]);
    return {
      status: 'OPERATIONAL',
      postgres_connected: health.postgres_connected,
      mongo_connected: health.mongo_connected,
      uptime_seconds: Math.round(process.uptime()),
      model_source: modelInfo.model_source,
      model_version: modelInfo.model_version,
      labels: modelInfo.labels || [],
      ml_weights: modelInfo.blend_weights || {},
    };
  }
}
