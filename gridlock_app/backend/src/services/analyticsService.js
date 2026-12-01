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
      status: health.postgres_connected ? 'OPERATIONAL' : 'DEGRADED',
      postgres_connected: health.postgres_connected,
      mongo_connected: health.mongo_connected,
      uptime_seconds: Math.round(process.uptime()),
      model_source: modelInfo.model_source,
      model_version: modelInfo.model_version,
      loaded: Boolean(modelInfo.loaded),
      provisional: Boolean(modelInfo.provisional),
      synthetic_only: Boolean(modelInfo.synthetic_only),
      labels: modelInfo.labels || [],
      ml_weights: modelInfo.blend_weights || {},
      drift_status: modelInfo.drift_status || {},
      stale_pipeline_warning: Boolean(modelInfo.stale_pipeline_warning),
    };
  }

  static async getPipelineHealth() {
    const [health, modelInfo, dbCounts] = await Promise.all([
      AnalyticsRepository.checkHealth(),
      ForecastingService.getModelInfo(),
      AnalyticsRepository.getPipelineDbCounts().catch(() => null),
    ]);

    const steps = {
      database: {
        status: health.postgres_connected ? 'pass' : 'fail',
        postgres_connected: health.postgres_connected,
        mongo_connected: health.mongo_connected,
      },
      daily_ingestion: {
        status: dbCounts && dbCounts.readings_count > 0 ? 'pass' : 'fail',
        zones_count: dbCounts ? dbCounts.zones_count : 0,
        readings_count: dbCounts ? dbCounts.readings_count : 0,
        latest_actuals_date: dbCounts ? dbCounts.latest_actuals_date : null,
      },
      official_forecast: {
        status: dbCounts && dbCounts.official_forecasts_count > 0 ? 'pass' : 'fail',
        official_forecasts_count: dbCounts ? dbCounts.official_forecasts_count : 0,
        latest_forecast_date: dbCounts ? dbCounts.latest_forecast_date : null,
        latest_forecast_issued_at: dbCounts ? dbCounts.latest_forecast_issued_at : null,
      },
      daily_evaluation: {
        status: dbCounts && dbCounts.evaluations_count > 0 ? 'pass' : 'fail',
        evaluations_count: dbCounts ? dbCounts.evaluations_count : 0,
        latest_eval_date: dbCounts ? dbCounts.latest_eval_date : null,
      },
      ml_service: {
        status: modelInfo.loaded ? 'pass' : 'fail',
        model_source: modelInfo.model_source,
        model_version: modelInfo.model_version,
        provisional: Boolean(modelInfo.provisional),
        synthetic_only: Boolean(modelInfo.synthetic_only),
        drift_detected: Boolean(modelInfo.drift_status?.drift_detected),
      },
      daily_cadence: {
        status: modelInfo.loaded && !modelInfo.stale_pipeline_warning ? 'pass' : 'fail',
        last_daily_run_at: modelInfo.last_daily_run_at || null,
        last_weekly_run_at: modelInfo.last_weekly_run_at || null,
        last_promotion: modelInfo.last_promotion || null,
        stale_pipeline_warning: Boolean(modelInfo.stale_pipeline_warning),
        stale_pipeline_reason: modelInfo.stale_pipeline_reason || null,
      },
    };

    const allPassing = Object.values(steps).every((s) => s.status === 'pass');
    return {
      status: allPassing ? 'pass' : 'degraded',
      steps,
    };
  }
}
