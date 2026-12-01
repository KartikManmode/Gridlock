import { PredictionRepository } from '../repositories/predictionRepository.js';
import { BaselineFallback } from '../ml_engine/fallback/baselineFallback.js';
import { mlClient } from '../ml_client/mlClient.js';
import { DayHistoryExtractor } from './dayHistoryExtractor.js';
import { ZoneService } from './zoneService.js';
import { addDaysIstDateStr, toIstSlot } from '../utils/istTime.js';

export class ForecastingService {
  static buildRecommendation(congestionIndex) {
    if (congestionIndex >= 75.0) {
      return {
        level: 'SEVERE',
        recommendation: 'CRITICAL: Reroute traffic via outer ring road; dispatch rapid enforcement.',
      };
    }
    if (congestionIndex >= 50.0) {
      return {
        level: 'HIGH',
        recommendation: 'ADVISORY: Extend green light timing on primary artery by 20%.',
      };
    }
    if (congestionIndex >= 25.0) {
      return {
        level: 'MEDIUM',
        recommendation: 'MODERATE: Normal commuter flow expected; monitor choke points.',
      };
    }
    return {
      level: 'LOW',
      recommendation: 'CLEAR: Optimal free-flow traffic condition.',
    };
  }

  /**
   * Day-ahead fallback helper using same-slot-last-week (BaselineFallback)
   * until Phase 3 wires stored daily_forecasts + POST /forecast/day.
   */
  static async generateForecast(req, requestedByUserId = null) {
    const zone = await ZoneService.getZoneById(req.zone_id);
    if (!zone) {
      throw new Error(`Zone ID ${req.zone_id} does not exist.`);
    }

    const todayIst = toIstSlot(new Date()).dateStr;
    const targetDate = req.target_date || addDaysIstDateStr(todayIst, 1);
    const slot = Number.isInteger(req.slot) ? req.slot : 36;
    const history = await DayHistoryExtractor.extractForTargetDay(targetDate, req.zone_id);
    const zHist = history.zones[0] || { day_d_values: [], day_d_minus_6_values: [] };

    console.warn(
      `[ForecastingService] FALLBACK_BASELINE invoked for zone ${req.zone_id} (${zone.geohash}) on ${targetDate}.`
    );
    const fb = BaselineFallback.predictSlot({
      lag7d: zHist.day_d_minus_6_values[slot] ?? null,
      lag24h: zHist.day_d_values[slot] ?? null,
    });
    const congestionIndex = parseFloat((fb.predicted * 100).toFixed(2));
    const { level, recommendation } = this.buildRecommendation(congestionIndex);

    return {
      zone_id: req.zone_id,
      geohash: zone.geohash,
      junction_name: zone.junction_name,
      target_date: targetDate,
      slot,
      predicted_volume: fb.predicted,
      p10: fb.p10,
      p90: fb.p90,
      congestion_index: congestionIndex,
      model_confidence: fb.model_confidence,
      model_source: fb.model_source,
      model_version: fb.model_version,
      congestion_level: level,
      recommendation,
    };
  }

  static async getModelInfo(client = mlClient) {
    try {
      const info = await client.getModelInfo();
      return {
        model_source: 'trained',
        ...info,
      };
    } catch (err) {
      console.warn(`[ForecastingService] /model/info unavailable, reporting baseline fallback: ${err.message}`);
      return {
        model_source: BaselineFallback.SOURCE,
        model_version: BaselineFallback.VERSION,
        loaded: false,
        labels: ['fallback-baseline'],
        weeks_used: [],
        source_mix: {},
        active_experts: [],
        blend_weights: {},
        post_processor_flags: {},
        metrics_summary: {},
        drift_status: { drift_detected: false, consecutive_drift_days: 0 },
        error: err.message,
      };
    }
  }

  static async getRecentPredictions(limit = 50) {
    return await PredictionRepository.findRecentPostgresLogs(limit);
  }

  static async getAtlasRollouts(targetTimestamp = null) {
    const isConnected = await PredictionRepository.isMongoConnected();
    if (!isConnected) {
      return { connected: false, count: 0, rollouts: [] };
    }
    const data = targetTimestamp
      ? await PredictionRepository.findMongoSlot(targetTimestamp)
      : await PredictionRepository.findRecentMongoDocs(50);
    return { connected: true, count: data.length, rollouts: data };
  }

  static async getAtlasSeries(zoneId, limit = 96) {
    const isConnected = await PredictionRepository.isMongoConnected();
    if (!isConnected) {
      return { connected: false, series: [] };
    }
    const series = await PredictionRepository.findMongoSeries(zoneId, limit);
    return { connected: true, zone_id: zoneId, count: series.length, series };
  }

  static async getZone24hCurve(zoneId) {
    const zone = await ZoneService.getZoneById(zoneId);
    if (!zone) {
      throw new Error(`Zone with ID ${zoneId} not found.`);
    }
    const todayIst = toIstSlot(new Date()).dateStr;
    const targetDate = addDaysIstDateStr(todayIst, 1);
    const history = await DayHistoryExtractor.extractForTargetDay(targetDate, zoneId);
    const zHist = history.zones[0] || { day_d_values: [], day_d_minus_6_values: [] };

    const points = [];
    for (let h = 0; h < 24; h++) {
      const slot = h * 4;
      const obs = zHist.day_d_values[slot] ?? 0.35;
      const fb = BaselineFallback.predictSlot({
        lag7d: zHist.day_d_minus_6_values[slot] ?? null,
        lag24h: zHist.day_d_values[slot] ?? null,
      });
      points.push({
        time: `${String(h).padStart(2, '0')}:00`,
        Observed: parseFloat((obs * 100).toFixed(1)),
        Predicted: parseFloat((fb.predicted * 100).toFixed(1)),
        p10: parseFloat((fb.p10 * 100).toFixed(1)),
        p90: parseFloat((fb.p90 * 100).toFixed(1)),
      });
    }

    return {
      zone_id: zoneId,
      junction_name: zone.junction_name,
      geohash: zone.geohash,
      target_date: targetDate,
      model_source: BaselineFallback.SOURCE,
      model_version: BaselineFallback.VERSION,
      points,
    };
  }
}
