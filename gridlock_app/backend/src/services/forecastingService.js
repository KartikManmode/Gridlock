import { PredictionRepository } from '../repositories/predictionRepository.js';
import { FallbackMLEngine } from '../ml_engine/fallback/inference.js';
import { mlClient } from '../ml_client/mlClient.js';
import { LagExtractor } from './lagExtractor.js';
import { ZoneService } from './zoneService.js';
import { DataStreamEngine, toIstSlot } from './dataStreamEngine.js';

const SLOT_MS = 15 * 60 * 1000;
const CURVE_CACHE_TTL_MS = 60 * 1000;

export class ForecastingService {
  static curveCache = new Map(); // zoneId -> { expiresAt, data }

  static clearCurveCache() {
    this.curveCache.clear();
  }

  static resolveTargetAndHorizon(req, now = new Date()) {
    if (req.day !== undefined && req.target_ts === undefined && req.horizon_slots === undefined) {
      throw new Error('Day index forecasts are deprecated; provide target_ts or horizon_slots.');
    }

    const asOfDt = req.as_of_ts ? new Date(req.as_of_ts) : now;
    if (Number.isNaN(asOfDt.getTime())) {
      throw new Error(`Invalid as_of_ts '${req.as_of_ts}'.`);
    }

    let targetDt;
    let horizonSlots;

    if (req.target_ts) {
      targetDt = new Date(req.target_ts);
      if (Number.isNaN(targetDt.getTime())) {
        throw new Error(`Invalid target_ts '${req.target_ts}'.`);
      }
      horizonSlots = req.horizon_slots
        ? Number(req.horizon_slots)
        : Math.max(1, Math.min(96, Math.round((targetDt.getTime() - asOfDt.getTime()) / SLOT_MS)));
    } else if (req.horizon_slots !== undefined) {
      horizonSlots = Math.max(1, Math.min(96, Number(req.horizon_slots)));
      targetDt = new Date(asOfDt.getTime() + horizonSlots * SLOT_MS);
    } else {
      const timeWindow = Number(req.time_window_minutes || 15);
      horizonSlots = Math.max(1, Math.min(96, Math.round(timeWindow / 15)));
      targetDt = new Date(asOfDt.getTime() + horizonSlots * SLOT_MS);
    }

    return { asOfDt, targetDt, horizonSlots };
  }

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

  static async generateForecast(req, requestedByUserId = null, client = mlClient) {
    const zone = await ZoneService.getZoneById(req.zone_id);
    if (!zone) {
      throw new Error(`Zone ID ${req.zone_id} does not exist.`);
    }

    const { asOfDt, targetDt, horizonSlots } = this.resolveTargetAndHorizon(req);
    const targetIso = targetDt.toISOString();

    // 1. Extract timestamp-aligned lags (never maps lag_24h to rolling mean)
    const { mlPayload, fallbackVector } = await LagExtractor.extractFeaturesForForecast(
      req.zone_id,
      asOfDt,
      targetDt,
      req.weather_condition || req.weather || null,
      req.temperature !== undefined ? req.temperature : null
    );

    mlPayload.horizon_slots = horizonSlots;

    // 2. Call trained FastAPI ML service; loud fallback on error/circuit open
    let predictedVolume;
    let congestionIndex;
    let confidence;
    let p10 = null;
    let p90 = null;
    let expertBreakdown;
    let modelSource = 'trained';
    let modelVersion;
    let fallbackFeaturesUsed = [];

    try {
      const mlRes = await client.predict(mlPayload);
      predictedVolume = mlRes.predicted_demand;
      congestionIndex = mlRes.congestion_index;
      confidence = mlRes.model_confidence;
      p10 = mlRes.p10;
      p90 = mlRes.p90;
      expertBreakdown = mlRes.expert_breakdown;
      modelSource = mlRes.model_source || 'trained';
      modelVersion = mlRes.model_version;
      fallbackFeaturesUsed = mlRes.fallback_features_used || [];
    } catch (err) {
      console.warn(
        `[ForecastingService] FALLBACK_HEURISTIC invoked for zone ${req.zone_id} (${zone.geohash}): ${err.message}`
      );
      const fb = FallbackMLEngine.predict(fallbackVector);
      predictedVolume = fb.predictedVolume;
      congestionIndex = fb.congestionIndex;
      confidence = fb.confidence;
      expertBreakdown = fb.expertBreakdown;
      modelSource = 'fallback_heuristic';
      modelVersion = fb.modelVersion;
    }

    const { level, recommendation } = this.buildRecommendation(congestionIndex);

    // 3. Persist to PostgreSQL prediction_logs
    let insertedLog = null;
    try {
      insertedLog = await PredictionRepository.insertPostgresLog({
        zoneId: req.zone_id,
        requestedBy: requestedByUserId,
        targetTimestamp: targetDt,
        horizonSlots,
        predictedVolume,
        congestionIndex,
        confidence,
        modelSource,
        modelVersion,
      });
    } catch {
      // Non-fatal if DB schema hasn't been migrated yet or offline in unit test
    }

    // 4. Dual-persistence to MongoDB Atlas
    try {
      if (await PredictionRepository.isMongoConnected()) {
        await PredictionRepository.insertMongoDoc({
          zone_id: req.zone_id,
          geohash: zone.geohash,
          junction_name: zone.junction_name,
          target_timestamp: targetIso,
          horizon_slots: horizonSlots,
          predicted_volume: predictedVolume,
          congestion_index: congestionIndex,
          model_confidence: confidence,
          p10,
          p90,
          model_source: modelSource,
          model_version: modelVersion,
          congestion_level: level,
          recommendation,
          feature_vector: mlPayload,
          expert_breakdown: expertBreakdown,
          fallback_features_used: fallbackFeaturesUsed,
        });
      }
    } catch {
      // Optional logging failure should not block HTTP response
    }

    return {
      id: insertedLog ? insertedLog.id : null,
      zone_id: req.zone_id,
      geohash: zone.geohash,
      junction_name: zone.junction_name,
      as_of_ts: asOfDt.toISOString(),
      target_timestamp: targetIso,
      target_ts: targetIso,
      horizon_slots: horizonSlots,
      predicted_volume: predictedVolume,
      p10,
      p90,
      congestion_index: congestionIndex,
      model_confidence: confidence,
      model_source: modelSource,
      model_version: modelVersion,
      congestion_level: level,
      recommendation,
      expert_breakdown: expertBreakdown,
      fallback_features_used: fallbackFeaturesUsed,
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
      console.warn(`[ForecastingService] /model/info unavailable, reporting fallback: ${err.message}`);
      return {
        model_source: 'fallback_heuristic',
        model_version: FallbackMLEngine.VERSION,
        loaded: false,
        labels: ['fallback-only'],
        weeks_used: [],
        source_mix: {},
        active_experts: ['signal', 'spatial', 'shock', 'oracle'],
        blend_weights: {
          signal: FallbackMLEngine.W_SIGNAL,
          spatial: FallbackMLEngine.W_SPATIAL,
          shock: FallbackMLEngine.W_SHOCK,
          oracle: FallbackMLEngine.W_ORACLE,
        },
        post_processor_flags: {},
        metrics_summary: {},
        per_horizon_metrics: {},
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
    return {
      connected: true,
      zone_id: zoneId,
      count: series.length,
      series,
    };
  }

  /**
   * Generates a 24-hour (96-slot, sampled hourly for chart) rollout curve from
   * current live sensor lags via ML service `/rollout`, cached ~60s per zone.
   */
  static async getZone24hCurve(zoneId, client = mlClient) {
    const cached = this.curveCache.get(zoneId);
    if (cached && cached.expiresAt > Date.now()) {
      return cached.data;
    }

    const zone = await ZoneService.getZoneById(zoneId);
    if (!zone) {
      throw new Error(`Zone with ID ${zoneId} not found.`);
    }

    const now = new Date();
    const rolloutCtx = await LagExtractor.extractRolloutSeries(zoneId, now, 96);

    let modelSource = 'trained';
    let modelVersion = 'unknown';
    let rolloutPoints = null;

    try {
      const rollRes = await client.rollout({
        as_of_ts: rolloutCtx.asOfIso,
        horizon_slots: 96,
        zones: [
          {
            zone_id: zone.id,
            geohash: zone.geohash,
            lags_15m: rolloutCtx.lags15m,
            lag_24h_series: rolloutCtx.lag24hSeries,
            lag_7d_series: rolloutCtx.lag7dSeries,
            temperature: rolloutCtx.temperature,
            weather: rolloutCtx.weather,
          },
        ],
      });
      modelSource = rollRes.model_source || 'trained';
      modelVersion = rollRes.model_version;
      rolloutPoints = rollRes.results[0]?.points || [];
    } catch (err) {
      console.warn(
        `[ForecastingService] FALLBACK_HEURISTIC invoked for 24h curve zone ${zoneId}: ${err.message}`
      );
      modelSource = 'fallback_heuristic';
      modelVersion = FallbackMLEngine.VERSION;
    }

    const points = [];
    const baseMs = new Date(rolloutCtx.asOfIso).getTime();

    for (let h = 0; h < 24; h++) {
      const stepIdx = h * 4; // 1-hour spacing across the 96-slot rollout
      const targetDt = new Date(baseMs + (stepIdx + 1) * SLOT_MS);
      const ist = toIstSlot(targetDt);
      const timeStr = ist.hhmm;

      let observedDemand = rolloutCtx.observedSeries[stepIdx];
      if (observedDemand === null || observedDemand === undefined) {
        const simRec = DataStreamEngine.getTrainingReading(zone.geohash, ist.hour, ist.minute, ist.dow);
        observedDemand = simRec ? simRec.demand : 0.35;
      }

      let predictedDemand;
      let breakdown;
      let p10 = null;
      let p90 = null;

      if (rolloutPoints && rolloutPoints[stepIdx]) {
        const pt = rolloutPoints[stepIdx];
        predictedDemand = pt.predicted_demand;
        breakdown = pt.expert_breakdown;
        p10 = pt.p10;
        p90 = pt.p90;
      } else {
        const lag1 = rolloutCtx.lags15m[0] ?? observedDemand;
        const lag2 = rolloutCtx.lags15m[1] ?? lag1;
        const rolling =
          rolloutCtx.lags15m.length > 0
            ? rolloutCtx.lags15m.reduce((a, b) => a + b, 0) / rolloutCtx.lags15m.length
            : observedDemand;
        const fbRes = FallbackMLEngine.predict({
          zone_id: zone.id,
          geohash: zone.geohash,
          latitude: zone.latitude,
          longitude: zone.longitude,
          capacity: zone.capacity,
          zone_tier: zone.zone_tier || 'Core City',
          hour: ist.hour,
          minute: ist.minute,
          lag_15m_demand: lag1,
          lag_30m_demand: lag2,
          lag_24h_demand: observedDemand,
          rolling_mean_demand: rolling,
          weather_condition: rolloutCtx.weather,
          temperature: rolloutCtx.temperature,
          active_incidents: 0,
          is_artery: zone.capacity >= 2000,
        });
        predictedDemand = fbRes.predictedVolume;
        breakdown = fbRes.expertBreakdown;
      }

      points.push({
        time: timeStr,
        target_ts: targetDt.toISOString(),
        Observed: parseFloat((observedDemand * 100).toFixed(1)),
        Predicted: parseFloat((predictedDemand * 100).toFixed(1)),
        p10: p10 !== null ? parseFloat((p10 * 100).toFixed(1)) : null,
        p90: p90 !== null ? parseFloat((p90 * 100).toFixed(1)) : null,
        expert_breakdown: breakdown,
      });
    }

    const result = {
      zone_id: zoneId,
      junction_name: zone.junction_name,
      geohash: zone.geohash,
      model_source: modelSource,
      model_version: modelVersion,
      points,
    };

    this.curveCache.set(zoneId, { expiresAt: Date.now() + CURVE_CACHE_TTL_MS, data: result });
    return result;
  }
}
