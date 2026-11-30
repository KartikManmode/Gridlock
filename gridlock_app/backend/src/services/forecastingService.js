import { PredictionRepository } from '../repositories/predictionRepository.js';
import { MLEngine } from '../ml_engine/inference.js';
import { LagExtractor } from './lagExtractor.js';
import { ZoneService } from './zoneService.js';

export class ForecastingService {
  static async generateForecast(req, requestedByUserId = null) {
    const zone = await ZoneService.getZoneById(req.zone_id);
    if (!zone) {
      throw new Error(`Zone ID ${req.zone_id} does not exist.`);
    }

    const timeWindow = req.time_window_minutes || 15;
    const now = new Date();
    const targetDt = new Date(now.getTime() + timeWindow * 60000);
    const targetStr = targetDt.toISOString().replace('T', ' ').substring(0, 19);

    // 1. Build Lag Feature Vector
    const featureVector = await LagExtractor.buildFeatureVector(
      req.zone_id,
      targetDt,
      req.weather_condition || 'CLEAR',
      req.temperature || 28.0
    );

    // 2. ML Engine Inference
    const { predictedVolume, congestionIndex, confidence, expertBreakdown } =
      MLEngine.predict(featureVector);

    // 3. Recommendation & Level
    let level = 'LOW';
    let recommendation = 'CLEAR: Optimal free-flow traffic condition.';
    if (congestionIndex >= 75.0) {
      level = 'SEVERE';
      recommendation = 'CRITICAL: Reroute traffic via outer ring road; dispatch rapid enforcement.';
    } else if (congestionIndex >= 50.0) {
      level = 'HIGH';
      recommendation = 'ADVISORY: Extend green light timing on primary artery by 20%.';
    } else if (congestionIndex >= 25.0) {
      level = 'MEDIUM';
      recommendation = 'MODERATE: Normal commuter flow expected; monitor choke points.';
    }

    // 4. Insert forecast record into D3 (prediction_logs in PostgreSQL) via Repository
    const insertedLog = await PredictionRepository.insertPostgresLog({
      zoneId: req.zone_id,
      requestedBy: requestedByUserId,
      targetTimestamp: targetDt,
      predictedVolume,
      congestionIndex,
      confidence,
    });

    // 5. Dual-persistence: Write high-resolution forecast document to MongoDB Atlas via Repository
    try {
      if (await PredictionRepository.isMongoConnected()) {
        await PredictionRepository.insertMongoDoc({
          zone_id: req.zone_id,
          geohash: zone.geohash,
          junction_name: zone.junction_name,
          target_timestamp: targetStr,
          predicted_volume: predictedVolume,
          congestion_index: congestionIndex,
          model_confidence: confidence,
          congestion_level: level,
          recommendation,
          feature_vector: featureVector,
          expert_breakdown: expertBreakdown,
        });
      }
    } catch {
      // Optional logging failure should not block HTTP response
    }

    return {
      id: insertedLog ? insertedLog.id : null,
      zone_id: req.zone_id,
      junction_name: zone.junction_name,
      target_timestamp: targetStr,
      predicted_volume: predictedVolume,
      congestion_index: congestionIndex,
      model_confidence: confidence,
      congestion_level: level,
      recommendation,
    };
  }

  static async getRecentPredictions(limit = 50) {
    return await PredictionRepository.findRecentPostgresLogs(limit);
  }

  static async getAtlasRollouts(targetTimestamp = null) {
    const isConnected = await PredictionRepository.isMongoConnected();
    if (!isConnected) {
      return { connected: false, count: 0, rollouts: [] };
    }

    let data;
    if (targetTimestamp) {
      data = await PredictionRepository.findMongoSlot(targetTimestamp);
    } else {
      data = await PredictionRepository.findRecentMongoDocs(50);
    }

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
}
