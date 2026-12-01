import assert from 'assert';
import http from 'http';
import { app } from '../src/app.js';
import { MLClient } from '../src/ml_client/mlClient.js';
import { ForecastingService } from '../src/services/forecastingService.js';
import { LagExtractor } from '../src/services/lagExtractor.js';
import { ZoneService } from '../src/services/zoneService.js';
import { SensorRepository } from '../src/repositories/sensorRepository.js';
import { IncidentRepository } from '../src/repositories/incidentRepository.js';
import { PredictionRepository } from '../src/repositories/predictionRepository.js';
import { ZoneRepository } from '../src/repositories/zoneRepository.js';
import { config } from '../src/config/env.js';

async function runTests() {
  console.log('Running Phase 4/6 Node MLClient, LagExtractor & Fallback Tests...');

  // Save originals to restore cleanly
  const origGetZoneById = ZoneService.getZoneById;
  const origGetZoneMeta = ZoneService.getZoneMetadata;
  const origFindRecentBefore = SensorRepository.findRecentBefore;
  const origFindClosest = SensorRepository.findClosestAtTimestamp;
  const origFindWindow = SensorRepository.findWindowByZone;
  const origFindIncidents = IncidentRepository.findActiveByZone;
  const origInsertPg = PredictionRepository.insertPostgresLog;
  const origIsMongo = PredictionRepository.isMongoConnected;
  const origFindAllZones = ZoneRepository.findAll;
  const origUpsertBatch = SensorRepository.upsertBatchReadings;
  const origUpdateCong = ZoneRepository.updateCongestionLevel;
  const origSensorKey = config.SENSOR_API_KEY;

  const sampleZone = {
    id: 1,
    geohash: 'qp02zt',
    junction_name: 'Silk Board Chokepoint',
    latitude: 12.9177,
    longitude: 77.6238,
    capacity: 3500,
    zone_tier: 'Core City',
  };

  let capturedLag24hIso = null;
  let capturedLag7dIso = null;

  ZoneService.getZoneById = async () => sampleZone;
  ZoneService.getZoneMetadata = async () => sampleZone;
  SensorRepository.findRecentBefore = async () => [
    { vehicle_count: 1750, weather_condition: 'Sunny', temperature: 25.0, recorded_at: '2026-12-01T03:30:00Z' },
    { vehicle_count: 1400, weather_condition: 'Sunny', temperature: 24.8, recorded_at: '2026-12-01T03:15:00Z' },
    { vehicle_count: 1050, weather_condition: 'Sunny', temperature: 24.5, recorded_at: '2026-12-01T03:00:00Z' },
    { vehicle_count: 700, weather_condition: 'Sunny', temperature: 24.2, recorded_at: '2026-12-01T02:45:00Z' },
  ];
  SensorRepository.findClosestAtTimestamp = async (_zoneId, iso) => {
    if (!capturedLag24hIso) {
      capturedLag24hIso = iso;
      return { vehicle_count: 2100 }; // 0.60
    }
    capturedLag7dIso = iso;
    return { vehicle_count: 2450 }; // 0.70
  };
  SensorRepository.findWindowByZone = async () => [];
  IncidentRepository.findActiveByZone = async () => [];
  PredictionRepository.insertPostgresLog = async (row) => ({ id: 42, ...row });
  PredictionRepository.isMongoConnected = async () => false;

  try {
    // 1. Verify LagExtractor queries by exact timestamps (target - 24h, target - 7d), NOT rolling mean
    const asOf = new Date('2026-12-01T09:00:00+05:30');
    const target = new Date('2026-12-01T09:15:00+05:30');
    const extracted = await LagExtractor.extractFeaturesForForecast(1, asOf, target);
    assert.strictEqual(extracted.mlPayload.lag_24h, 0.6);
    assert.strictEqual(extracted.mlPayload.lag_7d, 0.7);
    assert.strictEqual(capturedLag24hIso, '2026-11-30T03:45:00.000Z');
    assert.strictEqual(capturedLag7dIso, '2026-11-24T03:45:00.000Z');
    console.log('✓ LagExtractor queries lag_24h and lag_7d by exact timestamp.');

    // 2. Mock ML service UP -> model_source === 'trained'
    const upClient = new MLClient({
      baseUrl: 'http://mock-ml:8001',
      internalKey: 'k',
      fetchImpl: async () => ({
        ok: true,
        status: 200,
        json: async () => ({
          zone_id: 1,
          geohash: 'qp02zt',
          as_of_ts: asOf.toISOString(),
          target_ts: target.toISOString(),
          horizon_slots: 1,
          predicted_demand: 0.62,
          p10: 0.59,
          p90: 0.65,
          model_confidence: 0.94,
          congestion_index: 62.0,
          model_version: 'model_2026-W48',
          model_source: 'trained',
          expert_breakdown: { spatial: 0.61, shock: 0.63 },
          fallback_features_used: [],
        }),
      }),
    });

    const trainedRes = await ForecastingService.generateForecast(
      { zone_id: 1, as_of_ts: asOf.toISOString(), target_ts: target.toISOString() },
      null,
      upClient
    );
    assert.strictEqual(trainedRes.model_source, 'trained');
    assert.strictEqual(trainedRes.model_version, 'model_2026-W48');
    assert.strictEqual(trainedRes.predicted_volume, 0.62);
    console.log('✓ ForecastingService returns model_source="trained" when ML service is up.');

    // 3. Mock ML service DOWN (verifies 1 retry + circuit breaker + loud fallback)
    let callCount = 0;
    const downClient = new MLClient({
      baseUrl: 'http://mock-ml:8001',
      internalKey: 'k',
      fetchImpl: async () => {
        callCount += 1;
        throw new Error('ECONNREFUSED');
      },
    });

    const fbRes1 = await ForecastingService.generateForecast(
      { zone_id: 1, horizon_slots: 1 },
      null,
      downClient
    );
    assert.strictEqual(callCount, 2, 'Expected 1 initial call + 1 retry');
    assert.strictEqual(fbRes1.model_source, 'fallback_heuristic');
    assert.strictEqual(fbRes1.model_version, 'fallback_heuristic_v1');
    assert(fbRes1.predicted_volume >= 0.02 && fbRes1.predicted_volume <= 1.0);

    // Trip circuit breaker after 3 failed calls
    await ForecastingService.generateForecast({ zone_id: 1, horizon_slots: 1 }, null, downClient);
    await ForecastingService.generateForecast({ zone_id: 1, horizon_slots: 1 }, null, downClient);
    assert.strictEqual(downClient.isCircuitOpen(), true, 'Circuit breaker should open after 3 failures');
    const callsBeforeOpen = callCount;
    const fbOpen = await ForecastingService.generateForecast({ zone_id: 1, horizon_slots: 1 }, null, downClient);
    assert.strictEqual(callCount, callsBeforeOpen, 'Open circuit must skip network call');
    assert.strictEqual(fbOpen.model_source, 'fallback_heuristic');
    console.log('✓ MLClient retry, circuit breaker, and loud fallback verified.');

    // 4. Reject deprecated day index forecasts
    await assert.rejects(
      () => ForecastingService.generateForecast({ zone_id: 1, day: 49 }, null, upClient),
      /deprecated/
    );
    console.log('✓ Deprecated day-index forecast rejected.');

    // 5. Verify POST /api/sensors/readings auth + batch validation over HTTP
    config.SENSOR_API_KEY = 'sensor-secret-test';
    ZoneRepository.findAll = async () => [sampleZone];
    SensorRepository.upsertBatchReadings = async (recs) => recs;
    ZoneRepository.updateCongestionLevel = async () => {};

    const srv = http.createServer(app);
    await new Promise((resolve) => srv.listen(0, '127.0.0.1', resolve));
    const urlBase = `http://127.0.0.1:${srv.address().port}`;
    try {
      const unauth = await fetch(`${urlBase}/api/sensors/readings`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify([]),
      });
      assert.strictEqual(unauth.status, 401);

      const batchRes = await fetch(`${urlBase}/api/sensors/readings`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Sensor-Key': 'sensor-secret-test',
        },
        body: JSON.stringify({
          readings: [
            { geohash: 'qp02zt', ts: '2026-12-01T09:00:00+05:30', vehicle_count: 1750, temperature: 25.0, weather: 'Sunny' },
            { geohash: 'badgh1', ts: '2026-12-01T09:00:00+05:30', vehicle_count: 100 },
          ],
        }),
      });
      assert.strictEqual(batchRes.status, 207);
      const batchJson = await batchRes.json();
      assert.strictEqual(batchJson.accepted_count, 1);
      assert.strictEqual(batchJson.rejected_count, 1);
      console.log('✓ POST /api/sensors/readings key auth & partial quarantine verified.');
    } finally {
      srv.close();
    }

    console.log('ALL PHASE 4/6 NODE TESTS PASSED!');
  } finally {
    ZoneService.getZoneById = origGetZoneById;
    ZoneService.getZoneMetadata = origGetZoneMeta;
    SensorRepository.findRecentBefore = origFindRecentBefore;
    SensorRepository.findClosestAtTimestamp = origFindClosest;
    SensorRepository.findWindowByZone = origFindWindow;
    IncidentRepository.findActiveByZone = origFindIncidents;
    PredictionRepository.insertPostgresLog = origInsertPg;
    PredictionRepository.isMongoConnected = origIsMongo;
    ZoneRepository.findAll = origFindAllZones;
    SensorRepository.upsertBatchReadings = origUpsertBatch;
    ZoneRepository.updateCongestionLevel = origUpdateCong;
    config.SENSOR_API_KEY = origSensorKey;
  }
}

runTests().catch((err) => {
  console.error('❌ Test failed:', err);
  process.exit(1);
});
