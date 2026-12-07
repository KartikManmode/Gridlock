import assert from 'assert';
import http from 'http';
import { app } from '../src/app.js';
import { MLClient, normalizeBaseUrl } from '../src/ml_client/mlClient.js';
import { ForecastingService } from '../src/services/forecastingService.js';
import { DayHistoryExtractor } from '../src/services/dayHistoryExtractor.js';
import { ZoneService } from '../src/services/zoneService.js';
import { AuthService } from '../src/services/authService.js';
import { PredictionRepository } from '../src/repositories/predictionRepository.js';
import { ZoneRepository } from '../src/repositories/zoneRepository.js';
import { SensorRepository } from '../src/repositories/sensorRepository.js';
import { config } from '../src/config/env.js';

async function runTests() {
  console.log('Running v3 Day-Ahead Node MLClient, Stored Forecast & RBAC Tests...');

  const origExtract = DayHistoryExtractor.extractForTargetDay;
  const origGetZones = ZoneService.getAllZones;
  const origFindStored = PredictionRepository.findStoredDayForecasts;
  const origLatestActuals = PredictionRepository.getLatestActualsDateIst;
  const origInsertDaily = PredictionRepository.insertDailyForecasts;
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

  try {
    ZoneService.getAllZones = async () => [sampleZone];
    DayHistoryExtractor.extractForTargetDay = async (targetDate) => ({
      target_date: targetDate,
      day_d: '2026-11-30',
      day_d_minus_6: '2026-11-24',
      stale_input: false,
      zones: [
        {
          zone_id: 1,
          geohash: 'qp02zt',
          junction_name: 'Silk Board Chokepoint',
          capacity: 3500,
          day_d_values: Array(96).fill(0.42),
          day_d_minus_6_values: Array(96).fill(0.51),
        },
      ],
    });

    // 1. Stored GET /api/forecast/day reads Postgres ONLY (never calls ML service)
    PredictionRepository.findStoredDayForecasts = async (targetDate) => [
      {
        id: 1,
        target_date: targetDate,
        issued_at: '2026-11-30T19:00:00Z',
        model_version: 'model_2026-W48',
        model_source: 'trained',
        zone_id: 1,
        geohash: 'qp02zt',
        junction_name: 'Silk Board Chokepoint',
        latitude: 12.9177,
        longitude: 77.6238,
        capacity: 3500,
        zone_tier: 'Core City',
        slot: 36,
        predicted: '0.6200',
        p10: '0.5800',
        p90: '0.6600',
        model_confidence: '0.9200',
        is_official: true,
        stale_input: false,
        input_quality: 'ok',
        fallback_features_used: [],
      },
    ];
    PredictionRepository.getLatestActualsDateIst = async () => '2026-11-30';

    const stored = await ForecastingService.getStoredDayForecast({ date: '2026-12-01' });
    assert.strictEqual(stored.found, true);
    assert.strictEqual(stored.is_official, true);
    assert.strictEqual(stored.model_source, 'trained');
    assert.strictEqual(stored.forecasts[0].predicted, 0.62);
    console.log('✓ getStoredDayForecast reads stored daily_forecasts without invoking ML service.');

    // 2. whatIfForecast calls MLClient.forecastDay and does NOT store to Postgres
    let storedCalled = false;
    PredictionRepository.insertDailyForecasts = async () => {
      storedCalled = true;
      return [];
    };

    const upClient = new MLClient({
      baseUrl: 'http://mock-ml:8001',
      internalKey: 'k',
      fetchImpl: async (url) => {
        assert(url.endsWith('/forecast/day'));
        return {
          ok: true,
          status: 200,
          json: async () => ({
            target_date: '2026-12-01',
            model_version: 'model_2026-W48',
            model_source: 'trained',
            issued_at: '2026-11-30T20:00:00+05:30',
            fallback_features_used: [],
            results: [
              {
                zone_id: 1,
                geohash: 'qp02zt',
                fallback_features_used: [],
                points: Array.from({ length: 96 }, (_, slot) => ({
                  slot,
                  target_ts: `2026-12-01T00:00:00+05:30`,
                  predicted: 0.58,
                  p10: 0.54,
                  p90: 0.62,
                  model_confidence: 0.92,
                  congestion_index: 58.0,
                  expert_breakdown: { oracle: 0.58 },
                  fallback_features_used: [],
                })),
              },
            ],
          }),
        };
      },
    });

    const wiRes = await ForecastingService.whatIfForecast(
      { date: '2026-12-01', zone: 1, weather: 'Rain', temperature: 22.0 },
      upClient
    );
    assert.strictEqual(wiRes.what_if, true);
    assert.strictEqual(wiRes.stored, false);
    assert.strictEqual(wiRes.count, 96);
    assert.strictEqual(storedCalled, false);
    console.log('✓ whatIfForecast calls ML service live and skips Postgres storage.');

    // 3. regenerateDayForecast when ML down -> retry + circuit breaker + fallback_baseline + is_official=false
    let insertedOfficialFlags = [];
    PredictionRepository.insertDailyForecasts = async (rows, { isOfficial }) => {
      insertedOfficialFlags.push({ count: rows.length, isOfficial });
      return rows;
    };

    let callCount = 0;
    const downClient = new MLClient({
      baseUrl: 'http://mock-ml:8001',
      internalKey: 'k',
      fetchImpl: async () => {
        callCount += 1;
        throw new Error('ECONNREFUSED');
      },
    });

    const regenFb = await ForecastingService.regenerateDayForecast({ date: '2026-12-01', zone: 1 }, downClient);
    assert.strictEqual(callCount, 2);
    assert.strictEqual(regenFb.is_official, false);
    assert.strictEqual(regenFb.model_source, 'fallback_baseline');
    assert.strictEqual(insertedOfficialFlags[0].isOfficial, false);
    assert.strictEqual(insertedOfficialFlags[0].count, 96);

    await ForecastingService.regenerateDayForecast({ date: '2026-12-01', zone: 1 }, downClient);
    await ForecastingService.regenerateDayForecast({ date: '2026-12-01', zone: 1 }, downClient);
    assert.strictEqual(downClient.isCircuitOpen(), true);
    console.log('✓ MLClient retry, circuit breaker, non-official storage, and fallback_baseline verified.');

    // 4. HTTP RBAC enforcement checks (regenerate + dispatch + zones must reject unauth / citizen)
    config.SENSOR_API_KEY = 'sensor-secret-test';
    ZoneRepository.findAll = async () => [sampleZone];
    SensorRepository.upsertBatchReadings = async (recs) => recs;
    ZoneRepository.updateCongestionLevel = async () => {};

    const srv = http.createServer(app);
    await new Promise((resolve) => srv.listen(0, '127.0.0.1', resolve));
    const urlBase = `http://127.0.0.1:${srv.address().port}`;
    try {
      const citizenToken = AuthService.generateToken(10, 'citizen', 'cit@gridlock.city');

      const unauthRegen = await fetch(`${urlBase}/api/forecast/day/regenerate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ date: '2026-12-01' }),
      });
      assert.strictEqual(unauthRegen.status, 401);

      const citRegen = await fetch(`${urlBase}/api/forecast/day/regenerate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${citizenToken}` },
        body: JSON.stringify({ date: '2026-12-01' }),
      });
      assert.strictEqual(citRegen.status, 403);

      const unauthDispatch = await fetch(`${urlBase}/api/dispatch`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ incident_id: 1, officer_badge_number: 'KA-1' }),
      });
      assert.strictEqual(unauthDispatch.status, 401);

      const unauthZone = await fetch(`${urlBase}/api/zones`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ geohash: 'qp02zz', junction_name: 'Test' }),
      });
      assert.strictEqual(unauthZone.status, 401);

      console.log('✓ HTTP RBAC guards verified (401 unauthenticated / 403 insufficient role).');
    } finally {
      srv.close();
    }

    // 5. Render hostport normalization and fetch cause surfacing
    assert.strictEqual(normalizeBaseUrl('gridlock-ml:10000'), 'http://gridlock-ml:10000');
    assert.strictEqual(normalizeBaseUrl('https://gridlock-ml.onrender.com/'), 'https://gridlock-ml.onrender.com');
    const causeErr = Object.assign(new TypeError('fetch failed'), { cause: { code: 'ECONNREFUSED' } });
    const causeClient = new MLClient({
      baseUrl: 'gridlock-ml:10000',
      fetchImpl: async () => {
        throw causeErr;
      },
    });
    assert.strictEqual(causeClient.baseUrl, 'http://gridlock-ml:10000');
    await assert.rejects(() => causeClient.getModelInfo({ bypassCache: true }), /ECONNREFUSED/);
    console.log('✓ MLClient hostport URL normalization and fetch cause diagnostics verified.');

    console.log('ALL V3 NODE MLCLIENT & RBAC TESTS PASSED!');
  } finally {
    DayHistoryExtractor.extractForTargetDay = origExtract;
    ZoneService.getAllZones = origGetZones;
    PredictionRepository.findStoredDayForecasts = origFindStored;
    PredictionRepository.getLatestActualsDateIst = origLatestActuals;
    PredictionRepository.insertDailyForecasts = origInsertDaily;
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
