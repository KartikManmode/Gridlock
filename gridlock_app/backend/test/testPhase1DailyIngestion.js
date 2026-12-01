import assert from 'assert';
import http from 'http';
import { app } from '../src/app.js';
import { config } from '../src/config/env.js';
import { DayHistoryExtractor } from '../src/services/dayHistoryExtractor.js';
import { BaselineFallback } from '../src/ml_engine/fallback/baselineFallback.js';
import { SensorRepository } from '../src/repositories/sensorRepository.js';
import { ZoneRepository } from '../src/repositories/zoneRepository.js';
import { ZoneService } from '../src/services/zoneService.js';

async function runTests() {
  console.log('Running Phase 1 Daily Batch Ingestion, DayHistoryExtractor & BaselineFallback Tests...');

  const origFindAllZones = ZoneRepository.findAll;
  const origGetAllZones = ZoneService.getAllZones;
  const origUpsertBatch = SensorRepository.upsertBatchReadings;
  const origUpdateCong = ZoneRepository.updateCongestionLevel;
  const origFindWindow = SensorRepository.findWindowByZone;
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

  config.SENSOR_API_KEY = 'phase1-sensor-key';
  ZoneRepository.findAll = async () => [sampleZone];
  ZoneService.getAllZones = async () => [sampleZone];
  SensorRepository.upsertBatchReadings = async (recs) => recs;
  ZoneRepository.updateCongestionLevel = async () => {};

  // Mock DayHistoryExtractor window queries: verify strict D and D-6 bounds (< target 00:00 IST)
  const queriedWindows = [];
  SensorRepository.findWindowByZone = async (zoneId, startIso, endIso) => {
    queriedWindows.push({ zoneId, startIso, endIso });
    return [
      { recorded_at: startIso, vehicle_count: 1750, weather_condition: 'Sunny', temperature: 24.0 },
    ];
  };

  const srv = http.createServer(app);
  await new Promise((resolve) => srv.listen(0, '127.0.0.1', resolve));
  const baseUrl = `http://127.0.0.1:${srv.address().port}`;

  try {
    // 1. Legacy live endpoint removed (404)
    const oldStream = await fetch(`${baseUrl}/api/sensors/stream`, { method: 'POST' });
    assert.strictEqual(oldStream.status, 404);

    // 2. Auth required on POST /api/data/daily
    const unauth = await fetch(`${baseUrl}/api/data/daily`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify([]),
    });
    assert.strictEqual(unauth.status, 401);

    // 3. Partial batch (< 95% slots) marks input_quality = "degraded"
    const jsonRes = await fetch(`${baseUrl}/api/data/daily`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Sensor-Key': 'phase1-sensor-key',
      },
      body: JSON.stringify({
        date: '2026-11-30',
        readings: [
          { geohash: 'qp02zt', ts: '2026-11-30T00:00:00+05:30', vehicle_count: 700, temperature: 21.0, weather: 'Sunny' },
          { geohash: 'badgh1', ts: '2026-11-30T00:00:00+05:30', vehicle_count: 100 },
        ],
      }),
    });
    assert.strictEqual(jsonRes.status, 207);
    const jsonBody = await jsonRes.json();
    assert.strictEqual(jsonBody.accepted_count, 1);
    assert.strictEqual(jsonBody.rejected_count, 1);
    assert.strictEqual(jsonBody.input_quality, 'degraded');

    // 4. CSV upload path POST /api/data/daily/csv
    const csvRes = await fetch(`${baseUrl}/api/data/daily/csv`, {
      method: 'POST',
      headers: {
        'Content-Type': 'text/csv',
        'X-Sensor-Key': 'phase1-sensor-key',
      },
      body: 'ts,geohash,demand,vehicle_count,temperature,weather,source\n2026-11-30T00:15:00+05:30,qp02zt,0.200000,700,20.5,Sunny,synthetic\n',
    });
    assert.strictEqual(csvRes.status, 201);
    const csvBody = await csvRes.json();
    assert.strictEqual(csvBody.accepted_count, 1);

    // 5. DayHistoryExtractor queries D and D-6 strictly below target 00:00 IST
    const hist = await DayHistoryExtractor.extractForTargetDay('2026-12-02', 1);
    assert.strictEqual(hist.day_d, '2026-12-01');
    assert.strictEqual(hist.day_d_minus_6, '2026-11-25');
    assert.strictEqual(hist.zones[0].day_d_values.length, 96);
    assert.strictEqual(hist.zones[0].day_d_minus_6_values.length, 96);
    assert.strictEqual(hist.zones[0].day_d_values[0], 0.5);
    assert.strictEqual(queriedWindows[0].endIso, '2026-12-01T18:15:00.000Z'); // 23:45 IST on Dec 1 (< Dec 2 00:00 IST)

    // 6. BaselineFallback uses lag_7d and labels fallback_baseline
    const fb = BaselineFallback.predictSlot({ lag7d: 0.42, lag24h: 0.65 });
    assert.strictEqual(fb.predicted, 0.42);
    assert.strictEqual(fb.model_source, 'fallback_baseline');

    console.log('✓ ALL PHASE 1 TESTS PASSED!');
  } finally {
    srv.close();
    ZoneRepository.findAll = origFindAllZones;
    ZoneService.getAllZones = origGetAllZones;
    SensorRepository.upsertBatchReadings = origUpsertBatch;
    ZoneRepository.updateCongestionLevel = origUpdateCong;
    SensorRepository.findWindowByZone = origFindWindow;
    config.SENSOR_API_KEY = origSensorKey;
  }
}

runTests().catch((err) => {
  console.error('❌ Phase 1 test failed:', err);
  process.exit(1);
});
