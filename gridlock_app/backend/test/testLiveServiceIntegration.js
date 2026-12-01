import assert from 'assert';
import http from 'http';
import { spawn } from 'child_process';
import path from 'path';
import { fileURLToPath } from 'url';
import { app } from '../src/app.js';
import { mlClient } from '../src/ml_client/mlClient.js';
import { DayHistoryExtractor } from '../src/services/dayHistoryExtractor.js';
import { ZoneService } from '../src/services/zoneService.js';
import { AuthService } from '../src/services/authService.js';
import { PredictionRepository } from '../src/repositories/predictionRepository.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '../../..');
const ML_DIR = path.resolve(__dirname, '../../ml_service');
const UVICORN_BIN = path.join(REPO_ROOT, '.venv/bin/uvicorn');

async function waitForHealth(url, timeoutMs = 15000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const res = await fetch(`${url}/health`);
      if (res.ok) return await res.json();
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`ML service at ${url} did not become healthy within ${timeoutMs}ms`);
}

async function runLiveIntegration() {
  console.log('Running v3 Day-Ahead FastAPI + Express Integration Test...');

  const mlPort = 18001;
  const mlUrl = `http://127.0.0.1:${mlPort}`;
  const mlKey = 'live-integration-key';

  const mlProc = spawn(
    UVICORN_BIN,
    ['app.main:app', '--host', '127.0.0.1', '--port', String(mlPort)],
    {
      cwd: ML_DIR,
      env: {
        ...process.env,
        ML_INTERNAL_KEY: mlKey,
        MODEL_SOURCE_LOCAL: 'true',
        OMP_NUM_THREADS: '1',
      },
      stdio: ['ignore', 'pipe', 'pipe'],
    }
  );

  const sampleZone = {
    id: 1,
    geohash: 'qp02zt',
    junction_name: 'Silk Board Chokepoint',
    latitude: 12.9177,
    longitude: 77.6238,
    capacity: 3500,
    zone_tier: 'Core City',
  };

  const origGetAllZones = ZoneService.getAllZones;
  const origExtract = DayHistoryExtractor.extractForTargetDay;
  const origInsertDaily = PredictionRepository.insertDailyForecasts;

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
        day_d_values: Array(96).fill(0.45),
        day_d_minus_6_values: Array(96).fill(0.48),
      },
    ],
  });
  PredictionRepository.insertDailyForecasts = async (rows) => rows;

  const origUrl = mlClient.baseUrl;
  const origKey = mlClient.internalKey;
  mlClient.baseUrl = mlUrl;
  mlClient.internalKey = mlKey;
  mlClient.resetCircuit();

  const expressServer = http.createServer(app);
  await new Promise((resolve) => expressServer.listen(0, '127.0.0.1', resolve));
  const expressUrl = `http://127.0.0.1:${expressServer.address().port}`;

  try {
    const health = await waitForHealth(mlUrl);
    assert.strictEqual(health.loaded, true);
    console.log(`✓ Real FastAPI ML service healthy (version=${health.model_version}, rss=${health.rss_mb} MB)`);

    // 1. What-If calls live ML service and returns 96 points without storing
    const wiRes = await fetch(`${expressUrl}/api/forecast/day/whatif`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ date: '2026-12-01', zone: 1, weather: 'Rain', temperature: 22.0 }),
    });
    assert.strictEqual(wiRes.status, 200);
    const wiData = await wiRes.json();
    assert.strictEqual(wiData.model_source, 'trained');
    assert.strictEqual(wiData.stored, false);
    assert.strictEqual(wiData.count, 96);
    assert(wiData.forecasts[0].predicted >= 0.02 && wiData.forecasts[0].predicted <= 1.0);
    console.log(`✓ POST /api/forecast/day/whatif -> 96 slots, model_source="trained"`);

    // 2. Role-protected /api/forecast/day/regenerate with ML UP -> trained, is_official=false
    const adminToken = AuthService.generateToken(1, 'admin', 'admin@gridlock.city');
    const regUp = await fetch(`${expressUrl}/api/forecast/day/regenerate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${adminToken}` },
      body: JSON.stringify({ date: '2026-12-01', zone: 1 }),
    });
    assert.strictEqual(regUp.status, 200);
    const regUpData = await regUp.json();
    assert.strictEqual(regUpData.model_source, 'trained');
    assert.strictEqual(regUpData.is_official, false);
    assert.strictEqual(regUpData.inserted_count, 96);

    const infoRes = await fetch(`${expressUrl}/api/model/info`);
    assert.strictEqual(infoRes.status, 200);
    const infoData = await infoRes.json();
    assert.strictEqual(infoData.model_source, 'trained');
    assert(infoData.labels.includes('synthetic-only'));
    console.log(`✓ /api/model/info & /regenerate verified with ML service UP.`);

    // 3. Kill FastAPI service -> /api/forecast/day/regenerate -> fallback_baseline; /whatif -> 503
    mlProc.kill('SIGTERM');
    await new Promise((resolve) => mlProc.once('exit', resolve));
    mlClient.resetCircuit();

    const regDown = await fetch(`${expressUrl}/api/forecast/day/regenerate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${adminToken}` },
      body: JSON.stringify({ date: '2026-12-01', zone: 1 }),
    });
    assert.strictEqual(regDown.status, 200);
    const regDownData = await regDown.json();
    assert.strictEqual(regDownData.model_source, 'fallback_baseline');
    assert(regDownData.warning.includes('unreachable'));

    const wiDown = await fetch(`${expressUrl}/api/forecast/day/whatif`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ date: '2026-12-01', zone: 1, weather: 'Rain' }),
    });
    assert.strictEqual(wiDown.status, 503);
    console.log(`✓ Verified fallback_baseline on /regenerate and 503 on /whatif when ML service is DOWN.`);
  } finally {
    if (!mlProc.killed) mlProc.kill('SIGKILL');
    expressServer.close();
    mlClient.baseUrl = origUrl;
    mlClient.internalKey = origKey;
    mlClient.resetCircuit();
    ZoneService.getAllZones = origGetAllZones;
    DayHistoryExtractor.extractForTargetDay = origExtract;
    PredictionRepository.insertDailyForecasts = origInsertDaily;
  }
}

runLiveIntegration().catch((err) => {
  console.error('❌ Live integration test failed:', err);
  process.exit(1);
});
