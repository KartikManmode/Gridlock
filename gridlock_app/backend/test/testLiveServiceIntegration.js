import assert from 'assert';
import http from 'http';
import { spawn } from 'child_process';
import path from 'path';
import { fileURLToPath } from 'url';
import { app } from '../src/app.js';
import { mlClient } from '../src/ml_client/mlClient.js';
import { ForecastingService } from '../src/services/forecastingService.js';
import { ZoneService } from '../src/services/zoneService.js';
import { SensorRepository } from '../src/repositories/sensorRepository.js';
import { IncidentRepository } from '../src/repositories/incidentRepository.js';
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
  console.log('Running Live FastAPI + Express Integration Test...');

  // Allocate an ephemeral port for uvicorn by probing port 18001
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

  // Stub DB repositories so test runs cleanly without external DB network
  const sampleZone = {
    id: 1,
    geohash: 'qp02zt',
    junction_name: 'Silk Board Chokepoint',
    latitude: 12.9177,
    longitude: 77.6238,
    capacity: 3500,
    zone_tier: 'Core City',
  };
  const origGetZoneById = ZoneService.getZoneById;
  const origGetZoneMeta = ZoneService.getZoneMetadata;
  const origFindRecentBefore = SensorRepository.findRecentBefore;
  const origFindClosest = SensorRepository.findClosestAtTimestamp;
  const origFindIncidents = IncidentRepository.findActiveByZone;
  const origInsertPg = PredictionRepository.insertPostgresLog;
  const origIsMongo = PredictionRepository.isMongoConnected;

  ZoneService.getZoneById = async () => sampleZone;
  ZoneService.getZoneMetadata = async () => sampleZone;
  SensorRepository.findRecentBefore = async () => [
    { vehicle_count: 1750, weather_condition: 'Sunny', temperature: 25.0, recorded_at: '2026-12-01T03:30:00Z' },
  ];
  SensorRepository.findClosestAtTimestamp = async () => ({ vehicle_count: 1800 });
  IncidentRepository.findActiveByZone = async () => [];
  PredictionRepository.insertPostgresLog = async (r) => ({ id: 1, ...r });
  PredictionRepository.isMongoConnected = async () => false;

  const origUrl = mlClient.baseUrl;
  const origKey = mlClient.internalKey;
  mlClient.baseUrl = mlUrl;
  mlClient.internalKey = mlKey;
  mlClient.resetCircuit();
  ForecastingService.clearCurveCache();

  const expressServer = http.createServer(app);
  await new Promise((resolve) => expressServer.listen(0, '127.0.0.1', resolve));
  const expressUrl = `http://127.0.0.1:${expressServer.address().port}`;

  try {
    const health = await waitForHealth(mlUrl);
    assert.strictEqual(health.loaded, true);
    console.log(`✓ Real FastAPI ML service healthy (version=${health.model_version}, rss=${health.rss_mb} MB)`);

    // 1. With ML service UP: /api/forecast -> trained, /api/model/info -> trained
    const fUp = await fetch(`${expressUrl}/api/forecast`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ zone_id: 1, horizon_slots: 1 }),
    });
    assert.strictEqual(fUp.status, 200);
    const fUpData = await fUp.json();
    assert.strictEqual(fUpData.model_source, 'trained');
    assert.strictEqual(fUpData.model_version, health.model_version);
    assert(fUpData.predicted_volume >= 0.02 && fUpData.predicted_volume <= 1.0);
    console.log(`✓ /api/forecast with ML service UP -> model_source="trained", vol=${fUpData.predicted_volume}`);

    const infoRes = await fetch(`${expressUrl}/api/model/info`);
    assert.strictEqual(infoRes.status, 200);
    const infoData = await infoRes.json();
    assert.strictEqual(infoData.model_source, 'trained');
    assert(infoData.labels.includes('synthetic-only'));
    console.log(`✓ /api/model/info returned measured metrics with labels=${JSON.stringify(infoData.labels)}`);

    // 2. Kill FastAPI service -> /api/forecast -> fallback_heuristic
    mlProc.kill('SIGTERM');
    await new Promise((resolve) => mlProc.once('exit', resolve));
    mlClient.resetCircuit();

    const fDown = await fetch(`${expressUrl}/api/forecast`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ zone_id: 1, horizon_slots: 1 }),
    });
    assert.strictEqual(fDown.status, 200);
    const fDownData = await fDown.json();
    assert.strictEqual(fDownData.model_source, 'fallback_heuristic');
    assert.strictEqual(fDownData.model_version, 'fallback_heuristic_v1');
    console.log(`✓ /api/forecast with ML service DOWN -> model_source="fallback_heuristic"`);
  } finally {
    if (!mlProc.killed) mlProc.kill('SIGKILL');
    expressServer.close();
    mlClient.baseUrl = origUrl;
    mlClient.internalKey = origKey;
    mlClient.resetCircuit();
    ZoneService.getZoneById = origGetZoneById;
    ZoneService.getZoneMetadata = origGetZoneMeta;
    SensorRepository.findRecentBefore = origFindRecentBefore;
    SensorRepository.findClosestAtTimestamp = origFindClosest;
    IncidentRepository.findActiveByZone = origFindIncidents;
    PredictionRepository.insertPostgresLog = origInsertPg;
    PredictionRepository.isMongoConnected = origIsMongo;
  }
}

runLiveIntegration().catch((err) => {
  console.error('❌ Live integration test failed:', err);
  process.exit(1);
});
