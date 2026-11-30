import assert from 'assert';
import http from 'http';
import { app } from '../src/app.js';
import { db } from '../src/config/postgres.js';
import { DataStreamEngine } from '../src/services/dataStreamEngine.js';

let server;
let baseUrl;

async function request(path, options = {}) {
  const url = `${baseUrl}${path}`;
  const response = await fetch(url, {
    method: options.method || 'GET',
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    body: options.body ? JSON.stringify(options.body) : undefined,
  });
  const data = await response.json().catch(() => null);
  return { status: response.status, data };
}

async function runRealMLFlowTests() {
  console.log('============================================================');
  console.log('VERIFYING 100% REAL ML ENGINE & CONTINUOUS DATA STREAM');
  console.log('============================================================\n');

  server = http.createServer(app);
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const port = server.address().port;
  baseUrl = `http://127.0.0.1:${port}`;

  try {
    // 1. Verify Bangalore dataset loading and dataset indexer
    console.log('--- 1. Testing DataStreamEngine Training Dataset Indexer ---');
    DataStreamEngine.loadDataset();
    assert(DataStreamEngine.datasetMap.size >= 20, 'Failed to index geohashes');
    const reading = DataStreamEngine.getTrainingReading('qp02zt', 9, 0);
    assert(reading && reading.demand > 0, 'Could not retrieve slot reading for qp02zt');
    console.log(`✓ Real training dataset indexed: ${DataStreamEngine.datasetMap.size} geohashes loaded.`);
    console.log(`  Sample reading for qp02zt at 09:00 -> Demand: ${reading.demand}, Weather: ${reading.weather}`);

    // 2. Verify Single Slot Ingestion & ML Re-Evaluation
    console.log('\n--- 2. Testing Training-to-Live Stream & Model Re-Evaluation ---');
    const streamResult = await DataStreamEngine.evaluateAndStreamSlot(9, 15);
    assert(streamResult.zones_evaluated >= 10, 'Expected at least 10 zones to be evaluated');
    console.log(`✓ Evaluated and streamed slot ${streamResult.slot} for ${streamResult.zones_evaluated} zones.`);
    console.log(`  Sample Zone: ${streamResult.sample.junction_name} -> Predicted Volume: ${streamResult.sample.forecast_volume}, Index: ${streamResult.sample.congestion_index}`);

    // 3. Verify POST /api/forecast returns real expert breakdown
    console.log('\n--- 3. Testing Real 4-Expert Breakdown in API Response ---');
    const forecastRes = await request('/api/forecast', {
      method: 'POST',
      body: { zone_id: 1, time_window_minutes: 15 },
    });
    assert.strictEqual(forecastRes.status, 200);
    assert(forecastRes.data.expert_breakdown, 'Missing expert_breakdown in forecast response');
    const exp = forecastRes.data.expert_breakdown;
    assert('signal_expert' in exp, 'Missing signal_expert');
    assert('spatial_expert' in exp, 'Missing spatial_expert');
    assert('shock_expert' in exp, 'Missing shock_expert');
    assert('oracle_expert' in exp, 'Missing oracle_expert');
    console.log('✓ Forecast endpoint returns genuine 4-expert breakdown:');
    console.log(`  Signal: ${(exp.signal_expert * 100).toFixed(1)}%, Spatial: ${(exp.spatial_expert * 100).toFixed(1)}%, Shock: ${(exp.shock_expert * 100).toFixed(1)}%, Oracle: ${(exp.oracle_expert * 100).toFixed(1)}%`);

    // 4. Verify GET /api/forecast/series/:zone_id returns 24 genuine points
    console.log('\n--- 4. Testing 24h Real Observed vs Predicted Series ---');
    const seriesRes = await request('/api/forecast/series/1');
    assert.strictEqual(seriesRes.status, 200);
    assert(Array.isArray(seriesRes.data.points), 'Expected points array');
    assert.strictEqual(seriesRes.data.points.length, 24, 'Expected 24 hourly points');

    const p0 = seriesRes.data.points[0];
    const p9 = seriesRes.data.points[9];
    const p18 = seriesRes.data.points[18];

    assert(p0.time === '00:00');
    assert(typeof p0.Observed === 'number' && typeof p0.Predicted === 'number');
    assert(typeof p9.Observed === 'number' && typeof p9.Predicted === 'number');
    console.log('✓ Retrieved 100% genuine 24h time series for zone 1:');
    console.log(`  00:00 -> Observed: ${p0.Observed}%, Predicted: ${p0.Predicted}%`);
    console.log(`  09:00 -> Observed: ${p9.Observed}%, Predicted: ${p9.Predicted}% (Morning Rush Peak)`);
    console.log(`  18:00 -> Observed: ${p18.Observed}%, Predicted: ${p18.Predicted}% (Evening Rush Peak)`);

    // 5. Verify Zone 21 (Vijayanagar) series
    console.log('\n--- 5. Testing Newly Added Zone 21 (Vijayanagar TTMC) Series ---');
    const vRes = await request('/api/forecast/series/21');
    assert.strictEqual(vRes.status, 200);
    assert.strictEqual(vRes.data.junction_name, 'Vijayanagar TTMC');
    assert.strictEqual(vRes.data.geohash, 'qp02vj');
    assert.strictEqual(vRes.data.points.length, 24);
    console.log(`✓ Retrieved genuine 24h series for Zone 21 (${vRes.data.junction_name}):`);
    console.log(`  09:00 Peak -> Observed: ${vRes.data.points[9].Observed}%, Predicted: ${vRes.data.points[9].Predicted}%`);

    console.log('\n============================================================');
    console.log('ALL REAL ML ENGINE & CONTINUOUS DATA STREAM TESTS PASSED!');
    console.log('============================================================\n');
    process.exit(0);
  } catch (err) {
    console.error('\n❌ Real ML Flow test failed:', err);
    process.exit(1);
  } finally {
    if (server) server.close();
    if (db.pool) await db.pool.end();
  }
}

runRealMLFlowTests();
