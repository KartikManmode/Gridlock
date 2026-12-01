import assert from 'assert';
import http from 'http';
import { app } from '../src/app.js';
import { db } from '../src/config/postgres.js';
import { rateLimiter } from '../src/middlewares/rateLimiter.js';
import { AuthService } from '../src/services/authService.js';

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
  return { status: response.status, headers: response.headers, data };
}

async function runArchitectureTests() {
  console.log('============================================================');
  console.log('RUNNING ARCHITECTURE & SECURITY REFACTOR VERIFICATION');
  console.log('============================================================\n');

  server = http.createServer(app);
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const port = server.address().port;
  baseUrl = `http://127.0.0.1:${port}`;

  let exitCode = 0;
  try {
    // 1. Verify Rate Limiter Headers
    console.log('--- 1. Testing Rate Limiting Middleware ---');
    const rootRes = await request('/');
    assert.strictEqual(rootRes.status, 200);
    assert(rootRes.headers.has('x-ratelimit-limit'), 'Missing X-RateLimit-Limit header');
    assert(rootRes.headers.has('x-ratelimit-remaining'), 'Missing X-RateLimit-Remaining header');
    console.log('✓ Rate limiting headers present on responses.');

    // 2. Test Input Validation Middleware
    console.log('\n--- 2. Testing Input Validation & Request Guards ---');
    const badLogin = await request('/api/auth/login', {
      method: 'POST',
      body: { email: 'test@gridlock.city' }, // missing password
    });
    assert.strictEqual(badLogin.status, 400);
    assert(badLogin.data.detail.includes('Missing required field(s): password'));
    console.log('✓ Input validation rejected payload missing required fields.');

    // 3. Test Limit Query Parameter Clamping (Anti-OOM)
    console.log('\n--- 3. Testing Query Limit Clamping (DoS Prevention) ---');
    const incidentsClamped = await request('/api/incidents?limit=999999');
    assert.strictEqual(incidentsClamped.status, 200);
    assert(Array.isArray(incidentsClamped.data));
    assert(incidentsClamped.data.length <= 100, 'Limit was not clamped to max bound 100');
    console.log(`✓ Excessive query limit (999999) successfully clamped to max bound.`);

    // 4. Test RBAC Permission Guard
    console.log('\n--- 4. Testing RBAC Permission Middleware ---');
    // Generate citizen token (no dispatch:manage permission)
    const citizenToken = AuthService.generateToken(999, 'citizen', 'citizen@gridlock.city');
    const forbiddenDispatch = await request('/api/dispatch', {
      method: 'POST',
      headers: { Authorization: `Bearer ${citizenToken}` },
      body: { incident_id: 1, officer_badge_number: 'TEST-123' },
    });
    assert.strictEqual(forbiddenDispatch.status, 403);
    assert(forbiddenDispatch.data.detail.includes('Forbidden: missing required permission'));
    console.log('✓ Citizen role forbidden from officer dispatch (403 Forbidden).');

    // 5. Test Password Hash Length Safety
    console.log('\n--- 5. Testing Timing-Safe Buffer Mismatch Protection ---');
    const safeResult = AuthService.verifyPassword('somePassword', 'short');
    assert.strictEqual(safeResult, false, 'Should return false without throwing runtime error');
    console.log('✓ Safe comparison handled mismatched buffer length without crashing.');

    // 6. Test Admin Health & User Role Management
    console.log('\n--- 6. Testing Integrated Admin Health & User Endpoints ---');
    const adminToken = AuthService.generateToken(1, 'admin', 'admin@gridlock.city');
    const healthRes = await request('/api/analytics/health', {
      headers: { Authorization: `Bearer ${adminToken}` },
    });
    assert.strictEqual(healthRes.status, 200);
    assert.strictEqual(healthRes.data.status, 'OPERATIONAL');
    assert('postgres_connected' in healthRes.data);
    console.log('✓ Admin health endpoint operational with controller-service-repository.');

    const usersRes = await request('/api/auth/users', {
      headers: { Authorization: `Bearer ${adminToken}` },
    });
    assert.strictEqual(usersRes.status, 200);
    assert(Array.isArray(usersRes.data));
    console.log(`✓ Admin user management verified: Retrieved ${usersRes.data.length} users.`);

    console.log('\n============================================================');
    console.log('ALL ARCHITECTURAL REFACTOR TESTS PASSED!');
    console.log('============================================================\n');
  } catch (err) {
    exitCode = 1;
    throw err;
  } finally {
    if (server) server.close();
    if (db.pool) await db.pool.end();
    process.exit(exitCode);
  }
}

runArchitectureTests().catch((err) => {
  console.error('\n❌ Architecture test failed:', err);
  if (server) server.close();
  process.exit(1);
});
