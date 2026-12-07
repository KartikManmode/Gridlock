import { app } from './app.js';
import { config } from './config/env.js';
import { db } from './config/postgres.js';
import { mongo } from './config/mongo.js';
import { mlClient } from './ml_client/mlClient.js';

const PORT = config.PORT || 8000;

const server = app.listen(PORT, '0.0.0.0', async () => {
  const [pgConnected, mongoConnected, mlProbe] = await Promise.all([
    db.isConnected(),
    mongo.isConnected(),
    mlClient.probeHealth(),
  ]);

  const pgStatus = pgConnected ? 'OK' : `ERR (${db.getLastError() || 'disconnected'})`;
  const mongoStatus = mongoConnected ? 'OK' : `ERR (${mongo.getLastError() || 'disconnected'})`;
  const mlSource = process.env.ML_SERVICE_URL ? 'env' : 'default';
  const mlStatus = mlProbe.ok ? `OK (${mlProbe.version})` : `ERR (${mlProbe.error})`;

  console.log(`[Backend] Listening :${PORT} (NODE_ENV=${config.NODE_ENV})`);
  console.log(`[DB] Postgres=${pgStatus} | Mongo=${mongoStatus}`);
  console.log(`[ML] Target=${mlProbe.target} (${mlSource}) | Health=${mlStatus}`);
});

// Graceful shutdown
process.on('SIGTERM', async () => {
  console.log('[Backend] SIGTERM: closing server');
  server.close(async () => {
    if (db.pool) await db.pool.end();
    console.log('[Backend] HTTP server closed');
  });
});
