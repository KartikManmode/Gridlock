import pg from 'pg';
import { config } from './env.js';

const { Pool } = pg;

let pool = null;
let lastPgError = config.DATABASE_URL ? null : 'DATABASE_URL not set';

function normalizePgConnectionString(rawUrl) {
  try {
    const parsed = new URL(rawUrl);
    const sslMode = parsed.searchParams.get('sslmode');
    if (
      sslMode &&
      ['prefer', 'require', 'verify-ca'].includes(sslMode) &&
      !parsed.searchParams.has('uselibpqcompat')
    ) {
      parsed.searchParams.set('uselibpqcompat', 'true');
    }
    return parsed.toString();
  } catch {
    return rawUrl;
  }
}

if (config.DATABASE_URL) {
  try {
    const isLocal =
      config.DATABASE_URL.includes('localhost') ||
      config.DATABASE_URL.includes('127.0.0.1');
    pool = new Pool({
      connectionString: normalizePgConnectionString(config.DATABASE_URL),
      ssl: isLocal ? false : { rejectUnauthorized: false },
      max: 10,
      idleTimeoutMillis: 30000,
      connectionTimeoutMillis: 10000,
    });
    pool.on('error', (err) => {
      lastPgError = err.message;
      console.error(`[DB] Postgres idle pool error: ${err.message}`);
    });
  } catch (err) {
    lastPgError = err.message;
    console.error(`[DB] Postgres pool init failed: ${err.message}`);
  }
}

/**
 * Normalizes numeric strings from PostgreSQL DECIMAL/NUMERIC to JS numbers
 */
function normalizeRow(row) {
  if (!row) return row;
  const out = { ...row };
  for (const [key, val] of Object.entries(out)) {
    if (typeof val === 'string' && /^-?\d+(\.\d+)?$/.test(val)) {
      // Check if it looks like a number (e.g., latitude, longitude, predicted_volume)
      if (
        key.includes('lat') ||
        key.includes('lon') ||
        key.includes('speed') ||
        key.includes('volume') ||
        key.includes('index') ||
        key.includes('confidence') ||
        key.includes('weight') ||
        key.includes('capacity') ||
        key.includes('count') ||
        key.includes('score')
      ) {
        out[key] = parseFloat(val);
      }
    }
  }
  return out;
}

export const db = {
  get pool() {
    return pool;
  },

  async query(text, params = []) {
    if (!pool) {
      throw new Error('PostgreSQL connection pool not initialized.');
    }
    const res = await pool.query(text, params);
    return res;
  },

  async fetchAll(text, params = []) {
    const res = await this.query(text, params);
    return res.rows.map(normalizeRow);
  },

  async fetchOne(text, params = []) {
    const res = await this.query(text, params);
    return res.rows.length > 0 ? normalizeRow(res.rows[0]) : null;
  },

  getLastError() {
    return lastPgError;
  },

  async isConnected() {
    if (!pool) return false;
    try {
      const res = await pool.query('SELECT 1;');
      lastPgError = null;
      return res.rowCount === 1;
    } catch (err) {
      lastPgError = err.message;
      return false;
    }
  },
};
