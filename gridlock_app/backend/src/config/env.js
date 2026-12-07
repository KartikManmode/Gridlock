import crypto from 'crypto';
import path from 'path';
import { fileURLToPath } from 'url';
import dotenv from 'dotenv';
import fs from 'fs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Potential locations for .env
const candidates = [
  path.resolve(__dirname, '../../../.env'),      // gridlock_app/.env
  path.resolve(__dirname, '../../../../.env'),   // gridlock/.env
  path.resolve(process.cwd(), '.env'),           // Current working directory .env
];

let loadedPath = null;
for (const envPath of candidates) {
  if (fs.existsSync(envPath)) {
    dotenv.config({ path: envPath });
    loadedPath = envPath;
    break;
  }
}

if (!loadedPath) {
  dotenv.config(); // fallback to default dotenv lookup
}

function cleanEnvValue(raw) {
  const trimmed = (raw || '').trim();
  if (
    (trimmed.startsWith('"') && trimmed.endsWith('"')) ||
    (trimmed.startsWith("'") && trimmed.endsWith("'"))
  ) {
    return trimmed.slice(1, -1).trim();
  }
  return trimmed;
}

const isProduction = process.env.NODE_ENV === 'production';
const jwtSecret = cleanEnvValue(process.env.JWT_SECRET);
const salt = cleanEnvValue(process.env.SALT || process.env.PBKDF2_SALT);

if (isProduction && (!jwtSecret || !salt)) {
  throw new Error('Fatal startup error: JWT_SECRET and SALT must be set in production.');
}

function parseCorsOrigins(rawOrigin) {
  const cleaned = cleanEnvValue(rawOrigin);
  if (!cleaned) {
    return isProduction ? false : ['http://localhost:5173', 'http://127.0.0.1:5173'];
  }
  const origins = cleaned
    .split(',')
    .map((o) => o.trim())
    .filter(Boolean);
  return origins.length === 1 ? origins[0] : origins;
}

export const config = {
  PORT: process.env.PORT || 8000,
  NODE_ENV: process.env.NODE_ENV || 'development',
  DATABASE_URL: cleanEnvValue(process.env.DATABASE_URL),
  MONGODB_URI: cleanEnvValue(process.env.MONGODB_URI),
  JWT_SECRET: jwtSecret || crypto.randomBytes(32).toString('hex'),
  SALT: salt || crypto.randomBytes(16).toString('hex'),
  SENSOR_API_KEY: cleanEnvValue(process.env.SENSOR_API_KEY),
  ML_SERVICE_URL: (cleanEnvValue(process.env.ML_SERVICE_URL) || 'http://127.0.0.1:8001').replace(/\/$/, ''),
  ML_INTERNAL_KEY: cleanEnvValue(process.env.ML_INTERNAL_KEY),
  CORS_ORIGIN: parseCorsOrigins(process.env.CORS_ORIGIN),
};
