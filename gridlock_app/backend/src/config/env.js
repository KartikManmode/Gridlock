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

const isProduction = process.env.NODE_ENV === 'production';
const jwtSecret = process.env.JWT_SECRET || '';
const salt = process.env.SALT || process.env.PBKDF2_SALT || '';

if (isProduction && (!jwtSecret || !salt)) {
  throw new Error('Fatal startup error: JWT_SECRET and SALT must be set in production.');
}

function parseCorsOrigins(rawOrigin) {
  if (!rawOrigin || !rawOrigin.trim()) {
    return isProduction ? false : ['http://localhost:5173', 'http://127.0.0.1:5173'];
  }
  const origins = rawOrigin
    .split(',')
    .map((o) => o.trim())
    .filter(Boolean);
  return origins.length === 1 ? origins[0] : origins;
}

export const config = {
  PORT: process.env.PORT || 8000,
  NODE_ENV: process.env.NODE_ENV || 'development',
  DATABASE_URL: process.env.DATABASE_URL || '',
  MONGODB_URI: process.env.MONGODB_URI || '',
  JWT_SECRET: jwtSecret || crypto.randomBytes(32).toString('hex'),
  SALT: salt || crypto.randomBytes(16).toString('hex'),
  SENSOR_API_KEY: process.env.SENSOR_API_KEY || '',
  SIMULATION_MODE: process.env.SIMULATION_MODE === 'true',
  ML_SERVICE_URL: (process.env.ML_SERVICE_URL || 'http://127.0.0.1:8001').replace(/\/$/, ''),
  ML_INTERNAL_KEY: process.env.ML_INTERNAL_KEY || '',
  CORS_ORIGIN: parseCorsOrigins(process.env.CORS_ORIGIN),
};
