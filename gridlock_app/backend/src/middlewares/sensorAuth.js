import crypto from 'crypto';
import { config } from '../config/env.js';

/**
 * Protects sensor ingestion endpoints with a dedicated sensor API key
 * (separate from user JWT authentication).
 */
export function requireSensorKey(req, res, next) {
  const expectedKey = config.SENSOR_API_KEY;
  if (!expectedKey) {
    return res.status(503).json({
      detail: 'Sensor ingestion is disabled: SENSOR_API_KEY is not configured.',
    });
  }

  const providedKey = req.headers['x-sensor-key'];
  if (!providedKey || typeof providedKey !== 'string') {
    return res.status(401).json({ detail: 'Missing X-Sensor-Key header.' });
  }

  const a = Buffer.from(providedKey, 'utf8');
  const b = Buffer.from(expectedKey, 'utf8');
  if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) {
    return res.status(403).json({ detail: 'Invalid sensor API key.' });
  }

  next();
}
