import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { SensorRepository } from '../repositories/sensorRepository.js';
import { ZoneRepository } from '../repositories/zoneRepository.js';
import { CongestionLevel } from './zoneService.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const QUARANTINE_PATH = path.resolve(__dirname, '../../../data/quarantine/rejected_readings.jsonl');

function computeCongestionLevel(occupancyRatio) {
  if (occupancyRatio >= 0.90) return CongestionLevel.SEVERE;
  if (occupancyRatio >= 0.65) return CongestionLevel.HIGH;
  if (occupancyRatio >= 0.35) return CongestionLevel.MEDIUM;
  return CongestionLevel.LOW;
}

function recordQuarantine(rejectedItems) {
  if (!rejectedItems || rejectedItems.length === 0) return;
  try {
    fs.mkdirSync(path.dirname(QUARANTINE_PATH), { recursive: true });
    const lines = rejectedItems
      .map((item) => JSON.stringify({ quarantined_at: new Date().toISOString(), ...item }))
      .join('\n') + '\n';
    fs.appendFileSync(QUARANTINE_PATH, lines, 'utf8');
  } catch (err) {
    console.warn('[SensorService] Could not write quarantine log:', err.message);
  }
}

/**
 * Pure validation helper for batch sensor readings.
 * Never silently repairs bad rows: rejects unknown geohashes, off-grid
 * timestamps, future timestamps, and out-of-range demand/vehicle_count.
 */
export function validateSensorBatch(rows, zonesByGeohash, nowMs = Date.now()) {
  const accepted = [];
  const rejected = [];

  for (let idx = 0; idx < rows.length; idx++) {
    const row = rows[idx];
    if (!row || typeof row !== 'object') {
      rejected.push({ index: idx, row, reason: 'Row must be a JSON object.' });
      continue;
    }

    const geohash = typeof row.geohash === 'string' ? row.geohash.trim() : '';
    const zone = geohash ? zonesByGeohash.get(geohash) : null;
    if (!zone) {
      rejected.push({ index: idx, row, reason: `Unknown geohash '${geohash}'.` });
      continue;
    }

    const tsRaw = row.ts ?? row.recorded_at;
    if (!tsRaw || typeof tsRaw !== 'string') {
      rejected.push({ index: idx, row, reason: 'Missing ISO 8601 timestamp (ts).' });
      continue;
    }
    const parsedMs = Date.parse(tsRaw);
    if (Number.isNaN(parsedMs)) {
      rejected.push({ index: idx, row, reason: `Invalid timestamp '${tsRaw}'.` });
      continue;
    }
    if (parsedMs > nowMs) {
      rejected.push({ index: idx, row, reason: `Future timestamp '${tsRaw}' is not allowed.` });
      continue;
    }

    // 15-minute grid check (IST is UTC+05:30, which aligns identically on 15-min boundaries)
    const dt = new Date(parsedMs);
    if (dt.getUTCMinutes() % 15 !== 0 || dt.getUTCSeconds() !== 0 || dt.getUTCMilliseconds() !== 0) {
      rejected.push({
        index: idx,
        row,
        reason: `Timestamp '${tsRaw}' is off the 15-minute grid.`,
      });
      continue;
    }

    const capacity = Number(zone.capacity);
    if (!Number.isFinite(capacity) || capacity <= 0) {
      rejected.push({ index: idx, row, reason: `Zone '${geohash}' has invalid capacity.` });
      continue;
    }

    let vehicleCount = row.vehicle_count;
    if (vehicleCount === undefined || vehicleCount === null || typeof vehicleCount === 'boolean') {
      rejected.push({ index: idx, row, reason: 'Missing vehicle_count.' });
      continue;
    }
    vehicleCount = Number(vehicleCount);
    if (!Number.isFinite(vehicleCount) || !Number.isInteger(vehicleCount) || vehicleCount < 0) {
      rejected.push({
        index: idx,
        row,
        reason: `Invalid vehicle_count '${row.vehicle_count}': must be an integer >= 0.`,
      });
      continue;
    }

    const computedDemand = vehicleCount / capacity;
    if (computedDemand < 0 || computedDemand > 1) {
      rejected.push({
        index: idx,
        row,
        reason: `Out-of-range demand ${computedDemand.toFixed(4)} (vehicle_count=${vehicleCount}, capacity=${capacity}).`,
      });
      continue;
    }

    if (row.demand !== undefined && row.demand !== null) {
      const providedDemand = Number(row.demand);
      if (!Number.isFinite(providedDemand) || providedDemand < 0 || providedDemand > 1) {
        rejected.push({
          index: idx,
          row,
          reason: `Out-of-range demand '${row.demand}': must be in [0, 1].`,
        });
        continue;
      }
      if (Math.abs(providedDemand - computedDemand) > 0.02) {
        rejected.push({
          index: idx,
          row,
          reason: `Provided demand ${providedDemand} mismatches vehicle_count/capacity (${computedDemand.toFixed(4)}).`,
        });
        continue;
      }
    }

    const weatherRaw = row.weather ?? row.weather_condition ?? 'Sunny';
    const weatherCondition = String(weatherRaw).trim() || 'Sunny';

    const tempVal = row.temperature !== undefined && row.temperature !== null ? Number(row.temperature) : 26.5;
    if (!Number.isFinite(tempVal) || tempVal < -10 || tempVal > 60) {
      rejected.push({ index: idx, row, reason: `Out-of-range temperature '${row.temperature}'.` });
      continue;
    }

    const speedVal =
      row.average_speed !== undefined && row.average_speed !== null
        ? Number(row.average_speed)
        : Math.max(10, Math.round(65.0 * (1.0 - computedDemand * 0.75)));
    if (!Number.isFinite(speedVal) || speedVal < 0) {
      rejected.push({ index: idx, row, reason: `Invalid average_speed '${row.average_speed}'.` });
      continue;
    }

    const source = row.source === 'synthetic' ? 'synthetic' : 'sensor';
    if (row.source !== undefined && row.source !== 'synthetic' && row.source !== 'sensor') {
      rejected.push({ index: idx, row, reason: `Invalid source '${row.source}'.` });
      continue;
    }

    accepted.push({
      zoneId: zone.id,
      geohash,
      recordedAt: dt.toISOString(),
      vehicleCount,
      averageSpeed: speedVal,
      weatherCondition,
      temperature: tempVal,
      source,
      occupancyRatio: computedDemand,
    });
  }

  return { accepted, rejected };
}

export class SensorService {
  static async ingestReading(record) {
    let zoneId = record.zone_id;
    let zone = null;

    if (!zoneId) {
      if (!record.geohash) {
        throw new Error('Must provide either zone_id or geohash.');
      }
      zone = await ZoneRepository.findByGeohash(record.geohash);
      if (!zone) {
        throw new Error(`No registered zone found for geohash '${record.geohash}'.`);
      }
      zoneId = zone.id;
    } else {
      zone = await ZoneRepository.findById(zoneId);
      if (!zone) {
        throw new Error(`No registered zone found for ID ${zoneId}.`);
      }
    }

    const weather = (record.weather_condition || record.weather || 'Sunny').toString().trim();
    const recordedAt = record.ts || record.recorded_at || null;
    const temperature = record.temperature !== undefined ? Number(record.temperature) : 26.5;
    const source = record.source === 'synthetic' ? 'synthetic' : 'sensor';

    const inserted = await SensorRepository.insertReading({
      zoneId,
      vehicleCount: record.vehicle_count,
      averageSpeed: record.average_speed,
      weatherCondition: weather,
      recordedAt,
      temperature,
      source,
    });

    const capacity = Math.max(1, zone.capacity || 2000);
    const occupancyRatio = record.vehicle_count / capacity;
    await ZoneRepository.updateCongestionLevel(zoneId, computeCongestionLevel(occupancyRatio));

    return inserted;
  }

  static async ingestReadingsBatch(rows, nowMs = Date.now()) {
    if (!Array.isArray(rows) || rows.length === 0) {
      throw new Error('Request body must be a non-empty array or { readings: [...] }.');
    }

    const zones = await ZoneRepository.findAll();
    const zonesByGeohash = new Map(zones.map((z) => [z.geohash, z]));

    const { accepted, rejected } = validateSensorBatch(rows, zonesByGeohash, nowMs);

    if (rejected.length > 0) {
      console.warn(`[SensorService] Quarantined ${rejected.length} invalid sensor reading(s).`);
      recordQuarantine(rejected);
    }

    let upserted = [];
    if (accepted.length > 0) {
      upserted = await SensorRepository.upsertBatchReadings(accepted);

      // Update each affected zone's current congestion level using its latest accepted reading
      const latestByZone = new Map();
      for (const item of accepted) {
        const prev = latestByZone.get(item.zoneId);
        if (!prev || item.recordedAt > prev.recordedAt) {
          latestByZone.set(item.zoneId, item);
        }
      }
      for (const [zoneId, item] of latestByZone.entries()) {
        await ZoneRepository.updateCongestionLevel(zoneId, computeCongestionLevel(item.occupancyRatio));
      }
    }

    return {
      accepted_count: accepted.length,
      upserted_count: upserted.length,
      rejected_count: rejected.length,
      rejected,
    };
  }

  static async getRecentReadings(zoneId, limit = 20) {
    return await SensorRepository.findRecentByZone(zoneId, limit);
  }
}
