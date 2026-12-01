import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { SensorRepository } from '../repositories/sensorRepository.js';
import { ZoneRepository } from '../repositories/zoneRepository.js';
import { CongestionLevel } from './zoneService.js';
import { toIstSlot } from '../utils/istTime.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const QUARANTINE_PATH = path.resolve(__dirname, '../../../data/quarantine/rejected_readings.jsonl');
const EXPECTED_SLOTS_PER_DAY = 96;
const DEGRADED_COMPLETENESS_THRESHOLD = 0.95;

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
    const lines =
      rejectedItems
        .map((item) => JSON.stringify({ quarantined_at: new Date().toISOString(), ...item }))
        .join('\n') + '\n';
    fs.appendFileSync(QUARANTINE_PATH, lines, 'utf8');
  } catch (err) {
    console.warn('[SensorService] Could not write quarantine log:', err.message);
  }
}

/**
 * Parse canonical CSV text (ts,geohash,demand,vehicle_count,temperature,weather,source)
 * into reading objects suitable for validateSensorBatch.
 */
export function parseDailyCsv(csvText) {
  if (typeof csvText !== 'string' || !csvText.trim()) {
    throw new Error('CSV payload must be a non-empty string.');
  }
  const lines = csvText.trim().split(/\r?\n/);
  if (lines.length < 2) {
    throw new Error('CSV payload must include header and at least one data row.');
  }
  const headers = lines[0].split(',').map((h) => h.trim());
  const rows = [];
  for (let i = 1; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    const cols = line.split(',');
    const obj = {};
    for (let c = 0; c < headers.length; c++) {
      obj[headers[c]] = cols[c] !== undefined ? cols[c].trim() : undefined;
    }
    if (obj.vehicle_count !== undefined && obj.vehicle_count !== '') {
      obj.vehicle_count = Number(obj.vehicle_count);
    }
    if (obj.demand !== undefined && obj.demand !== '') {
      obj.demand = Number(obj.demand);
    }
    if (obj.temperature !== undefined && obj.temperature !== '') {
      obj.temperature = Number(obj.temperature);
    }
    if (obj.average_speed !== undefined && obj.average_speed !== '') {
      obj.average_speed = Number(obj.average_speed);
    }
    rows.push(obj);
  }
  return rows;
}

/**
 * Pure validation helper for daily batch readings.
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
      istDate: toIstSlot(dt).dateStr,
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
  static async ingestDailyBatch(rows, { expectedDate = null, nowMs = Date.now() } = {}) {
    if (!Array.isArray(rows) || rows.length === 0) {
      throw new Error('Request body must contain a non-empty readings array.');
    }

    const zones = await ZoneRepository.findAll();
    const zonesByGeohash = new Map(zones.map((z) => [z.geohash, z]));

    const { accepted, rejected } = validateSensorBatch(rows, zonesByGeohash, nowMs);

    if (rejected.length > 0) {
      console.warn(`[SensorService] Quarantined ${rejected.length} invalid daily batch reading(s).`);
      recordQuarantine(rejected);
    }

    let upserted = [];
    const uniqueSlots = new Set();
    const datesSeen = new Set();

    if (accepted.length > 0) {
      for (const item of accepted) {
        uniqueSlots.add(`${item.geohash}:${item.recordedAt}`);
        datesSeen.add(item.istDate);
      }

      upserted = await SensorRepository.upsertBatchReadings(accepted);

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

    const expectedTotal = Math.max(1, zones.length * EXPECTED_SLOTS_PER_DAY);
    const completeness = parseFloat((uniqueSlots.size / expectedTotal).toFixed(4));
    const inputQuality = completeness < DEGRADED_COMPLETENESS_THRESHOLD ? 'degraded' : 'ok';
    if (accepted.length > 0 && inputQuality === 'degraded') {
      console.warn(
        `[SensorService] Daily batch completeness ${(completeness * 100).toFixed(1)}% < 95%; marked input_quality="degraded".`
      );
    }

    return {
      date: expectedDate || Array.from(datesSeen)[0] || null,
      dates_seen: Array.from(datesSeen).sort(),
      expected_slots: expectedTotal,
      unique_slots_ingested: uniqueSlots.size,
      completeness,
      input_quality: inputQuality,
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
