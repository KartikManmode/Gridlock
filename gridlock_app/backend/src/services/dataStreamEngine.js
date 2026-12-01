import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { config } from '../config/env.js';
import { ZoneService } from './zoneService.js';
import { SensorService } from './sensorService.js';
import { ForecastingService } from './forecastingService.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const IST_OFFSET_MS = 5.5 * 60 * 60 * 1000;

/**
 * Convert a JS Date into Asia/Kolkata wall-clock components and the
 * floored 15-minute ISO 8601 timestamp string (+05:30).
 */
export function toIstSlot(date = new Date()) {
  const istWall = new Date(date.getTime() + IST_OFFSET_MS);
  const year = istWall.getUTCFullYear();
  const month = istWall.getUTCMonth() + 1;
  const day = istWall.getUTCDate();
  const hour = istWall.getUTCHours();
  const minute = Math.floor(istWall.getUTCMinutes() / 15) * 15;
  const dow = istWall.getUTCDay(); // 0=Sun..6=Sat

  const pad = (n) => String(n).padStart(2, '0');
  const slotIso = `${year}-${pad(month)}-${pad(day)}T${pad(hour)}:${pad(minute)}:00+05:30`;
  const hhmm = `${pad(hour)}:${pad(minute)}`;
  return { year, month, day, hour, minute, dow, hhmm, slotIso };
}

export class DataStreamEngine {
  static datasetMap = new Map(); // geohash -> Map<"dow:HH:MM", reading>
  static loadedWeek = null;
  static isLoaded = false;
  static streamTimer = null;

  static resolveLatestWeeklyCsv() {
    const weeklyDirs = [
      path.resolve(__dirname, '../../../data/weekly'),
      path.resolve(process.cwd(), 'data/weekly'),
      path.resolve(process.cwd(), 'gridlock_app/data/weekly'),
    ];

    for (const dir of weeklyDirs) {
      if (!fs.existsSync(dir)) continue;
      const indexPath = path.join(dir, '_index.json');
      if (fs.existsSync(indexPath)) {
        try {
          const idx = JSON.parse(fs.readFileSync(indexPath, 'utf8'));
          const syntheticWeeks = (idx.weeks || []).filter((w) => w.synthetic_rows > 0);
          const candidate = syntheticWeeks[syntheticWeeks.length - 1] || (idx.weeks || []).slice(-1)[0];
          if (candidate) {
            const p = path.join(dir, candidate.file);
            if (fs.existsSync(p)) return { path: p, week: candidate.week };
          }
        } catch {
          // Fall through to directory scan
        }
      }

      const files = fs
        .readdirSync(dir)
        .filter((f) => /^\d{4}-W\d{2}\.csv$/.test(f))
        .sort();
      if (files.length > 0) {
        const last = files[files.length - 1];
        return { path: path.join(dir, last), week: last.replace('.csv', '') };
      }
    }
    return null;
  }

  static loadDataset(forceReload = false) {
    if (this.isLoaded && !forceReload) return;

    const latest = this.resolveLatestWeeklyCsv();
    if (!latest) {
      console.warn('[DataStreamEngine] No weekly CSV found under data/weekly/; simulation dataset skipped.');
      return;
    }

    try {
      this.datasetMap.clear();
      const content = fs.readFileSync(latest.path, 'utf8');
      const lines = content.split(/\r?\n/);

      for (let i = 1; i < lines.length; i++) {
        const line = lines[i].trim();
        if (!line) continue;
        const [ts, geohash, demandStr, vehicleCountStr, tempStr, weather] = line.split(',');
        if (!ts || !geohash) continue;

        const demand = parseFloat(demandStr);
        const vehicleCount = parseInt(vehicleCountStr, 10);
        const temp = parseFloat(tempStr) || 26.5;
        if (Number.isNaN(demand)) continue;

        const parsedDate = new Date(ts);
        if (Number.isNaN(parsedDate.getTime())) continue;
        const { dow, hhmm } = toIstSlot(parsedDate);

        if (!this.datasetMap.has(geohash)) {
          this.datasetMap.set(geohash, new Map());
        }
        this.datasetMap.get(geohash).set(`${dow}:${hhmm}`, {
          demand,
          vehicle_count: Number.isNaN(vehicleCount) ? null : vehicleCount,
          temp,
          weather: (weather || 'Sunny').trim(),
        });
      }

      this.loadedWeek = latest.week;
      this.isLoaded = true;
      console.log(
        `[DataStreamEngine] Loaded synthetic simulation week ${latest.week}: ${this.datasetMap.size} geohashes indexed.`
      );
    } catch (err) {
      console.error('[DataStreamEngine] Failed to load weekly dataset:', err.message);
    }
  }

  static getSlotKey(hour, minute, dow = null) {
    const slotMin = Math.floor(minute / 15) * 15;
    const pad = (n) => String(n).padStart(2, '0');
    const hhmm = `${pad(hour)}:${pad(slotMin)}`;
    return dow !== null && dow !== undefined ? `${dow}:${hhmm}` : hhmm;
  }

  static getTrainingReading(geohash, hour, minute, dow = null) {
    this.loadDataset();
    const zoneSlots = this.datasetMap.get(geohash);
    if (!zoneSlots || zoneSlots.size === 0) {
      return { demand: 0.35, temp: 26.5, weather: 'Sunny' };
    }

    const effectiveDow = dow !== null && dow !== undefined ? dow : toIstSlot(new Date()).dow;
    const key = this.getSlotKey(hour, minute, effectiveDow);
    if (zoneSlots.has(key)) {
      return zoneSlots.get(key);
    }

    // Fallback: match HH:MM across any day
    const hhmm = this.getSlotKey(hour, minute, null);
    for (const [k, v] of zoneSlots.entries()) {
      if (k.endsWith(`:${hhmm}`)) return v;
    }

    return zoneSlots.values().next().value;
  }

  /**
   * Plays a single 15-minute slot from the latest synthetic week, date-shifted
   * to the current wall-clock IST timestamp and tagged source='synthetic'.
   */
  static async evaluateAndStreamSlot(targetDate = new Date(), legacyMinute = null) {
    this.loadDataset();
    let effectiveDate = targetDate;
    if (typeof targetDate === 'number') {
      const base = toIstSlot(new Date());
      const min = legacyMinute !== null ? legacyMinute : 0;
      effectiveDate = new Date(`${base.year}-${String(base.month).padStart(2, '0')}-${String(base.day).padStart(2, '0')}T${String(targetDate).padStart(2, '0')}:${String(min).padStart(2, '0')}:00+05:30`);
    }
    const { hour, minute, dow, hhmm, slotIso } = toIstSlot(effectiveDate);
    const zones = await ZoneService.getAllZones();
    const results = [];

    for (const zone of zones) {
      const record = this.getTrainingReading(zone.geohash, hour, minute, dow);
      const capacity = zone.capacity || 2000;
      const vehicleCount =
        record.vehicle_count !== null && record.vehicle_count !== undefined
          ? record.vehicle_count
          : Math.round(record.demand * capacity);
      const speed = Math.max(10, Math.round(65.0 * (1.0 - record.demand * 0.75)));

      await SensorService.ingestReading({
        zone_id: zone.id,
        ts: slotIso,
        vehicle_count: vehicleCount,
        average_speed: speed,
        weather_condition: record.weather,
        temperature: record.temp,
        source: 'synthetic',
      });

      const forecast = await ForecastingService.generateForecast({
        zone_id: zone.id,
        time_window_minutes: 15,
        weather_condition: record.weather,
        temperature: record.temp,
      });

      results.push({
        zone_id: zone.id,
        geohash: zone.geohash,
        junction_name: zone.junction_name,
        slot: hhmm,
        ts: slotIso,
        source: 'synthetic',
        demand: record.demand,
        forecast_volume: forecast.predicted_volume,
        congestion_index: forecast.congestion_index,
      });
    }

    return {
      slot: hhmm,
      ts: slotIso,
      source_week: this.loadedWeek,
      zones_evaluated: results.length,
      timestamp: new Date().toISOString(),
      sample: results[0],
    };
  }

  /**
   * Starts background simulation ONLY when SIMULATION_MODE=true.
   * In production mode, does nothing and waits for real sensors to POST data.
   */
  static startContinuousStream(intervalMs = 60000) {
    if (!config.SIMULATION_MODE) {
      console.log('[DataStreamEngine] SIMULATION_MODE is off (production mode): awaiting real sensor POSTs.');
      return;
    }
    if (this.streamTimer) return;

    this.loadDataset();

    this.streamTimer = setInterval(async () => {
      try {
        await this.evaluateAndStreamSlot(new Date());
      } catch (err) {
        console.error('[DataStreamEngine] Simulation tick error:', err.message);
      }
    }, intervalMs);

    if (this.streamTimer.unref) {
      this.streamTimer.unref();
    }

    console.log(
      `[DataStreamEngine] SIMULATION_MODE=true: replaying ${this.loadedWeek || 'latest'} every ${intervalMs / 1000}s.`
    );
  }

  static stopContinuousStream() {
    if (this.streamTimer) {
      clearInterval(this.streamTimer);
      this.streamTimer = null;
    }
  }
}
