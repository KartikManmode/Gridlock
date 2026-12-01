import { SensorRepository } from '../repositories/sensorRepository.js';
import { IncidentRepository } from '../repositories/incidentRepository.js';
import { ZoneService } from './zoneService.js';
import { toIstSlot } from './dataStreamEngine.js';

const SLOT_MS = 15 * 60 * 1000;
const DAY_MS = 24 * 60 * 60 * 1000;
const WEEK_MS = 7 * DAY_MS;

function clampDemand(val) {
  return Math.max(0.0, Math.min(1.0, val));
}

/**
 * Align an observed record list to 15-minute slot timestamps using ±7 min matching.
 */
function buildSlotDemandMap(records, capacity) {
  const map = new Map();
  for (const r of records) {
    const ms = new Date(r.recorded_at).getTime();
    if (Number.isNaN(ms)) continue;
    const roundedMs = Math.round(ms / SLOT_MS) * SLOT_MS;
    map.set(roundedMs, {
      demand: clampDemand(r.vehicle_count / capacity),
      weather: r.weather_condition,
      temperature: r.temperature,
    });
  }
  return map;
}

export class LagExtractor {
  /**
   * Query timestamp-aligned lags for a target forecast:
   * - lags_15m: up to 4 readings at [asOf, asOf-15m, asOf-30m, asOf-45m]
   * - lag_24h: reading at targetDt - 24h (null if missing; never rolling mean)
   * - lag_7d: reading at targetDt - 7d (null if missing)
   * Also returns fallbackFeatures compatible with FallbackMLEngine (IST hour/minute).
   */
  static async extractFeaturesForForecast(
    zoneId,
    asOfDt,
    targetDt,
    weather = null,
    temperature = null
  ) {
    const zone = await ZoneService.getZoneMetadata(zoneId);
    const capacity = Math.max(1, zone.capacity || 2000);

    const asOf = asOfDt instanceof Date ? asOfDt : new Date(asOfDt);
    const target = targetDt instanceof Date ? targetDt : new Date(targetDt);
    const asOfIso = asOf.toISOString();
    const lag24hIso = new Date(target.getTime() - DAY_MS).toISOString();
    const lag7dIso = new Date(target.getTime() - WEEK_MS).toISOString();

    const [recentRecords, rec24h, rec7d, activeIncidents] = await Promise.all([
      SensorRepository.findRecentBefore(zoneId, asOfIso, 4),
      SensorRepository.findClosestAtTimestamp(zoneId, lag24hIso),
      SensorRepository.findClosestAtTimestamp(zoneId, lag7dIso),
      IncidentRepository.findActiveByZone(zoneId),
    ]);

    const lags15m = recentRecords.map((r) => clampDemand(r.vehicle_count / capacity));
    const lag24h = rec24h ? clampDemand(rec24h.vehicle_count / capacity) : null;
    const lag7d = rec7d ? clampDemand(rec7d.vehicle_count / capacity) : null;

    const latestObs = recentRecords[0] || null;
    const resolvedWeather = weather || (latestObs && latestObs.weather_condition) || 'Sunny';
    const resolvedTemp =
      temperature !== null && temperature !== undefined
        ? Number(temperature)
        : latestObs && latestObs.temperature !== null && latestObs.temperature !== undefined
        ? Number(latestObs.temperature)
        : 26.5;

    const istTarget = toIstSlot(target);
    const lag15m = lags15m.length > 0 ? lags15m[0] : 0.35;
    const lag30m = lags15m.length > 1 ? lags15m[1] : lag15m;
    const rollingMean =
      lags15m.length > 0
        ? lags15m.reduce((acc, v) => acc + v, 0) / lags15m.length
        : 0.35;

    return {
      zone,
      mlPayload: {
        zone_id: zoneId,
        geohash: zone.geohash,
        as_of_ts: asOfIso,
        target_ts: target.toISOString(),
        lags_15m: lags15m,
        lag_24h: lag24h,
        lag_7d: lag7d,
        temperature: resolvedTemp,
        weather: resolvedWeather,
      },
      fallbackVector: {
        zone_id: zoneId,
        geohash: zone.geohash,
        latitude: zone.latitude,
        longitude: zone.longitude,
        capacity,
        zone_tier: zone.zone_tier || 'Core City',
        hour: istTarget.hour,
        minute: istTarget.minute,
        lag_15m_demand: lag15m,
        lag_30m_demand: lag30m,
        lag_24h_demand: lag24h !== null ? lag24h : lag7d !== null ? lag7d : lag15m,
        rolling_mean_demand: rollingMean,
        weather_condition: resolvedWeather,
        temperature: resolvedTemp,
        active_incidents: activeIncidents.length,
        is_artery: capacity >= 2000,
      },
    };
  }

  /**
   * Extract rollout history (last 4 lags + aligned 24h & 7d series) for 96-slot rollout.
   */
  static async extractRolloutSeries(zoneId, asOfDt, horizonSlots = 96) {
    const zone = await ZoneService.getZoneMetadata(zoneId);
    const capacity = Math.max(1, zone.capacity || 2000);
    const asOf = asOfDt instanceof Date ? asOfDt : new Date(asOfDt);
    const asOfRoundedMs = Math.floor(asOf.getTime() / SLOT_MS) * SLOT_MS;

    const start8dIso = new Date(asOfRoundedMs - WEEK_MS - DAY_MS).toISOString();
    const endIso = new Date(asOfRoundedMs + SLOT_MS).toISOString();

    const [recentRecords, windowRecords] = await Promise.all([
      SensorRepository.findRecentBefore(zoneId, asOf.toISOString(), 4),
      SensorRepository.findWindowByZone(zoneId, start8dIso, endIso),
    ]);

    const lags15m = recentRecords.map((r) => clampDemand(r.vehicle_count / capacity));
    const slotMap = buildSlotDemandMap(windowRecords, capacity);

    const lag24hSeries = [];
    const lag7dSeries = [];
    const observedSeries = [];

    for (let step = 1; step <= horizonSlots; step++) {
      const targetMs = asOfRoundedMs + step * SLOT_MS;
      const d24 = slotMap.get(targetMs - DAY_MS);
      const d7 = slotMap.get(targetMs - WEEK_MS);
      lag24hSeries.push(d24 ? d24.demand : null);
      lag7dSeries.push(d7 ? d7.demand : null);
      observedSeries.push(d24 ? d24.demand : d7 ? d7.demand : null);
    }

    const latestObs = recentRecords[0] || null;
    return {
      zone,
      asOfIso: new Date(asOfRoundedMs).toISOString(),
      lags15m,
      lag24hSeries,
      lag7dSeries,
      observedSeries,
      slotMap,
      temperature:
        latestObs && latestObs.temperature !== null && latestObs.temperature !== undefined
          ? Number(latestObs.temperature)
          : 26.5,
      weather: (latestObs && latestObs.weather_condition) || 'Sunny',
    };
  }

  /**
   * Backwards-compatible wrapper returning fallbackVector.
   */
  static async buildFeatureVector(zoneId, targetDt, weather = 'Sunny', temperature = 26.5) {
    const asOf = new Date((targetDt instanceof Date ? targetDt : new Date(targetDt)).getTime() - SLOT_MS);
    const { fallbackVector } = await this.extractFeaturesForForecast(
      zoneId,
      asOf,
      targetDt,
      weather,
      temperature
    );
    return fallbackVector;
  }
}
