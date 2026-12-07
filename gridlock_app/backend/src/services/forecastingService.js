import { PredictionRepository } from '../repositories/predictionRepository.js';
import { ZoneService } from './zoneService.js';
import { mlClient } from '../ml_client/mlClient.js';
import { DayHistoryExtractor } from './dayHistoryExtractor.js';
import { BaselineFallback } from '../ml_engine/fallback/baselineFallback.js';
import { addDaysIstDateStr, istDateBoundsUtc, toIstSlot } from '../utils/istTime.js';

function assertIsoDateStr(value) {
  if (!value || !/^\d{4}-\d{2}-\d{2}$/.test(`${value}`.trim())) {
    throw new Error(`Invalid date '${value}'; expected YYYY-MM-DD.`);
  }
  return `${value}`.trim();
}

function defaultTomorrowIst() {
  return addDaysIstDateStr(toIstSlot(new Date()).dateStr, 1);
}

function defaultYesterdayIst() {
  return addDaysIstDateStr(toIstSlot(new Date()).dateStr, -1);
}

function normalizeForecastRow(row) {
  const predicted = Number(row.predicted);
  const p10 = Number(row.p10);
  const p90 = Number(row.p90);
  const conf = row.model_confidence !== null && row.model_confidence !== undefined
    ? Number(row.model_confidence)
    : 0.5;
  return {
    id: row.id,
    target_date: row.target_date,
    issued_at: row.issued_at,
    model_version: row.model_version,
    model_source: row.model_source,
    zone_id: row.zone_id,
    geohash: row.geohash,
    junction_name: row.junction_name,
    latitude: row.latitude !== undefined ? Number(row.latitude) : undefined,
    longitude: row.longitude !== undefined ? Number(row.longitude) : undefined,
    capacity: row.capacity !== undefined ? Number(row.capacity) : undefined,
    zone_tier: row.zone_tier,
    slot: Number(row.slot),
    predicted: Number(predicted.toFixed(4)),
    p10: Number(p10.toFixed(4)),
    p90: Number(p90.toFixed(4)),
    congestion_index: Number((predicted * 100).toFixed(2)),
    model_confidence: Number(conf.toFixed(4)),
    is_official: Boolean(row.is_official),
    stale_input: Boolean(row.stale_input),
    input_quality: row.input_quality || 'ok',
    fallback_features_used: Array.isArray(row.fallback_features_used) ? row.fallback_features_used : [],
  };
}

const ML_WARN_THROTTLE_MS = 60000;
let lastMlWarnKey = '';
let lastMlWarnAt = 0;

function logMlFallbackOnce(routeLabel, message) {
  const key = `${routeLabel}:${message}`;
  const now = Date.now();
  if (key !== lastMlWarnKey || now - lastMlWarnAt >= ML_WARN_THROTTLE_MS) {
    lastMlWarnKey = key;
    lastMlWarnAt = now;
    console.warn(`[ML] ${routeLabel} fallback: ${message}`);
  }
}

export class ForecastingService {
  /**
   * Read stored forecast from `daily_forecasts` (never calls ML service).
   */
  static async getStoredDayForecast({ date = null, zone = null } = {}) {
    const targetDate = date ? assertIsoDateStr(date) : defaultTomorrowIst();
    const [rawRows, latestActualsDate, latestForecastMeta] = await Promise.all([
      PredictionRepository.findStoredDayForecasts(targetDate, zone),
      PredictionRepository.getLatestActualsDateIst(),
      PredictionRepository.getLatestOfficialForecastMeta(),
    ]);

    const rows = rawRows.map(normalizeForecastRow);
    const meta = rows[0] || null;
    const staleInput = rows.some((r) => r.stale_input);
    const fallbackFeatures = Array.from(
      new Set(rows.flatMap((r) => r.fallback_features_used || []))
    ).sort();

    return {
      target_date: targetDate,
      count: rows.length,
      found: rows.length > 0,
      is_official: meta ? meta.is_official : null,
      issued_at: meta ? meta.issued_at : null,
      model_version: meta ? meta.model_version : null,
      model_source: meta ? meta.model_source : null,
      stale_input: staleInput,
      input_quality: meta ? meta.input_quality : null,
      fallback_features_used: fallbackFeatures,
      latest_actuals_date: latestActualsDate,
      latest_forecast_date: latestForecastMeta ? latestForecastMeta.target_date : null,
      forecasts: rows,
    };
  }

  /**
   * Read daily evaluation summary + per-slot forecast-vs-actual comparison.
   */
  static async getDayEvaluation({ date = null, zone = null } = {}) {
    const evalDate = date ? assertIsoDateStr(date) : defaultYesterdayIst();
    const bounds = istDateBoundsUtc(evalDate);

    const [summaryRows, slotRows, latestActualsDate] = await Promise.all([
      PredictionRepository.findEvaluationSummaryByDate(evalDate),
      PredictionRepository.findForecastVsActualSlots(evalDate, {
        startUtcIso: bounds.startUtcIso,
        endUtcIso: bounds.endUtcIso,
        zoneFilter: zone,
      }),
      PredictionRepository.getLatestActualsDateIst(),
    ]);

    const perZoneSummary = summaryRows
      .filter((r) => {
        if (!zone) return true;
        const zStr = `${zone}`.trim();
        return /^\d+$/.test(zStr) ? Number(r.zone_id) === parseInt(zStr, 10) : r.geohash === zStr;
      })
      .map((r) => ({
        eval_date: r.eval_date,
        zone_id: Number(r.zone_id),
        geohash: r.geohash,
        junction_name: r.junction_name,
        horizon_bucket: r.horizon_bucket,
        sample_count: Number(r.sample_count),
        mae: Number(r.mae),
        rmse: r.rmse !== null && r.rmse !== undefined ? Number(r.rmse) : null,
        bias: Number(r.bias),
        model_version: r.model_version,
        model_source: r.model_source,
      }));

    let weightedErr = 0;
    let totalSamples = 0;
    for (const s of perZoneSummary) {
      weightedErr += s.mae * s.sample_count;
      totalSamples += s.sample_count;
    }

    const slots = slotRows.map((r) => {
      const predicted = Number(r.predicted);
      const actual = r.actual !== null && r.actual !== undefined ? Number(r.actual) : null;
      return {
        zone_id: Number(r.zone_id),
        geohash: r.geohash,
        junction_name: r.junction_name,
        slot: Number(r.slot),
        predicted: Number(predicted.toFixed(4)),
        p10: Number(Number(r.p10).toFixed(4)),
        p90: Number(Number(r.p90).toFixed(4)),
        actual: actual !== null ? Number(actual.toFixed(4)) : null,
        abs_error: actual !== null ? Number(Math.abs(predicted - actual).toFixed(4)) : null,
        model_version: r.model_version,
        model_source: r.model_source,
      };
    });

    const overallMae =
      totalSamples > 0
        ? Number((weightedErr / totalSamples).toFixed(6))
        : (() => {
            const matched = slots.filter((s) => s.abs_error !== null);
            if (!matched.length) return null;
            return Number(
              (matched.reduce((acc, s) => acc + s.abs_error, 0) / matched.length).toFixed(6)
            );
          })();

    return {
      eval_date: evalDate,
      latest_actuals_date: latestActualsDate,
      overall_mae: overallMae,
      sample_count: totalSamples || slots.filter((s) => s.actual !== null).length,
      per_zone: perZoneSummary,
      slots,
    };
  }

  /**
   * Call ML service live with weather/temperature override; does not store to DB.
   */
  static async whatIfForecast(
    { date = null, target_date = null, zone = null, weather = null, temperature = null, temperatures = null, weathers = null } = {},
    client = mlClient
  ) {
    const targetDate = assertIsoDateStr(date || target_date || defaultTomorrowIst());
    let zoneIdFilter = null;
    if (zone !== null && zone !== undefined && `${zone}`.trim() !== '') {
      if (/^\d+$/.test(`${zone}`.trim())) {
        zoneIdFilter = parseInt(`${zone}`.trim(), 10);
      } else {
        const allZones = await ZoneService.getAllZones();
        const found = allZones.find((z) => z.geohash === `${zone}`.trim());
        if (!found) {
          throw new Error(`Unknown zone '${zone}'.`);
        }
        zoneIdFilter = found.id;
      }
    }

    const history = await DayHistoryExtractor.extractForTargetDay(targetDate, zoneIdFilter);
    if (!history.zones.length) {
      throw new Error('No matching zones available for what-if forecast.');
    }

    const mlPayload = {
      target_date: targetDate,
      zones: history.zones.map((z) => ({
        zone_id: z.zone_id,
        geohash: z.geohash,
        day_d_values: z.day_d_values,
        day_d_minus_6_values: z.day_d_minus_6_values,
        ...(weather !== null && weather !== undefined ? { weather } : {}),
        ...(temperature !== null && temperature !== undefined ? { temperature: Number(temperature) } : {}),
        ...(Array.isArray(temperatures) ? { temperatures } : {}),
        ...(Array.isArray(weathers) ? { weathers } : {}),
      })),
    };

    const mlResp = await client.forecastDay(mlPayload);
    const zoneById = new Map(history.zones.map((z) => [z.zone_id, z]));

    const forecasts = [];
    for (const zRes of mlResp.results || []) {
      const zMeta = zoneById.get(zRes.zone_id) || {};
      for (const pt of zRes.points || []) {
        forecasts.push({
          target_date: mlResp.target_date,
          issued_at: mlResp.issued_at,
          model_version: mlResp.model_version,
          model_source: mlResp.model_source,
          zone_id: zRes.zone_id,
          geohash: zRes.geohash,
          junction_name: zMeta.junction_name,
          slot: pt.slot,
          predicted: pt.predicted,
          p10: pt.p10,
          p90: pt.p90,
          congestion_index: pt.congestion_index,
          model_confidence: pt.model_confidence,
          expert_breakdown: pt.expert_breakdown,
          fallback_features_used: pt.fallback_features_used || [],
          is_official: false,
          what_if: true,
        });
      }
    }

    return {
      target_date: targetDate,
      what_if: true,
      stored: false,
      excluded_from_evaluation: true,
      stale_input: history.stale_input,
      model_version: mlResp.model_version,
      model_source: mlResp.model_source,
      issued_at: mlResp.issued_at,
      fallback_features_used: mlResp.fallback_features_used || [],
      count: forecasts.length,
      forecasts,
    };
  }

  /**
   * Role-protected re-forecast that issues NON-official rows (`is_official = FALSE`).
   * Never overwrites or modifies existing official forecasts.
   */
  static async regenerateDayForecast({ date = null, target_date = null, zone = null } = {}, client = mlClient) {
    const targetDate = assertIsoDateStr(date || target_date || defaultTomorrowIst());
    let zoneIdFilter = null;
    if (zone !== null && zone !== undefined && `${zone}`.trim() !== '') {
      if (/^\d+$/.test(`${zone}`.trim())) {
        zoneIdFilter = parseInt(`${zone}`.trim(), 10);
      } else {
        const allZones = await ZoneService.getAllZones();
        const found = allZones.find((z) => z.geohash === `${zone}`.trim());
        if (!found) {
          throw new Error(`Unknown zone '${zone}'.`);
        }
        zoneIdFilter = found.id;
      }
    }

    const history = await DayHistoryExtractor.extractForTargetDay(targetDate, zoneIdFilter);
    if (!history.zones.length) {
      throw new Error('No matching zones available for forecast regeneration.');
    }

    const issuedAt = new Date().toISOString();
    let rowsToStore = [];
    let modelVersion;
    let modelSource;
    let fallbackFeatures = [];
    let warning = null;

    try {
      const mlResp = await client.forecastDay({
        target_date: targetDate,
        zones: history.zones.map((z) => ({
          zone_id: z.zone_id,
          geohash: z.geohash,
          day_d_values: z.day_d_values,
          day_d_minus_6_values: z.day_d_minus_6_values,
        })),
      });
      modelVersion = mlResp.model_version;
      modelSource = mlResp.model_source || 'trained';
      fallbackFeatures = mlResp.fallback_features_used || [];
      for (const zRes of mlResp.results || []) {
        for (const pt of zRes.points || []) {
          rowsToStore.push({
            targetDate,
            issuedAt: mlResp.issued_at || issuedAt,
            modelVersion,
            modelSource,
            zoneId: zRes.zone_id,
            geohash: zRes.geohash,
            slot: pt.slot,
            predicted: pt.predicted,
            p10: pt.p10,
            p90: pt.p90,
            modelConfidence: pt.model_confidence,
            staleInput: history.stale_input,
            inputQuality: history.stale_input ? 'degraded' : 'ok',
            fallbackFeaturesUsed: pt.fallback_features_used || [],
          });
        }
      }
    } catch (err) {
      warning = `ML service unreachable (${err.message}); stored non-official forecast with model_source='fallback_baseline'.`;
      logMlFallbackOnce('POST /forecast/day', err.message);
      modelVersion = BaselineFallback.VERSION;
      modelSource = BaselineFallback.SOURCE;
      fallbackFeatures = ['ml_service_unreachable'];
      for (const z of history.zones) {
        for (let slot = 0; slot < 96; slot++) {
          const fb = BaselineFallback.predictSlot({
            lag7d: z.day_d_minus_6_values[slot] ?? null,
            lag24h: z.day_d_values[slot] ?? null,
          });
          rowsToStore.push({
            targetDate,
            issuedAt,
            modelVersion,
            modelSource,
            zoneId: z.zone_id,
            geohash: z.geohash,
            slot,
            predicted: fb.predicted,
            p10: fb.p10,
            p90: fb.p90,
            modelConfidence: fb.model_confidence,
            staleInput: history.stale_input,
            inputQuality: history.stale_input ? 'degraded' : 'ok',
            fallbackFeaturesUsed: ['ml_service_unreachable'],
          });
        }
      }
    }

    const inserted = await PredictionRepository.insertDailyForecasts(rowsToStore, { isOfficial: false });
    return {
      target_date: targetDate,
      is_official: false,
      inserted_count: inserted.length,
      model_version: modelVersion,
      model_source: modelSource,
      stale_input: history.stale_input,
      fallback_features_used: fallbackFeatures,
      issued_at: issuedAt,
      ...(warning ? { warning } : {}),
    };
  }

  static async getModelInfo(client = mlClient) {
    try {
      const info = await client.getModelInfo();
      return {
        model_source: 'trained',
        ...info,
      };
    } catch (err) {
      logMlFallbackOnce('GET /model/info', err.message);
      return {
        model_source: BaselineFallback.SOURCE,
        model_version: BaselineFallback.VERSION,
        loaded: false,
        provisional: true,
        synthetic_only: false,
        labels: ['fallback-baseline'],
        weeks_trained: 0,
        weeks_used: [],
        source_mix: {},
        active_experts: [],
        blend_weights: {},
        post_processor_flags: {},
        metrics_summary: {},
        drift_status: { drift_detected: false, consecutive_drift_days: 0 },
        last_daily_run_at: null,
        last_weekly_run_at: null,
        last_promotion: null,
        stale_pipeline_warning: true,
        stale_pipeline_reason: `ML service unreachable: ${err.message}`,
        error: err.message,
      };
    }
  }
}
