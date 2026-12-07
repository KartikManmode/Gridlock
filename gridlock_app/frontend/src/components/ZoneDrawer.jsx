import { useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  ArrowUpRight,
  CloudRain,
  Info,
  ShieldCheck,
  TrendingUp,
  X,
} from 'lucide-react';
import {
  Area,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  fetchDayEvaluation,
  fetchWhatIfForecast,
  formatSlotTime,
} from '../services/api';
import { getCongestionColor } from '../utils/geohash';

const WEATHER_OPTIONS = ['', 'Sunny', 'Rain', 'Fog'];

export const ZoneDrawer = ({
  zone,
  selectedDate,
  evalDate,
  slotIndex,
  zoneForecastSlots = [],
  dayForecastMeta = null,
  modelInfo = null,
  currentRole = 'citizen',
  onClose,
  onReportIncidentForZone,
}) => {
  const isStaff = currentRole === 'operator' || currentRole === 'admin';
  const [zoneEvalSlots, setZoneEvalSlots] = useState([]);
  const [zoneEvalMae, setZoneEvalMae] = useState(null);

  const [whatIfWeather, setWhatIfWeather] = useState('');
  const [whatIfTemp, setWhatIfTemp] = useState('');
  const [whatIfSlots, setWhatIfSlots] = useState(null);
  const [whatIfError, setWhatIfError] = useState('');
  const [whatIfLoading, setWhatIfLoading] = useState(false);

  useEffect(() => {
    setWhatIfSlots(null);
    setWhatIfError('');
  }, [zone?.id, selectedDate]);

  useEffect(() => {
    if (!zone) return;
    fetchDayEvaluation(evalDate, zone.id)
      .then((res) => {
        setZoneEvalSlots(res?.slots || []);
        setZoneEvalMae(res?.overall_mae ?? null);
      })
      .catch(() => {
        setZoneEvalSlots([]);
        setZoneEvalMae(null);
      });
  }, [zone?.id, evalDate]);

  const slotEvalMap = useMemo(() => {
    const m = new Map();
    for (const s of zoneEvalSlots) {
      m.set(Number(s.slot), s);
    }
    return m;
  }, [zoneEvalSlots]);

  const whatIfMap = useMemo(() => {
    const m = new Map();
    if (Array.isArray(whatIfSlots)) {
      for (const s of whatIfSlots) {
        m.set(Number(s.slot), s);
      }
    }
    return m;
  }, [whatIfSlots]);

  const slotForecastMap = useMemo(() => {
    const m = new Map();
    for (const s of zoneForecastSlots) {
      m.set(Number(s.slot), s);
    }
    return m;
  }, [zoneForecastSlots]);

  const chartData = useMemo(() => {
    const pts = [];
    for (let slot = 0; slot < 96; slot++) {
      const f = slotForecastMap.get(slot);
      const ev = slotEvalMap.get(slot);
      const wi = whatIfMap.get(slot);
      const p10Pct = f ? Number((f.p10 * 100).toFixed(1)) : null;
      const p90Pct = f ? Number((f.p90 * 100).toFixed(1)) : null;
      pts.push({
        slot,
        time: formatSlotTime(slot),
        Predicted: f ? Number((f.predicted * 100).toFixed(1)) : null,
        p10: p10Pct,
        p90Range: p10Pct !== null && p90Pct !== null ? [p10Pct, p90Pct] : null,
        p90: p90Pct,
        Observed: ev && ev.actual !== null && ev.actual !== undefined ? Number((ev.actual * 100).toFixed(1)) : null,
        WhatIf: wi ? Number((wi.predicted * 100).toFixed(1)) : null,
      });
    }
    return pts;
  }, [slotForecastMap, slotEvalMap, whatIfMap]);

  if (!zone) return null;

  const activeSlotRow = slotForecastMap.get(slotIndex) || null;
  const activeWhatIfRow = whatIfMap.get(slotIndex) || null;
  const effectiveSource = activeSlotRow?.model_source || dayForecastMeta?.model_source || modelInfo?.model_source;
  const isFallback = effectiveSource === 'fallback_baseline';
  const isProvisional = Boolean(modelInfo?.provisional);
  const isSyntheticOnly = Boolean(modelInfo?.synthetic_only);
  const isStaleInput = Boolean(activeSlotRow?.stale_input || dayForecastMeta?.stale_input);
  const isDegradedInput = dayForecastMeta?.input_quality === 'degraded';
  const isDrift = Boolean(modelInfo?.drift_status?.drift_detected);

  const predictedPct = activeSlotRow ? activeSlotRow.congestion_index : null;
  let effectiveLevel = zone.current_congestion_level;
  if (activeSlotRow) {
    if (activeSlotRow.predicted >= 0.75) effectiveLevel = 'SEVERE';
    else if (activeSlotRow.predicted >= 0.55) effectiveLevel = 'HIGH';
    else if (activeSlotRow.predicted >= 0.35) effectiveLevel = 'MEDIUM';
    else effectiveLevel = 'LOW';
  }
  const colors = getCongestionColor(effectiveLevel);

  const blendMetrics = modelInfo?.metrics_summary?.blend;
  const bestBaseline = modelInfo?.metrics_summary?.zone_dow_slot_mean;

  const handleRunWhatIf = async (e) => {
    e.preventDefault();
    setWhatIfLoading(true);
    setWhatIfError('');
    try {
      const res = await fetchWhatIfForecast({
        date: selectedDate,
        zone: zone.id,
        weather: whatIfWeather || null,
        temperature: whatIfTemp,
      });
      setWhatIfSlots(res.forecasts || []);
    } catch (err) {
      setWhatIfError(err.message);
      setWhatIfSlots(null);
    } finally {
      setWhatIfLoading(false);
    }
  };

  return (
    <div className="absolute top-16 right-0 w-[26rem] max-w-full h-[calc(100%-4rem)] bg-slate-900/95 border-l border-slate-800 shadow-2xl backdrop-blur-xl z-20 flex flex-col p-5 overflow-y-auto">
      {/* Header */}
      <div className="flex items-start justify-between pb-3.5 border-b border-slate-800">
        <div>
          <h2 className="text-base font-bold text-white tracking-tight">{zone.junction_name}</h2>
          <div className="flex items-center flex-wrap gap-1.5 mt-1.5">
            <span className="font-mono text-xs px-1.5 py-0.5 rounded bg-slate-800 text-sky-400 font-semibold">
              {zone.geohash}
            </span>
            <span className="text-xs text-slate-400">{zone.zone_tier || 'Core City'}</span>
            <span
              className={`px-1.5 py-0.5 rounded text-[10px] font-semibold border ${
                isFallback
                  ? 'bg-amber-500/20 border-amber-500/40 text-amber-300'
                  : 'bg-emerald-500/15 border-emerald-500/30 text-emerald-300'
              }`}
            >
              {isFallback ? 'fallback_baseline' : 'trained'}
            </span>
            {isProvisional && (
              <span className="px-1.5 py-0.5 rounded bg-indigo-500/20 border border-indigo-500/40 text-indigo-300 text-[10px] font-semibold">
                provisional
              </span>
            )}
            {isSyntheticOnly && (
              <span className="px-1.5 py-0.5 rounded bg-slate-700/70 border border-slate-600 text-slate-200 text-[10px] font-semibold">
                synthetic-only
              </span>
            )}
          </div>
        </div>
        <button
          onClick={onClose}
          className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors cursor-pointer"
        >
          <X className="w-5 h-5" />
        </button>
      </div>

      {/* Warnings */}
      {(isStaleInput || isDegradedInput || isDrift) && (
        <div className="mt-3 p-2.5 rounded-xl bg-amber-500/15 border border-amber-500/40 text-[11px] text-amber-200 space-y-1">
          {isStaleInput && (
            <div className="flex items-center space-x-1.5 font-semibold">
              <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
              <span>stale_input: Missing Day-D readings; forecast relies on slot_profile / lag_7d.</span>
            </div>
          )}
          {isDegradedInput && !isStaleInput && (
            <div className="flex items-center space-x-1.5 font-semibold">
              <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
              <span>input_quality=degraded (&lt;95% of Day-D slots ingested).</span>
            </div>
          )}
          {isDrift && (
            <div className="flex items-center space-x-1.5 font-semibold text-rose-300">
              <AlertTriangle className="w-3.5 h-3.5 text-rose-400 shrink-0" />
              <span>Drift flag active: 3+ days MAE exceeded 1.5x validation MAE.</span>
            </div>
          )}
        </div>
      )}

      {/* KPI Cards */}
      <div className="grid grid-cols-2 gap-3 my-3.5">
        <div className="p-3 rounded-xl bg-slate-950/70 border border-slate-800">
          <div className="text-[11px] font-medium text-slate-400">
            Slot {formatSlotTime(slotIndex)} IST
          </div>
          <div className="flex items-baseline space-x-2 mt-1">
            <span className="text-sm font-bold font-mono text-white">
              {predictedPct !== null ? `${predictedPct.toFixed(1)}%` : 'No Forecast'}
            </span>
            <span
              className="text-xs font-bold"
              style={{ color: colors.hex }}
            >
              {effectiveLevel}
            </span>
          </div>
          {activeWhatIfRow && (
            <div className="text-[10px] font-mono text-amber-300 mt-0.5">
              What-If: {(activeWhatIfRow.predicted * 100).toFixed(1)}%
              {predictedPct !== null && (
                <>
                  {' '}(
                  {activeWhatIfRow.predicted * 100 - predictedPct >= 0 ? '+' : ''}
                  {(activeWhatIfRow.predicted * 100 - predictedPct).toFixed(1)}%)
                </>
              )}
            </div>
          )}
          {dayForecastMeta?.target_date && (
            <div className="text-[10px] font-mono text-slate-500 mt-0.5">
              Target: {dayForecastMeta.target_date}
            </div>
          )}
        </div>

        <div className="p-3 rounded-xl bg-slate-950/70 border border-slate-800">
          <div className="text-[11px] font-medium text-slate-400">Interval (P10–P90)</div>
          <div className="flex items-center space-x-1 mt-1 font-mono font-bold text-sky-400 text-sm">
            <ShieldCheck className="w-4 h-4 text-sky-400" />
            <span>
              {activeSlotRow ? `${(activeSlotRow.model_confidence * 100).toFixed(1)}%` : '--'}
            </span>
          </div>
          {activeSlotRow && (
            <div className="text-[10px] font-mono text-slate-400 mt-0.5">
              {(activeSlotRow.p10 * 100).toFixed(0)}% – {(activeSlotRow.p90 * 100).toFixed(0)}%
            </div>
          )}
        </div>
      </div>

      {/* 96-Slot Curve with P10-P90 Band & Observed Comparison */}
      <div className="my-1.5 p-3.5 rounded-xl bg-slate-950/60 border border-slate-800/90">
        <div className="flex items-center justify-between mb-2">
          <div className="flex items-center space-x-1.5">
            <TrendingUp className="w-4 h-4 text-sky-400" />
            <span className="text-xs font-semibold text-slate-200">96-Slot Day Curve (P10–P90)</span>
          </div>
          {zoneEvalMae !== null && (
            <span className="text-[10px] font-mono text-emerald-400">
              {evalDate} MAE: {zoneEvalMae.toFixed(4)}
            </span>
          )}
        </div>

        <div className="h-44 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={chartData} margin={{ top: 5, right: 4, left: -24, bottom: 0 }}>
              <XAxis dataKey="time" stroke="#64748b" fontSize={9} tickLine={false} interval={15} />
              <YAxis stroke="#64748b" fontSize={9} tickLine={false} domain={[0, 100]} />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0f172a',
                  borderColor: '#334155',
                  borderRadius: '8px',
                  fontSize: '11px',
                }}
                formatter={(val, name) => {
                  if (Array.isArray(val)) return [`${val[0]}% – ${val[1]}%`, 'P10–P90'];
                  return val !== null ? [`${val}%`, name] : ['—', name];
                }}
              />
              <Area
                type="monotone"
                dataKey="p90Range"
                stroke="none"
                fill="#38bdf8"
                fillOpacity={0.16}
                name="P10–P90"
              />
              <Line
                type="monotone"
                dataKey="Predicted"
                stroke="#38bdf8"
                strokeWidth={2}
                dot={false}
              />
              <Line
                type="monotone"
                dataKey="Observed"
                stroke="#22c55e"
                strokeWidth={1.5}
                strokeDasharray="3 3"
                dot={false}
              />
              {whatIfSlots && (
                <Line
                  type="monotone"
                  dataKey="WhatIf"
                  stroke="#f59e0b"
                  strokeWidth={2}
                  strokeDasharray="4 2"
                  dot={false}
                />
              )}
            </ComposedChart>
          </ResponsiveContainer>
        </div>

        <div className="flex flex-wrap items-center gap-3 mt-2 text-[10px] text-slate-400">
          <span className="flex items-center space-x-1 text-sky-400">
            <span className="w-2.5 h-0.5 bg-sky-400" />
            <span>Forecast ({selectedDate})</span>
          </span>
          <span className="flex items-center space-x-1 text-sky-300">
            <span className="w-2.5 h-2 bg-sky-400/25 rounded-sm" />
            <span>P10–P90 Band</span>
          </span>
          <span className="flex items-center space-x-1 text-emerald-400">
            <span className="w-2.5 h-0.5 bg-emerald-400" />
            <span>Actual ({evalDate})</span>
          </span>
          {whatIfSlots && (
            <span className="flex items-center space-x-1 text-amber-400">
              <span className="w-2.5 h-0.5 bg-amber-400" />
              <span>What-If</span>
            </span>
          )}
        </div>
      </div>

      {/* Weather What-If Selector */}
      <form
        onSubmit={handleRunWhatIf}
        className="my-2 p-3 rounded-xl bg-slate-950/70 border border-slate-800 space-y-2 text-xs"
      >
        <div className="flex items-center justify-between">
          <span className="flex items-center space-x-1.5 font-semibold text-slate-200">
            <CloudRain className="w-3.5 h-3.5 text-amber-400" />
            <span>Weather What-If Simulator</span>
          </span>
          <span className="text-[10px] text-slate-500">On-demand ML (not stored)</span>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <select
            value={whatIfWeather}
            onChange={(e) => setWhatIfWeather(e.target.value)}
            aria-label="What-if weather condition"
            className="px-2 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-white text-xs"
          >
            {WEATHER_OPTIONS.map((w) => (
              <option key={w || 'clim'} value={w}>
                {w || 'Climatology (Default)'}
              </option>
            ))}
          </select>

          <input
            type="number"
            step="0.5"
            min="-5"
            max="50"
            placeholder="Temp °C (optional)"
            value={whatIfTemp}
            onChange={(e) => setWhatIfTemp(e.target.value)}
            className="px-2 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-white font-mono text-xs"
          />
        </div>

        <div className="flex items-center justify-between gap-2">
          <button
            type="submit"
            disabled={whatIfLoading}
            className="px-3 py-1.5 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 font-semibold text-xs cursor-pointer disabled:opacity-50"
          >
            {whatIfLoading ? 'Simulating...' : 'Run Weather What-If'}
          </button>
          {whatIfSlots && (
            <button
              type="button"
              onClick={() => setWhatIfSlots(null)}
              className="text-[11px] text-slate-400 hover:text-white cursor-pointer"
            >
              Clear What-If
            </button>
          )}
        </div>

        {whatIfError && <p className="text-[11px] text-rose-400">{whatIfError}</p>}
      </form>

      {/* Staff Model Telemetry */}
      {isStaff && (
        <div className="p-3 rounded-xl bg-slate-950/70 border border-slate-800/90 my-1.5 text-xs space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <span className="font-semibold text-slate-200 text-[11px] uppercase tracking-wider">
              {activeSlotRow?.model_version || modelInfo?.model_version || 'No Active Model'}
            </span>
            {blendMetrics && (
              <span className="text-[10px] font-mono text-sky-400">
                Blend MAE {blendMetrics.mae?.toFixed(4)}
                {bestBaseline ? ` (Baseline ${bestBaseline.mae?.toFixed(4)})` : ''}
              </span>
            )}
          </div>

          {modelInfo?.blend_weights && (
            <div className="text-[10px] font-mono text-slate-400">
              Weights:{' '}
              {Object.entries(modelInfo.blend_weights)
                .map(([k, v]) => `${k}=${Math.round(v * 100)}%`)
                .join(' · ')}
            </div>
          )}

          {dayForecastMeta?.fallback_features_used?.length > 0 && (
            <div className="flex items-start space-x-1.5 text-[10px] text-amber-300 pt-1">
              <Info className="w-3.5 h-3.5 shrink-0 mt-0.5" />
              <span>Fallbacks: {dayForecastMeta.fallback_features_used.join(', ')}</span>
            </div>
          )}
        </div>
      )}

      {!isStaff && (
        <div className="p-3 rounded-xl bg-emerald-500/10 border border-emerald-500/30 my-1.5 text-xs space-y-1">
          <div className="flex items-center space-x-1.5 text-emerald-400 font-semibold">
            <AlertCircle className="w-4 h-4" />
            <span>Commuter Advisory ({selectedDate})</span>
          </div>
          <p className="text-[11px] text-slate-300 leading-relaxed">
            {effectiveLevel === 'SEVERE' || effectiveLevel === 'HIGH'
              ? `Heavy congestion forecast around ${zone.junction_name} at ${formatSlotTime(slotIndex)} IST. Consider alternate routes or metro transit.`
              : `Normal traffic expected around ${zone.junction_name} at ${formatSlotTime(slotIndex)} IST.`}
          </p>
        </div>
      )}

      {/* Action Footer */}
      <div className="mt-auto pt-3 border-t border-slate-800">
        <button
          onClick={() => onReportIncidentForZone(zone)}
          className="w-full py-2.5 rounded-xl bg-rose-600 hover:bg-rose-500 text-white font-semibold text-xs flex items-center justify-center space-x-2 shadow-lg shadow-rose-600/20 transition-all cursor-pointer"
        >
          <span>Flag Violation in this Zone</span>
          <ArrowUpRight className="w-4 h-4" />
        </button>
      </div>
    </div>
  );
};
