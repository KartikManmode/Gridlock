import { useEffect, useState } from 'react';
import { X, TrendingUp, ShieldCheck, AlertTriangle, AlertCircle, ArrowUpRight, Info } from 'lucide-react';
import { AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts';
import { fetchForecast, fetchModelInfo, fetchZoneSeries } from '../services/api';
import { getCongestionColor } from '../utils/geohash';

export const ZoneDrawer = ({ zone, currentRole = 'citizen', onClose, onReportIncidentForZone }) => {
  const isStaff = currentRole === 'operator' || currentRole === 'admin';
  const [forecast, setForecast] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [chartData, setChartData] = useState([]);
  const [seriesMeta, setSeriesMeta] = useState(null);

  useEffect(() => {
    if (!zone) return;

    fetchForecast(zone.id, 1).then((res) => setForecast(res));
    fetchModelInfo().then((info) => setModelInfo(info));
    fetchZoneSeries(zone.id).then((res) => {
      if (res && Array.isArray(res.points)) {
        setChartData(res.points);
        setSeriesMeta({ model_source: res.model_source, model_version: res.model_version });
      }
    });
  }, [zone]);

  if (!zone) return null;

  const colors = getCongestionColor(zone.current_congestion_level);
  const effectiveSource = forecast?.model_source || seriesMeta?.model_source || modelInfo?.model_source;
  const isFallback = effectiveSource && effectiveSource !== 'trained';
  const blendMetrics = modelInfo?.metrics_summary?.blend;
  const labels = modelInfo?.labels || [];

  const expertEntries = [
    { key: 'signal', label: 'Signal (Neural+GBDT)', color: 'bg-sky-500' },
    { key: 'spatial', label: 'Spatial (Fourier+GBDT)', color: 'bg-indigo-500' },
    { key: 'shock', label: 'Shock (Huber+Jitter)', color: 'bg-rose-500' },
    { key: 'oracle', label: 'Oracle (Lag-7d/Profile)', color: 'bg-emerald-500' },
  ];

  return (
    <div className="absolute top-16 right-0 w-96 h-[calc(100%-4rem)] bg-slate-900/95 border-l border-slate-800 shadow-2xl backdrop-blur-xl z-20 flex flex-col p-5 overflow-y-auto">
      {/* Header */}
      <div className="flex items-start justify-between pb-4 border-b border-slate-800">
        <div>
          <div className="flex items-center space-x-2">
            <h2 className="text-base font-bold text-white tracking-tight">{zone.junction_name}</h2>
          </div>
          <div className="flex items-center flex-wrap gap-1.5 mt-1">
            <span className="font-mono text-xs px-1.5 py-0.5 rounded bg-slate-800 text-sky-400 font-semibold">
              {zone.geohash}
            </span>
            <span className="text-xs text-slate-400">{zone.zone_tier || 'Core City'}</span>
            {isFallback && (
              <span className="inline-flex items-center space-x-1 px-1.5 py-0.5 rounded bg-amber-500/20 border border-amber-500/40 text-amber-300 text-[10px] font-semibold">
                <AlertTriangle className="w-3 h-3" />
                <span>Fallback model</span>
              </span>
            )}
          </div>
        </div>
        <button
          onClick={onClose}
          className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors"
        >
          <X className="w-5 h-5" />
        </button>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-2 gap-3 my-4">
        <div className="p-3 rounded-xl bg-slate-950/70 border border-slate-800">
          <div className="text-[11px] font-medium text-slate-400">Congestion Level</div>
          <div className="flex items-center space-x-1.5 mt-1">
            <span className={`text-sm font-bold ${colors.hex === '#dc2626' ? 'text-red-400' : colors.hex === '#f97316' ? 'text-orange-400' : colors.hex === '#eab308' ? 'text-yellow-400' : 'text-emerald-400'}`}>
              {zone.current_congestion_level}
            </span>
          </div>
        </div>

        <div className="p-3 rounded-xl bg-slate-950/70 border border-slate-800">
          <div className="text-[11px] font-medium text-slate-400">Interval Confidence</div>
          <div className="flex items-center space-x-1 mt-1 font-mono font-bold text-sky-400 text-sm">
            <ShieldCheck className="w-4 h-4 text-sky-400" />
            <span>{forecast ? `${(forecast.model_confidence * 100).toFixed(1)}%` : '--'}</span>
          </div>
          {forecast?.p10 !== null && forecast?.p10 !== undefined && (
            <div className="text-[10px] font-mono text-slate-500 mt-0.5">
              P10–P90: {(forecast.p10 * 100).toFixed(0)}–{(forecast.p90 * 100).toFixed(0)}%
            </div>
          )}
        </div>
      </div>

      {/* Predicted vs Observed Chart */}
      <div className="my-2 p-3.5 rounded-xl bg-slate-950/60 border border-slate-800/90">
        <div className="flex items-center justify-between mb-2">
          <div className="flex items-center space-x-1.5">
            <TrendingUp className="w-4 h-4 text-sky-400" />
            <span className="text-xs font-semibold text-slate-200">24h Rollout vs. Observed</span>
          </div>
          <div className="flex items-center space-x-3 text-[10px]">
            <span className="flex items-center space-x-1 text-sky-400">
              <span className="w-2 h-2 rounded-full bg-sky-400" />
              <span>{isFallback ? 'Fallback' : 'Forecast'}</span>
            </span>
            <span className="flex items-center space-x-1 text-emerald-400">
              <span className="w-2 h-2 rounded-full bg-emerald-400" />
              <span>Prior Obs</span>
            </span>
          </div>
        </div>

        <div className="h-44 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={chartData} margin={{ top: 5, right: 0, left: -25, bottom: 0 }}>
              <defs>
                <linearGradient id="predGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#38bdf8" stopOpacity={0.35}/>
                  <stop offset="95%" stopColor="#38bdf8" stopOpacity={0}/>
                </linearGradient>
                <linearGradient id="obsGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#22c55e" stopOpacity={0.25}/>
                  <stop offset="95%" stopColor="#22c55e" stopOpacity={0}/>
                </linearGradient>
              </defs>
              <XAxis dataKey="time" stroke="#64748b" fontSize={10} tickLine={false} interval={5} />
              <YAxis stroke="#64748b" fontSize={10} tickLine={false} domain={[0, 100]} />
              <Tooltip
                contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '8px', fontSize: '11px' }}
                formatter={(val) => [`${val}%`, '']}
              />
              <Area type="monotone" dataKey="Predicted" stroke="#38bdf8" strokeWidth={2} fillOpacity={1} fill="url(#predGrad)" />
              <Area type="monotone" dataKey="Observed" stroke="#22c55e" strokeWidth={1.5} strokeDasharray="3 3" fillOpacity={1} fill="url(#obsGrad)" />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Staff Model Telemetry & Expert Breakdown */}
      {isStaff ? (
        <>
          <div className="p-3 rounded-xl bg-slate-950/70 border border-slate-800/90 my-2 text-xs space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="font-semibold text-slate-200 text-[11px] uppercase tracking-wider">
                {forecast?.model_version || modelInfo?.model_version || 'Forecast Engine'}
              </span>
              <span className="text-[10px] font-mono text-sky-400">
                {blendMetrics
                  ? `RMSE ${blendMetrics.rmse.toFixed(4)} (${labels.join(', ') || 'eval'})`
                  : isFallback
                  ? 'Fallback Heuristic'
                  : 'Measured'}
              </span>
            </div>
            {expertEntries.map((exp) => {
              const weight = modelInfo?.blend_weights?.[exp.key];
              const rawVal =
                forecast?.expert_breakdown?.[exp.key] ??
                forecast?.expert_breakdown?.[`${exp.key}_expert`];
              if (rawVal === undefined && weight === undefined) return null;
              const score = rawVal !== undefined ? Math.round(rawVal * 100) : 0;
              return (
                <div key={exp.key} className="space-y-1">
                  <div className="flex justify-between text-[10px] text-slate-400">
                    <span>
                      {exp.label}{' '}
                      {weight !== undefined && (
                        <span className="text-slate-500">({Math.round(weight * 100)}%)</span>
                      )}
                    </span>
                    <span className="font-mono text-slate-200">{score}%</span>
                  </div>
                  <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
                    <div className={`h-full rounded-full ${exp.color}`} style={{ width: `${score}%` }} />
                  </div>
                </div>
              );
            })}
          </div>

          {labels.length > 0 && (
            <div className="p-2.5 rounded-xl bg-slate-800/40 border border-slate-700/60 my-1 text-[11px] text-slate-300 flex items-start space-x-2">
              <Info className="w-4 h-4 text-sky-400 shrink-0 mt-0.5" />
              <span>
                Dataset labels: <span className="font-mono text-sky-300">{labels.join(', ')}</span>.
                {modelInfo?.drift_status?.drift_detected ? ' Drift flag active.' : ''}
              </span>
            </div>
          )}

          {forecast && (
            <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 my-2 text-xs space-y-1">
              <div className="flex items-center space-x-1.5 text-rose-400 font-semibold">
                <AlertCircle className="w-4 h-4" />
                <span>Tactical Recommendation</span>
              </div>
              <p className="text-[11px] text-rose-200/90 leading-relaxed">
                {forecast.recommendation}
              </p>
            </div>
          )}
        </>
      ) : (
        <div className="p-3.5 rounded-xl bg-emerald-500/10 border border-emerald-500/30 my-2 text-xs space-y-1.5">
          <div className="flex items-center space-x-1.5 text-emerald-400 font-semibold">
            <AlertCircle className="w-4 h-4" />
            <span>Commuter Travel Advisory</span>
          </div>
          <p className="text-[11px] text-slate-300 leading-relaxed">
            {zone.current_congestion_level === 'SEVERE' || zone.current_congestion_level === 'HIGH'
              ? `Heavy delays expected around ${zone.junction_name}. Consider alternate ring-road routes or metro transit.`
              : `Traffic is flowing smoothly through ${zone.junction_name} (${zone.zone_tier || 'Core City'}).`}
          </p>
        </div>
      )}

      {/* Action Footer */}
      <div className="mt-auto pt-4 border-t border-slate-800">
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
