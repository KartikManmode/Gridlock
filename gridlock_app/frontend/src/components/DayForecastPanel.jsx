import React, { useMemo, useState } from 'react';
import { X, Grid, TrendingUp, AlertTriangle, CheckCircle2 } from 'lucide-react';
import { formatSlotTime } from '../services/api';

function cellColor(val) {
  if (val === null || val === undefined) return 'bg-slate-900 text-slate-600';
  if (val >= 0.75) return 'bg-red-600/80 text-white';
  if (val >= 0.55) return 'bg-orange-500/80 text-white';
  if (val >= 0.35) return 'bg-amber-400/80 text-slate-950';
  return 'bg-emerald-500/70 text-slate-950';
}

export const DayForecastPanel = ({
  isOpen,
  onClose,
  selectedDate,
  evalDate,
  zones,
  dayForecast,
  dayEvaluation,
  onSelectZoneAndSlot,
  onEvalDateChange,
}) => {
  const [activeTab, setActiveTab] = useState('heatmap');

  const zoneHourlyMatrix = useMemo(() => {
    const map = new Map();
    for (const row of dayForecast?.forecasts || []) {
      const hour = Math.floor(Number(row.slot) / 4);
      const key = `${row.zone_id}:${hour}`;
      const existing = map.get(key) || { sum: 0, count: 0 };
      existing.sum += Number(row.predicted);
      existing.count += 1;
      map.set(key, existing);
    }
    return map;
  }, [dayForecast]);

  if (!isOpen) return null;

  const evalSummary = dayEvaluation?.per_zone || [];
  const overallMae = dayEvaluation?.overall_mae;

  return (
    <div className="fixed inset-0 z-40 flex items-center justify-center bg-slate-950/75 backdrop-blur-sm p-4">
      <div className="w-full max-w-6xl max-h-[88vh] flex flex-col rounded-2xl bg-slate-900 border border-slate-700/80 shadow-2xl overflow-hidden">
        {/* Header */}
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-slate-800 bg-slate-950/70">
          <div className="flex items-center space-x-3">
            <h2 className="text-sm font-bold text-white uppercase tracking-wider">
              Day-Ahead Matrix & Forecast Evaluation
            </h2>
            <div className="flex items-center space-x-1 bg-slate-900 p-1 rounded-lg border border-slate-800">
              <button
                onClick={() => setActiveTab('heatmap')}
                className={`flex items-center space-x-1.5 px-2.5 py-1 rounded-md text-xs font-semibold cursor-pointer ${
                  activeTab === 'heatmap' ? 'bg-sky-500 text-slate-950' : 'text-slate-300 hover:text-white'
                }`}
              >
                <Grid className="w-3.5 h-3.5" />
                <span>Zone × Hour Heatmap ({selectedDate})</span>
              </button>
              <button
                onClick={() => setActiveTab('evaluation')}
                className={`flex items-center space-x-1.5 px-2.5 py-1 rounded-md text-xs font-semibold cursor-pointer ${
                  activeTab === 'evaluation' ? 'bg-sky-500 text-slate-950' : 'text-slate-300 hover:text-white'
                }`}
              >
                <TrendingUp className="w-3.5 h-3.5" />
                <span>Yesterday: Forecast vs Actual</span>
              </button>
            </div>
          </div>

          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-auto p-5">
          {activeTab === 'heatmap' ? (
            <>
              <div className="flex items-center justify-between mb-3 text-xs text-slate-400">
                <span>
                  Target Date: <strong className="text-white font-mono">{selectedDate}</strong> · Stored Rows:{' '}
                  <strong className="text-sky-400 font-mono">{dayForecast?.count || 0}</strong> ·{' '}
                  {dayForecast?.is_official ? (
                    <span className="text-emerald-400 font-semibold">Official Forecast</span>
                  ) : dayForecast?.count > 0 ? (
                    <span className="text-amber-400 font-semibold">Non-Official Re-issue</span>
                  ) : (
                    <span className="text-rose-400 font-semibold">No Stored Forecast</span>
                  )}
                </span>
                <span>Click any cell to inspect zone curve at that hour</span>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-[10px] font-mono">
                  <thead>
                    <tr>
                      <th className="text-left py-1.5 px-2 text-slate-400 font-sans sticky left-0 bg-slate-900 min-w-[160px]">
                        Zone
                      </th>
                      {Array.from({ length: 24 }, (_, h) => (
                        <th key={h} className="px-1 py-1.5 text-center text-slate-400 font-normal">
                          {String(h).padStart(2, '0')}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {zones.map((z) => (
                      <tr key={z.id} className="border-t border-slate-800/60 hover:bg-slate-800/30">
                        <td className="py-1 px-2 text-slate-200 font-sans truncate sticky left-0 bg-slate-900">
                          <span className="text-sky-400 font-mono mr-1.5">{z.geohash}</span>
                          {z.junction_name}
                        </td>
                        {Array.from({ length: 24 }, (_, h) => {
                          const cell = zoneHourlyMatrix.get(`${z.id}:${h}`);
                          const avg = cell && cell.count > 0 ? cell.sum / cell.count : null;
                          return (
                            <td key={h} className="p-0.5">
                              <button
                                onClick={() => {
                                  onSelectZoneAndSlot(z, h * 4);
                                  onClose();
                                }}
                                title={`${z.junction_name} @ ${formatSlotTime(h * 4)} IST: ${
                                  avg !== null ? `${(avg * 100).toFixed(1)}%` : 'N/A'
                                }`}
                                className={`w-full h-6 rounded text-[9px] font-semibold flex items-center justify-center cursor-pointer transition-opacity hover:opacity-85 ${cellColor(
                                  avg
                                )}`}
                              >
                                {avg !== null ? Math.round(avg * 100) : '—'}
                              </button>
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          ) : (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3 p-3.5 rounded-xl bg-slate-950/70 border border-slate-800">
                <div className="flex items-center space-x-3 text-xs">
                  <label className="flex items-center space-x-2 text-slate-300">
                    <span>Evaluation Date (IST):</span>
                    <input
                      type="date"
                      value={evalDate}
                      onChange={(e) => onEvalDateChange(e.target.value)}
                      className="px-2 py-1 rounded bg-slate-900 border border-slate-700 text-white font-mono"
                    />
                  </label>
                  <span className="text-slate-400">
                    Matched Samples: <strong className="text-white font-mono">{dayEvaluation?.sample_count ?? 0}</strong>
                  </span>
                </div>

                <div className="flex items-center space-x-2">
                  {overallMae !== null && overallMae !== undefined ? (
                    <span className="inline-flex items-center space-x-1.5 px-3 py-1 rounded-lg bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 text-xs font-mono font-bold">
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      <span>Daily MAE: {overallMae.toFixed(4)} ({(overallMae * 100).toFixed(2)} pts)</span>
                    </span>
                  ) : (
                    <span className="inline-flex items-center space-x-1.5 px-3 py-1 rounded-lg bg-amber-500/15 border border-amber-500/30 text-amber-300 text-xs">
                      <AlertTriangle className="w-3.5 h-3.5" />
                      <span>No official forecast + actual pairs found for {evalDate}</span>
                    </span>
                  )}
                </div>
              </div>

              {evalSummary.length > 0 && (
                <div className="overflow-x-auto rounded-xl border border-slate-800">
                  <table className="w-full text-xs text-left">
                    <thead className="bg-slate-950 text-slate-400 uppercase text-[10px]">
                      <tr>
                        <th className="px-3 py-2">Zone</th>
                        <th className="px-3 py-2">Geohash</th>
                        <th className="px-3 py-2">Samples</th>
                        <th className="px-3 py-2">MAE</th>
                        <th className="px-3 py-2">RMSE</th>
                        <th className="px-3 py-2">Bias (Pred−Act)</th>
                        <th className="px-3 py-2">Model</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/80">
                      {evalSummary.map((row) => (
                        <tr key={`${row.zone_id}-${row.horizon_bucket}`} className="hover:bg-slate-800/30">
                          <td className="px-3 py-2 text-white font-medium">{row.junction_name}</td>
                          <td className="px-3 py-2 font-mono text-sky-400">{row.geohash}</td>
                          <td className="px-3 py-2 font-mono text-slate-300">{row.sample_count}</td>
                          <td className="px-3 py-2 font-mono font-semibold text-amber-300">{row.mae.toFixed(4)}</td>
                          <td className="px-3 py-2 font-mono text-slate-300">
                            {row.rmse !== null && row.rmse !== undefined ? row.rmse.toFixed(4) : '—'}
                          </td>
                          <td className="px-3 py-2 font-mono text-slate-300">
                            {row.bias >= 0 ? `+${row.bias.toFixed(4)}` : row.bias.toFixed(4)}
                          </td>
                          <td className="px-3 py-2 font-mono text-slate-400">
                            {row.model_source} ({row.model_version})
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
