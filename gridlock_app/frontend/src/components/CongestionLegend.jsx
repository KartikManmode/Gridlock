import React from 'react';

const LEGEND_ITEMS = [
  { label: 'Low', color: '#22c55e', range: '< 35%' },
  { label: 'Medium', color: '#eab308', range: '35–55%' },
  { label: 'High', color: '#f97316', range: '55–75%' },
  { label: 'Severe', color: '#ef4444', range: '> 75%' },
];

export const CongestionLegend = () => {
  return (
    <div className="hidden md:flex flex-col space-y-1.5 absolute bottom-6 left-4 z-20 px-3.5 py-2.5 rounded-xl bg-slate-950/80 border border-white/10 shadow-[0_8px_28px_rgba(0,0,0,0.55)] backdrop-blur-xl text-[11px]">
      <div className="flex items-center justify-between space-x-4 border-b border-slate-800/80 pb-1">
        <span className="font-semibold text-slate-300 uppercase tracking-wider text-[10px]">
          Congestion Index
        </span>
        <span className="flex items-center space-x-1 text-[10px] font-mono text-emerald-400">
          <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
          <span>LIVE</span>
        </span>
      </div>
      <div className="grid grid-cols-2 gap-x-3 gap-y-1 pt-0.5">
        {LEGEND_ITEMS.map((item) => (
          <div key={item.label} className="flex items-center space-x-1.5">
            <span
              className="w-2.5 h-2.5 rounded-full shrink-0"
              style={{
                backgroundColor: item.color,
                boxShadow: `0 0 8px ${item.color}88`,
              }}
            />
            <span className="text-slate-200 font-medium">{item.label}</span>
            <span className="text-slate-500 font-mono text-[10px]">{item.range}</span>
          </div>
        ))}
      </div>
    </div>
  );
};
