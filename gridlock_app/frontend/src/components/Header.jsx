import React from 'react';
import {
  Activity,
  AlertTriangle,
  Calendar,
  Grid,
  PlusCircle,
  Radio,
  RefreshCw,
  Settings,
  Shield,
  UserCheck,
  Users,
} from 'lucide-react';

const ROLE_STYLES = {
  citizen: {
    label: 'Citizen',
    pill: 'bg-emerald-600/20 text-emerald-300 border-emerald-500/40',
    icon: Users,
  },
  operator: {
    label: 'Operator',
    pill: 'bg-sky-600/20 text-sky-300 border-sky-500/40',
    icon: UserCheck,
  },
  admin: {
    label: 'Admin',
    pill: 'bg-amber-600/20 text-amber-300 border-amber-500/40',
    icon: Shield,
  },
};

export const Header = ({
  currentRole,
  currentUser,
  onOpenAuthModal,
  onOpenAdminPanel,
  isAdminPanelOpen,
  selectedDate,
  onDateChange,
  isMatrixOpen,
  onToggleMatrix,
  kpis,
  onOpenReportModal,
  onRefresh,
  isLoading,
}) => {
  const roleMeta = ROLE_STYLES[currentRole] || ROLE_STYLES.citizen;
  const RoleIcon = roleMeta.icon;
  const isStaff = currentRole === 'operator' || currentRole === 'admin';

  return (
    <header className="h-16 border-b border-slate-800 bg-slate-900/90 backdrop-blur px-4 flex items-center justify-between gap-3 z-20 shrink-0">
      {/* Brand & Mission */}
      <div className="flex items-center space-x-3 shrink-0">
        <div className="w-9 h-9 rounded-xl bg-gradient-to-tr from-sky-600 to-indigo-600 flex items-center justify-center shadow-lg shadow-sky-500/20">
          <Activity className="w-5 h-5 text-white" />
        </div>
        <div>
          <div className="flex items-center space-x-2">
            <h1 className="text-base font-bold tracking-tight text-white">Gridlock Forecast</h1>
            <span className="text-[10px] px-1.5 py-0.5 rounded font-mono font-semibold bg-sky-500/10 text-sky-400 border border-sky-500/30">
              {currentRole === 'citizen' ? 'Day-Ahead Map' : 'Control Room'}
            </span>
          </div>
          <p className="text-[11px] text-slate-400 hidden 2xl:block">
            Bangalore Day-Ahead (D+1) Traffic Congestion Forecaster
          </p>
        </div>
      </div>

      {/* Date Picker & KPI Ticker */}
      <div className="flex items-center space-x-3">
        <label className="flex items-center space-x-1.5 px-2.5 py-1.5 rounded-lg bg-slate-950/70 border border-slate-700/80 text-xs">
          <Calendar className="w-3.5 h-3.5 text-sky-400" />
          <span className="text-slate-400 hidden md:inline">Forecast Date:</span>
          <input
            type="date"
            aria-label="Forecast target date"
            value={selectedDate}
            onChange={(e) => onDateChange(e.target.value)}
            className="bg-transparent text-white font-mono text-xs focus:outline-none cursor-pointer"
          />
        </label>

        <button
          onClick={onToggleMatrix}
          className={`flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold border transition-all cursor-pointer ${
            isMatrixOpen
              ? 'bg-sky-500 text-slate-950 border-sky-400'
              : 'bg-slate-800 hover:bg-slate-700 text-sky-300 border-sky-500/30'
          }`}
          title="Zone x Hour Heatmap & Yesterday Forecast vs Actual Evaluation"
        >
          <Grid className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">Heatmap & Eval</span>
        </button>

        <div className="hidden xl:flex items-center space-x-4 px-3.5 py-1.5 rounded-lg bg-slate-950/60 border border-slate-800/80 text-xs">
          <div className="flex items-center space-x-1.5">
            <span className="text-slate-400">Avg Speed:</span>
            <span className="font-mono font-semibold text-emerald-400">
              {kpis.average_city_speed_kmh !== null && kpis.average_city_speed_kmh !== undefined
                ? `${kpis.average_city_speed_kmh} km/h`
                : '--'}
            </span>
          </div>
          <div className="w-px h-3 bg-slate-800" />
          <div className="flex items-center space-x-1.5">
            <span className="text-slate-400">Forecast Avg:</span>
            <span className="font-mono font-semibold text-amber-400">
              {kpis.city_wide_congestion_index !== null && kpis.city_wide_congestion_index !== undefined
                ? `${kpis.city_wide_congestion_index}%`
                : '--'}
            </span>
          </div>
          {isStaff && (
            <>
              <div className="w-px h-3 bg-slate-800" />
              <div className="flex items-center space-x-1.5">
                <AlertTriangle className="w-3.5 h-3.5 text-rose-400" />
                <span className="font-mono font-semibold text-rose-400">
                  {kpis.active_incidents_count} inc
                </span>
              </div>
              <div className="w-px h-3 bg-slate-800" />
              <div className="flex items-center space-x-1.5">
                <Radio className="w-3.5 h-3.5 text-sky-400" />
                <span className="font-mono font-semibold text-sky-400">
                  {kpis.dispatched_units_count} disp
                </span>
              </div>
            </>
          )}
        </div>
      </div>

      {/* Right Controls */}
      <div className="flex items-center space-x-2 shrink-0">
        <button
          onClick={onOpenAuthModal}
          className={`flex items-center space-x-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-semibold transition-all cursor-pointer ${roleMeta.pill}`}
          title="Switch persona or sign in"
        >
          <RoleIcon className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">{currentUser?.name || roleMeta.label}</span>
          <span className="text-[10px] uppercase opacity-75 px-1 py-0.5 rounded bg-slate-950/50">
            {roleMeta.label}
          </span>
        </button>

        {currentRole === 'admin' && (
          <button
            onClick={onOpenAdminPanel}
            className={`flex items-center space-x-1 px-2.5 py-1.5 rounded-lg text-xs font-semibold border transition-all cursor-pointer ${
              isAdminPanelOpen
                ? 'bg-amber-500 text-slate-950 border-amber-400'
                : 'bg-slate-800 hover:bg-slate-700 text-amber-300 border-amber-500/40'
            }`}
          >
            <Settings className="w-3.5 h-3.5" />
            <span className="hidden lg:inline">Admin</span>
          </button>
        )}

        <button
          onClick={onRefresh}
          disabled={isLoading}
          title="Refresh Stored Data"
          className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 transition-colors border border-slate-700 cursor-pointer"
        >
          <RefreshCw className={`w-4 h-4 ${isLoading ? 'animate-spin text-sky-400' : ''}`} />
        </button>

        <button
          onClick={onOpenReportModal}
          className="flex items-center space-x-1.5 px-2.5 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-500 text-white text-xs font-semibold shadow-md shadow-rose-600/20 transition-all cursor-pointer"
        >
          <PlusCircle className="w-4 h-4" />
          <span className="hidden md:inline">Report Chokepoint</span>
        </button>
      </div>
    </header>
  );
};
