import React from 'react';
import { Radio, Activity, AlertTriangle, Users, PlusCircle, RefreshCw, Shield, UserCheck, Settings } from 'lucide-react';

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
  kpis,
  onOpenReportModal,
  onRefresh,
  isLoading,
}) => {
  const roleMeta = ROLE_STYLES[currentRole] || ROLE_STYLES.citizen;
  const RoleIcon = roleMeta.icon;
  const isStaff = currentRole === 'operator' || currentRole === 'admin';

  return (
    <header className="h-16 border-b border-slate-800 bg-slate-900/90 backdrop-blur px-5 flex items-center justify-between z-20 shrink-0">
      {/* Brand & Mission */}
      <div className="flex items-center space-x-3">
        <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-sky-600 to-indigo-600 flex items-center justify-center shadow-lg shadow-sky-500/20">
          <Activity className="w-5 h-5 text-white animate-pulse" />
        </div>
        <div>
          <div className="flex items-center space-x-2">
            <h1 className="text-lg font-bold tracking-tight text-white">Gridlock Heatmap</h1>
            <span className="text-[10px] px-1.5 py-0.5 rounded font-mono font-semibold bg-sky-500/10 text-sky-400 border border-sky-500/30">
              {currentRole === 'citizen' ? 'Public Live Map' : 'Control Room'}
            </span>
          </div>
          <p className="text-xs text-slate-400 hidden sm:block">Bangalore Real-Time Traffic Operations Platform</p>
        </div>
      </div>

      {/* KPI Ticker (Role-differentiated: Citizens see Speed & Congestion; Staff also see Incidents & Dispatched Units) */}
      <div className="hidden lg:flex items-center space-x-5 px-4 py-1.5 rounded-lg bg-slate-950/60 border border-slate-800/80 text-xs">
        <div className="flex items-center space-x-2">
          <span className="text-slate-400">Avg Speed:</span>
          <span className="font-mono font-semibold text-emerald-400">{kpis.average_city_speed_kmh} km/h</span>
        </div>
        <div className="w-px h-3 bg-slate-800" />
        <div className="flex items-center space-x-2">
          <span className="text-slate-400">Congestion:</span>
          <span className="font-mono font-semibold text-amber-400">{kpis.city_wide_congestion_index}%</span>
        </div>

        {isStaff && (
          <>
            <div className="w-px h-3 bg-slate-800" />
            <div className="flex items-center space-x-2">
              <AlertTriangle className="w-3.5 h-3.5 text-rose-400" />
              <span className="text-slate-400">Incidents:</span>
              <span className="font-mono font-semibold text-rose-400">{kpis.active_incidents_count} active</span>
            </div>
            <div className="w-px h-3 bg-slate-800" />
            <div className="flex items-center space-x-2">
              <Radio className="w-3.5 h-3.5 text-sky-400" />
              <span className="text-slate-400">Dispatched:</span>
              <span className="font-mono font-semibold text-sky-400">{kpis.dispatched_units_count} units</span>
            </div>
          </>
        )}
      </div>

      {/* Right Controls: Role/Account Pill, Admin Console, Refresh, Report */}
      <div className="flex items-center space-x-2.5">
        {/* Account & Role Switcher Button */}
        <button
          onClick={onOpenAuthModal}
          className={`flex items-center space-x-2 px-3 py-1.5 rounded-lg border text-xs font-semibold transition-all cursor-pointer ${roleMeta.pill}`}
          title="Switch persona or sign in"
        >
          <RoleIcon className="w-3.5 h-3.5" />
          <span>{currentUser?.name || roleMeta.label}</span>
          <span className="text-[10px] uppercase opacity-75 px-1.5 py-0.5 rounded bg-slate-950/50">
            {roleMeta.label}
          </span>
        </button>

        {/* Admin Console Toggle (Admin only) */}
        {currentRole === 'admin' && (
          <button
            onClick={onOpenAdminPanel}
            className={`flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold border transition-all cursor-pointer ${
              isAdminPanelOpen
                ? 'bg-amber-500 text-slate-950 border-amber-400 shadow-md shadow-amber-500/20'
                : 'bg-slate-800 hover:bg-slate-700 text-amber-300 border-amber-500/40'
            }`}
          >
            <Settings className="w-3.5 h-3.5" />
            <span className="hidden md:inline">Admin Console</span>
          </button>
        )}

        {/* Refresh */}
        <button
          onClick={onRefresh}
          disabled={isLoading}
          title="Refresh Data"
          className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 transition-colors border border-slate-700 cursor-pointer"
        >
          <RefreshCw className={`w-4 h-4 ${isLoading ? 'animate-spin text-sky-400' : ''}`} />
        </button>

        {/* Report Violation Button */}
        <button
          onClick={onOpenReportModal}
          className="flex items-center space-x-1.5 px-3 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-500 text-white text-xs font-semibold shadow-md shadow-rose-600/20 transition-all cursor-pointer"
        >
          <PlusCircle className="w-4 h-4" />
          <span>Report Chokepoint</span>
        </button>
      </div>
    </header>
  );
};
