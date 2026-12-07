import { useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, Clock } from 'lucide-react';
import { Header } from './components/Header';
import { MapLibreHeatmap } from './components/MapLibreHeatmap';
import { TimeSlider } from './components/TimeSlider';
import { ZoneDrawer } from './components/ZoneDrawer';
import { DayForecastPanel } from './components/DayForecastPanel';
import { IncidentModal } from './components/IncidentModal';
import { OperatorTriagePanel } from './components/OperatorTriagePanel';
import { AuthModal } from './components/AuthModal';
import { AdminPanel } from './components/AdminPanel';
import { ZoneSearchBar } from './components/ZoneSearchBar';
import { CongestionLegend } from './components/CongestionLegend';
import {
  EMPTY_KPIS,
  clearAuthSession,
  dispatchOfficer,
  fetchDashboardData,
  fetchDayEvaluation,
  fetchDayForecast,
  fetchIncidents,
  fetchModelInfo,
  fetchZones,
  formatIstTimestamp,
  getAuthToken,
  getStoredUser,
  getTomorrowIstDate,
  getYesterdayIstDate,
  reportIncident,
  resolveIncident,
  syncSession,
} from './services/api';

export function App() {
  const [currentUser, setCurrentUser] = useState(() => {
    const token = getAuthToken();
    const user = getStoredUser();
    if (!token || !user) {
      clearAuthSession();
      return null;
    }
    return user;
  });
  const currentRole = currentUser?.role || 'citizen';

  const [selectedDate, setSelectedDate] = useState(() => getTomorrowIstDate());
  const [evalDate, setEvalDate] = useState(() => getYesterdayIstDate());
  const [slotIndex, setSlotIndex] = useState(36); // Default 09:00 AM IST
  const hasAutoAlignedDateRef = useRef(false);
  const hasAutoAlignedEvalRef = useRef(false);
  const forecastReqIdRef = useRef(0);
  const evalReqIdRef = useRef(0);
  const toastTimerRef = useRef(null);

  const [zones, setZones] = useState([]);
  const [incidents, setIncidents] = useState([]);
  const [kpis, setKpis] = useState(EMPTY_KPIS);
  const [dayForecast, setDayForecast] = useState(null);
  const [dayEvaluation, setDayEvaluation] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);

  const [selectedZone, setSelectedZone] = useState(null);
  const [isMatrixOpen, setIsMatrixOpen] = useState(false);
  const [isReportModalOpen, setIsReportModalOpen] = useState(false);
  const [isAuthModalOpen, setIsAuthModalOpen] = useState(false);
  const [isAdminPanelOpen, setIsAdminPanelOpen] = useState(false);
  const [preselectedZoneForReport, setPreselectedZoneForReport] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [toastError, setToastError] = useState('');

  const showError = (msg) => {
    setToastError(msg);
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    toastTimerRef.current = setTimeout(() => setToastError(''), 5000);
  };

  const loadStaticData = async () => {
    setIsLoading(true);
    try {
      const results = await Promise.allSettled([
        fetchDashboardData(),
        fetchZones(),
        fetchIncidents(),
        fetchModelInfo(),
      ]);
      const [dashRes, zonesRes, incRes, mInfoRes] = results;
      if (dashRes.status === 'fulfilled' && dashRes.value?.kpis) setKpis(dashRes.value.kpis);
      if (zonesRes.status === 'fulfilled' && Array.isArray(zonesRes.value)) setZones(zonesRes.value);
      if (incRes.status === 'fulfilled' && Array.isArray(incRes.value)) setIncidents(incRes.value);
      if (mInfoRes.status === 'fulfilled' && mInfoRes.value) setModelInfo(mInfoRes.value);

      const firstErr = results.find((r) => r.status === 'rejected');
      if (firstErr) {
        showError(`Backend unavailable: ${firstErr.reason?.message || 'Request failed'}`);
      }
    } finally {
      setIsLoading(false);
    }
  };

  const loadForecastForDate = async (dateStr) => {
    const reqId = ++forecastReqIdRef.current;
    try {
      const res = await fetchDayForecast(dateStr);
      if (reqId !== forecastReqIdRef.current) return;
      if (
        !hasAutoAlignedDateRef.current &&
        (!res?.forecasts || res.forecasts.length === 0) &&
        res?.latest_forecast_date &&
        res.latest_forecast_date !== dateStr
      ) {
        hasAutoAlignedDateRef.current = true;
        setSelectedDate(res.latest_forecast_date);
        return;
      }
      hasAutoAlignedDateRef.current = true;
      setDayForecast(res);
    } catch (err) {
      if (reqId !== forecastReqIdRef.current) return;
      showError(`Unable to load stored forecast for ${dateStr}: ${err.message}`);
      setDayForecast(null);
    }
  };

  const loadEvaluationForDate = async (dateStr) => {
    const reqId = ++evalReqIdRef.current;
    try {
      const res = await fetchDayEvaluation(dateStr);
      if (reqId !== evalReqIdRef.current) return;
      if (
        !hasAutoAlignedEvalRef.current &&
        (!res?.per_zone || res.per_zone.length === 0) &&
        res?.latest_actuals_date &&
        res.latest_actuals_date !== dateStr
      ) {
        hasAutoAlignedEvalRef.current = true;
        setEvalDate(res.latest_actuals_date);
        return;
      }
      hasAutoAlignedEvalRef.current = true;
      setDayEvaluation(res);
    } catch {
      if (reqId !== evalReqIdRef.current) return;
      setDayEvaluation(null);
    }
  };

  const refreshAll = async () => {
    await Promise.all([
      loadStaticData(),
      loadForecastForDate(selectedDate),
      loadEvaluationForDate(evalDate),
    ]);
  };

  useEffect(() => {
    loadStaticData();
    if (getAuthToken()) {
      syncSession().then((freshUser) => {
        setCurrentUser(freshUser);
      });
    }
  }, []);

  useEffect(() => {
    loadForecastForDate(selectedDate);
  }, [selectedDate]);

  useEffect(() => {
    loadEvaluationForDate(evalDate);
  }, [evalDate]);

  const forecastByZoneSlot = useMemo(() => {
    const map = {};
    for (const row of dayForecast?.forecasts || []) {
      const zid = row.zone_id;
      if (!map[zid]) map[zid] = {};
      map[zid][Number(row.slot)] = row;
    }
    return map;
  }, [dayForecast]);

  const selectedZoneForecastSlots = useMemo(() => {
    if (!selectedZone || !dayForecast?.forecasts) return [];
    return dayForecast.forecasts.filter((r) => Number(r.zone_id) === Number(selectedZone.id));
  }, [selectedZone, dayForecast]);

  const effectiveKpis = useMemo(() => {
    if (!dayForecast?.forecasts?.length) return kpis;
    const slotRows = dayForecast.forecasts.filter((r) => Number(r.slot) === Number(slotIndex));
    if (!slotRows.length) return kpis;
    const avg = slotRows.reduce((sum, r) => sum + Number(r.predicted || 0), 0) / slotRows.length;
    return {
      ...kpis,
      city_wide_congestion_index: Number((avg * 100).toFixed(1)),
    };
  }, [kpis, dayForecast, slotIndex]);

  const handleAuthSuccess = (user) => {
    setCurrentUser(user);
    if (user?.role !== 'admin') {
      setIsAdminPanelOpen(false);
    }
  };

  const handleLogout = () => {
    clearAuthSession();
    setCurrentUser(null);
    setIsAdminPanelOpen(false);
  };

  const handleReportIncident = async (payload) => {
    const newInc = await reportIncident(payload);
    setIncidents((prev) => [newInc, ...prev]);
    setKpis((prev) => ({
      ...prev,
      active_incidents_count: prev.active_incidents_count + 1,
    }));
  };

  const handleDispatchOfficer = async (incidentId, badgeNumber) => {
    try {
      await dispatchOfficer(incidentId, badgeNumber);
      setIncidents((prev) =>
        prev.map((inc) =>
          inc.id === incidentId
            ? { ...inc, status: 'DISPATCHED', officer_badge_number: badgeNumber }
            : inc
        )
      );
      setKpis((prev) => ({
        ...prev,
        dispatched_units_count: prev.dispatched_units_count + 1,
      }));
    } catch (err) {
      showError(err.message);
    }
  };

  const handleResolveIncident = async (incidentId) => {
    try {
      const target = incidents.find((inc) => inc.id === incidentId);
      await resolveIncident(incidentId);
      setIncidents((prev) =>
        prev.map((inc) =>
          inc.id === incidentId ? { ...inc, status: 'RESOLVED' } : inc
        )
      );
      setKpis((prev) => ({
        ...prev,
        active_incidents_count: Math.max(0, prev.active_incidents_count - 1),
        dispatched_units_count:
          target?.status === 'DISPATCHED'
            ? Math.max(0, prev.dispatched_units_count - 1)
            : prev.dispatched_units_count,
      }));
    } catch (err) {
      showError(err.message);
    }
  };

  const latestActualsDate = dayForecast?.latest_actuals_date || dayEvaluation?.latest_actuals_date || 'None';
  const issuedTimeLabel = dayForecast?.issued_at ? formatIstTimestamp(dayForecast.issued_at) : 'Not issued';
  const effectiveModelSource = dayForecast?.model_source || modelInfo?.model_source || 'unavailable';
  const effectiveModelVersion = dayForecast?.model_version || modelInfo?.model_version || 'unknown';
  const isFallback = effectiveModelSource === 'fallback_baseline';
  const isProvisional = Boolean(modelInfo?.provisional);
  const isSyntheticOnly = Boolean(modelInfo?.synthetic_only);
  const isStaleInput = Boolean(dayForecast?.stale_input);
  const isDegradedInput = dayForecast?.input_quality === 'degraded';
  const isDrift = Boolean(modelInfo?.drift_status?.drift_detected);
  const isStalePipeline = Boolean(modelInfo?.stale_pipeline_warning);

  return (
    <div className="flex flex-col h-screen w-screen bg-slate-950 overflow-hidden font-sans">
      <Header
        currentRole={currentRole}
        currentUser={currentUser}
        onOpenAuthModal={() => setIsAuthModalOpen(true)}
        onOpenAdminPanel={() => setIsAdminPanelOpen((prev) => !prev)}
        isAdminPanelOpen={isAdminPanelOpen}
        selectedDate={selectedDate}
        onDateChange={setSelectedDate}
        isMatrixOpen={isMatrixOpen}
        onToggleMatrix={() => setIsMatrixOpen((prev) => !prev)}
        kpis={effectiveKpis}
        onOpenReportModal={() => {
          setPreselectedZoneForReport(selectedZone || zones[0]);
          setIsReportModalOpen(true);
        }}
        onRefresh={refreshAll}
        isLoading={isLoading}
      />

      {/* Data Freshness & Model Status Strip */}
      <div className="min-h-8 px-4 py-1 bg-slate-900/95 border-b border-slate-800/90 flex flex-wrap items-center justify-between gap-2 text-[11px] z-20 shrink-0">
        <div className="flex items-center space-x-2 text-slate-300">
          <Clock className="w-3.5 h-3.5 text-sky-400 shrink-0" />
          <span>
            Latest actuals: <strong className="font-mono text-white">{latestActualsDate}</strong>;{' '}
            forecast issued <strong className="font-mono text-white">{issuedTimeLabel}</strong>
          </span>
          {dayEvaluation?.overall_mae !== null && dayEvaluation?.overall_mae !== undefined && (
            <span className="hidden md:inline text-slate-400">
              · {evalDate} MAE: <strong className="font-mono text-emerald-400">{dayEvaluation.overall_mae.toFixed(4)}</strong>
            </span>
          )}
        </div>

        <div className="flex items-center flex-wrap gap-1.5">
          <span
            className={`px-2 py-0.5 rounded font-mono font-semibold border ${
              isFallback
                ? 'bg-amber-500/20 border-amber-500/40 text-amber-300'
                : effectiveModelSource === 'trained'
                ? 'bg-emerald-500/15 border-emerald-500/30 text-emerald-300'
                : 'bg-slate-800 border-slate-700 text-slate-300'
            }`}
          >
            {effectiveModelSource} ({effectiveModelVersion})
          </span>

          {dayForecast && !dayForecast.found && dayForecast.latest_forecast_date && (
            <button
              type="button"
              onClick={() => setSelectedDate(dayForecast.latest_forecast_date)}
              className="px-2 py-0.5 rounded bg-amber-500/20 border border-amber-500/40 text-amber-300 font-semibold hover:bg-amber-500/30 cursor-pointer"
            >
              No forecast for {selectedDate} · Jump to {dayForecast.latest_forecast_date}
            </button>
          )}
          {dayForecast?.is_official && (
            <span className="px-1.5 py-0.5 rounded bg-sky-500/15 border border-sky-500/30 text-sky-300 font-semibold">
              official
            </span>
          )}
          {isProvisional && (
            <span className="px-1.5 py-0.5 rounded bg-indigo-500/20 border border-indigo-500/40 text-indigo-300 font-semibold">
              provisional
            </span>
          )}
          {isSyntheticOnly && (
            <span className="px-1.5 py-0.5 rounded bg-slate-800 border border-slate-600 text-slate-300 font-semibold">
              synthetic-only
            </span>
          )}
          {(isStaleInput || isDegradedInput) && (
            <span className="inline-flex items-center space-x-1 px-1.5 py-0.5 rounded bg-amber-500/20 border border-amber-500/40 text-amber-300 font-semibold">
              <AlertTriangle className="w-3 h-3" />
              <span>{isStaleInput ? 'stale_input' : 'input_quality=degraded'}</span>
            </span>
          )}
          {isDrift && (
            <span className="inline-flex items-center space-x-1 px-1.5 py-0.5 rounded bg-rose-500/20 border border-rose-500/40 text-rose-300 font-semibold">
              <AlertTriangle className="w-3 h-3" />
              <span>drift_detected</span>
            </span>
          )}
          {isStalePipeline && !isDrift && (
            <span
              className="px-1.5 py-0.5 rounded bg-amber-500/15 border border-amber-500/30 text-amber-300 font-semibold"
              title={modelInfo?.stale_pipeline_reason || 'No recent daily run recorded'}
            >
              pipeline_stale
            </span>
          )}
        </div>
      </div>

      {/* Error Toast */}
      {toastError && (
        <div className="fixed top-28 left-1/2 -translate-x-1/2 z-50 px-4 py-2 rounded-xl bg-rose-950/90 border border-rose-500 text-rose-200 text-xs font-semibold shadow-xl">
          {toastError}
        </div>
      )}

      {/* Main Map Workspace */}
      <main className="relative flex-1 w-full overflow-hidden">
        <MapLibreHeatmap
          zones={zones}
          incidents={incidents}
          selectedZone={selectedZone}
          onSelectZone={setSelectedZone}
          slotIndex={slotIndex}
          forecastByZoneSlot={forecastByZoneSlot}
        />

        <ZoneSearchBar
          zones={zones}
          onSelectZone={(zone) => setSelectedZone(zone)}
        />

        {(currentRole === 'operator' || currentRole === 'admin') && (
          <OperatorTriagePanel
            incidents={incidents}
            onDispatchOfficer={handleDispatchOfficer}
            onResolveIncident={handleResolveIncident}
            onSelectIncidentZone={(zoneId) => {
              const matched = zones.find((z) => z.id === zoneId);
              if (matched) setSelectedZone(matched);
            }}
          />
        )}

        <ZoneDrawer
          zone={selectedZone}
          selectedDate={selectedDate}
          evalDate={evalDate}
          slotIndex={slotIndex}
          zoneForecastSlots={selectedZoneForecastSlots}
          dayForecastMeta={dayForecast}
          modelInfo={modelInfo}
          currentRole={currentRole}
          onClose={() => setSelectedZone(null)}
          onReportIncidentForZone={(z) => {
            setPreselectedZoneForReport(z);
            setIsReportModalOpen(true);
          }}
        />

        <CongestionLegend />

        <TimeSlider slotIndex={slotIndex} onSlotChange={setSlotIndex} />

        <DayForecastPanel
          isOpen={isMatrixOpen}
          onClose={() => setIsMatrixOpen(false)}
          selectedDate={selectedDate}
          evalDate={evalDate}
          zones={zones}
          dayForecast={dayForecast}
          dayEvaluation={dayEvaluation}
          onEvalDateChange={setEvalDate}
          onSelectZoneAndSlot={(z, slot) => {
            setSelectedZone(z);
            setSlotIndex(slot);
          }}
        />

        <IncidentModal
          isOpen={isReportModalOpen}
          onClose={() => setIsReportModalOpen(false)}
          zones={zones}
          preselectedZone={preselectedZoneForReport}
          onSubmit={handleReportIncident}
        />

        <AuthModal
          isOpen={isAuthModalOpen}
          onClose={() => setIsAuthModalOpen(false)}
          currentUser={currentUser}
          onAuthSuccess={handleAuthSuccess}
          onLogout={handleLogout}
        />

        {currentRole === 'admin' && (
          <AdminPanel
            isOpen={isAdminPanelOpen}
            onClose={() => setIsAdminPanelOpen(false)}
            zones={zones}
            onZoneCreated={(newZone) => {
              setZones((prev) => [...prev, newZone]);
              setKpis((prev) => ({
                ...prev,
                total_active_zones: prev.total_active_zones + 1,
              }));
            }}
          />
        )}
      </main>
    </div>
  );
}

export default App;
