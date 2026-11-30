import { useEffect, useState } from 'react';
import { Header } from './components/Header';
import { MapLibreHeatmap } from './components/MapLibreHeatmap';
import { TimeSlider } from './components/TimeSlider';
import { ZoneDrawer } from './components/ZoneDrawer';
import { IncidentModal } from './components/IncidentModal';
import { OperatorTriagePanel } from './components/OperatorTriagePanel';
import { AuthModal } from './components/AuthModal';
import { AdminPanel } from './components/AdminPanel';
import { ZoneSearchBar } from './components/ZoneSearchBar';
import { CongestionLegend } from './components/CongestionLegend';
import {
  fetchDashboardData,
  fetchZones,
  fetchIncidents,
  reportIncident,
  dispatchOfficer,
  resolveIncident,
  getStoredUser,
  getAuthToken,
  clearAuthSession,
  syncSession,
  FALLBACK_KPIS,
  FALLBACK_ZONES,
  FALLBACK_INCIDENTS,
} from './services/api';

export function App() {
  const [currentUser, setCurrentUser] = useState(() => {
    const token = getAuthToken();
    const user = getStoredUser();
    if (!token || !user || user.isDemo) {
      clearAuthSession();
      return null;
    }
    return user;
  });
  const currentRole = currentUser?.role || 'citizen';

  const [slotIndex, setSlotIndex] = useState(36); // Default 09:00 AM Morning Rush
  const [zones, setZones] = useState(FALLBACK_ZONES);
  const [incidents, setIncidents] = useState(FALLBACK_INCIDENTS);
  const [kpis, setKpis] = useState(FALLBACK_KPIS);
  const [selectedZone, setSelectedZone] = useState(null);
  const [isReportModalOpen, setIsReportModalOpen] = useState(false);
  const [isAuthModalOpen, setIsAuthModalOpen] = useState(false);
  const [isAdminPanelOpen, setIsAdminPanelOpen] = useState(false);
  const [preselectedZoneForReport, setPreselectedZoneForReport] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [toastError, setToastError] = useState('');

  // Load initial data from backend (with graceful fallback)
  const loadData = async () => {
    setIsLoading(true);
    try {
      const [dash, zList, incList] = await Promise.all([
        fetchDashboardData(),
        fetchZones(),
        fetchIncidents(),
      ]);

      if (dash && dash.kpis) setKpis(dash.kpis);
      if (zList && zList.length > 0) setZones(zList);
      if (incList && incList.length > 0) setIncidents(incList);
    } catch (err) {
      console.warn('Backend connecting or offline; using local high-fidelity Bangalore data.');
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    loadData();
    if (getAuthToken()) {
      syncSession().then((freshUser) => {
        setCurrentUser(freshUser);
      });
    }
  }, []);

  const showError = (msg) => {
    setToastError(msg);
    setTimeout(() => setToastError(''), 4000);
  };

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

  // Handle reporting violation
  const handleReportIncident = async (payload) => {
    const newInc = await reportIncident(payload);
    setIncidents((prev) => [newInc, ...prev]);
    setKpis((prev) => ({
      ...prev,
      active_incidents_count: prev.active_incidents_count + 1,
    }));
  };

  // Handle officer dispatch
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

  // Handle incident resolution
  const handleResolveIncident = async (incidentId) => {
    try {
      await resolveIncident(incidentId);
      setIncidents((prev) =>
        prev.map((inc) =>
          inc.id === incidentId
            ? { ...inc, status: 'RESOLVED' }
            : inc
        )
      );
      setKpis((prev) => ({
        ...prev,
        active_incidents_count: Math.max(0, prev.active_incidents_count - 1),
      }));
    } catch (err) {
      showError(err.message);
    }
  };

  return (
    <div className="flex flex-col h-screen w-screen bg-slate-950 overflow-hidden font-sans">
      {/* Top Application Bar */}
      <Header
        currentRole={currentRole}
        currentUser={currentUser}
        onOpenAuthModal={() => setIsAuthModalOpen(true)}
        onOpenAdminPanel={() => setIsAdminPanelOpen((prev) => !prev)}
        isAdminPanelOpen={isAdminPanelOpen}
        kpis={kpis}
        onOpenReportModal={() => {
          setPreselectedZoneForReport(selectedZone || zones[0]);
          setIsReportModalOpen(true);
        }}
        onRefresh={loadData}
        isLoading={isLoading}
      />

      {/* Error Toast */}
      {toastError && (
        <div className="fixed top-20 left-1/2 -translate-x-1/2 z-50 px-4 py-2 rounded-xl bg-rose-950/90 border border-rose-500 text-rose-200 text-xs font-semibold shadow-xl">
          {toastError}
        </div>
      )}

      {/* Main Map Workspace */}
      <main className="relative flex-1 w-full h-[calc(100vh-4rem)] overflow-hidden">
        {/* Full-bleed MapLibre GL Heatmap Canvas */}
        <MapLibreHeatmap
          zones={zones}
          incidents={incidents}
          selectedZone={selectedZone}
          onSelectZone={setSelectedZone}
          slotIndex={slotIndex}
        />

        {/* Quick Junction Search & Fly-To Bar */}
        <ZoneSearchBar
          zones={zones}
          onSelectZone={(zone) => setSelectedZone(zone)}
        />

        {/* Operator Triage Board (Visible for Operator & Admin) */}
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

        {/* Zone Details & Predicted vs Observed Chart Drawer */}
        <ZoneDrawer
          zone={selectedZone}
          currentRole={currentRole}
          onClose={() => setSelectedZone(null)}
          onReportIncidentForZone={(z) => {
            setPreselectedZoneForReport(z);
            setIsReportModalOpen(true);
          }}
        />

        {/* Compact Bottom-Left Congestion Legend */}
        <CongestionLegend />

        {/* 15-Minute Playback Slider (Docked at Bottom Center) */}
        <TimeSlider slotIndex={slotIndex} onSlotChange={setSlotIndex} />

        {/* Violation Reporting Modal */}
        <IncidentModal
          isOpen={isReportModalOpen}
          onClose={() => setIsReportModalOpen(false)}
          zones={zones}
          preselectedZone={preselectedZoneForReport}
          onSubmit={handleReportIncident}
        />

        {/* Account & Role Switcher Modal */}
        <AuthModal
          isOpen={isAuthModalOpen}
          onClose={() => setIsAuthModalOpen(false)}
          currentUser={currentUser}
          onAuthSuccess={handleAuthSuccess}
          onLogout={handleLogout}
        />

        {/* Admin Governance Console (Admin Only) */}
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
