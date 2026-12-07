import { useEffect, useState } from 'react';
import { X, MapPin, Users, Activity, Plus, Shield, Database } from 'lucide-react';
import { fetchUsers, updateUserRole, createZone, fetchSystemHealth } from '../services/api';
import { decodeGeohash } from '../utils/geohash';

export const AdminPanel = ({ isOpen, onClose, zones, onZoneCreated }) => {
  const [activeTab, setActiveTab] = useState('zones'); // 'zones' | 'users' | 'health'
  const [users, setUsers] = useState([]);
  const [health, setHealth] = useState(null);
  const [statusMsg, setStatusMsg] = useState('');
  const [errorMsg, setErrorMsg] = useState('');

  // New Zone Form State
  const [geohash, setGeohash] = useState('');
  const [junctionName, setJunctionName] = useState('');
  const [latitude, setLatitude] = useState('');
  const [longitude, setLongitude] = useState('');
  const [capacity, setCapacity] = useState('2200');
  const [submittingZone, setSubmittingZone] = useState(false);

  const handleGeohashChange = (val) => {
    const clean = val.trim().toLowerCase();
    setGeohash(val);
    if (clean.length >= 4 && /^[0-9b-hjkmnp-z]+$/.test(clean)) {
      const decoded = decodeGeohash(clean);
      setLatitude(decoded.lat.toFixed(6));
      setLongitude(decoded.lon.toFixed(6));
    }
  };

  useEffect(() => {
    if (!isOpen) return;
    setErrorMsg('');
    setStatusMsg('');
    if (activeTab === 'users') {
      fetchUsers().then(setUsers).catch((err) => setErrorMsg(err.message || 'Failed to fetch users.'));
    } else if (activeTab === 'health') {
      fetchSystemHealth().then(setHealth);
    }
  }, [isOpen, activeTab]);

  if (!isOpen) return null;

  const handleRoleUpdate = async (userId, newRole) => {
    setErrorMsg('');
    setStatusMsg('');
    try {
      await updateUserRole(userId, newRole);
      setUsers((prev) => prev.map((u) => (u.id === userId ? { ...u, role: newRole } : u)));
      setStatusMsg(`Updated user #${userId} role to ${newRole}.`);
    } catch (err) {
      setErrorMsg(err.message);
    }
  };

  const handleCreateZone = async (e) => {
    e.preventDefault();
    setErrorMsg('');
    setStatusMsg('');
    setSubmittingZone(true);
    try {
      const created = await createZone({
        geohash: geohash.trim().toLowerCase(),
        junction_name: junctionName.trim(),
        latitude: latitude !== '' ? parseFloat(latitude) : undefined,
        longitude: longitude !== '' ? parseFloat(longitude) : undefined,
        capacity: parseInt(capacity, 10) || 2000,
      });
      onZoneCreated(created);
      setStatusMsg(`Zone '${created.junction_name}' added at (${created.latitude}, ${created.longitude}).`);
      setGeohash('');
      setJunctionName('');
      setLatitude('');
      setLongitude('');
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setSubmittingZone(false);
    }
  };

  return (
    <div className="fixed inset-0 z-40 flex items-center justify-center bg-slate-950/75 backdrop-blur-sm p-4">
      <div className="w-full max-w-2xl rounded-2xl bg-slate-900 border border-amber-500/30 shadow-2xl overflow-hidden flex flex-col max-h-[85vh] text-slate-100">
        {/* Header */}
        <div className="px-6 py-4 border-b border-slate-800 flex items-center justify-between bg-slate-950/60">
          <div className="flex items-center space-x-2.5">
            <div className="p-2 rounded-lg bg-amber-500/10 border border-amber-500/30 text-amber-400">
              <Shield className="w-5 h-5" />
            </div>
            <div>
              <h2 className="font-bold text-base text-white">Admin Governance Console</h2>
              <p className="text-xs text-slate-400">Zone provisioning, RBAC user management & system telemetry</p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Tabs */}
        <div className="flex border-b border-slate-800 bg-slate-950/40 px-6 text-xs font-semibold">
          {[
            { id: 'zones', label: `Zones (${zones.length})`, icon: MapPin },
            { id: 'users', label: 'Users & RBAC', icon: Users },
            { id: 'health', label: 'System Health', icon: Activity },
          ].map((tab) => {
            const Icon = tab.icon;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`flex items-center space-x-1.5 px-4 py-3 border-b-2 transition-all cursor-pointer ${
                  activeTab === tab.id
                    ? 'border-amber-400 text-amber-300'
                    : 'border-transparent text-slate-400 hover:text-slate-200'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>

        {/* Feedback Banners */}
        <div className="px-6 pt-3">
          {statusMsg && (
            <div className="px-3 py-2 rounded-xl bg-emerald-500/10 border border-emerald-500/30 text-emerald-300 text-xs">
              {statusMsg}
            </div>
          )}
          {errorMsg && (
            <div className="px-3 py-2 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs">
              {errorMsg}
            </div>
          )}
        </div>

        {/* Body */}
        <div className="p-6 overflow-y-auto flex-1 text-xs space-y-5">
          {activeTab === 'zones' && (
            <div className="space-y-4">
              <form onSubmit={handleCreateZone} className="p-4 rounded-xl bg-slate-950/70 border border-slate-800 space-y-3">
                <div className="font-bold text-slate-200 flex items-center space-x-1.5">
                  <Plus className="w-4 h-4 text-amber-400" />
                  <span>Provision New Traffic Zone</span>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="block text-slate-400 mb-1">Junction Name</label>
                    <input
                      type="text"
                      required
                      value={junctionName}
                      onChange={(e) => setJunctionName(e.target.value)}
                      placeholder="e.g. Ejipura Signal"
                      className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white focus:outline-none focus:border-amber-400"
                    />
                  </div>
                  <div>
                    <label className="block text-slate-400 mb-1">Geohash (auto-fills Lat/Lon)</label>
                    <input
                      type="text"
                      required
                      value={geohash}
                      onChange={(e) => handleGeohashChange(e.target.value)}
                      placeholder="e.g. tdr1u33x"
                      className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white font-mono focus:outline-none focus:border-amber-400"
                    />
                  </div>
                  <div>
                    <label className="block text-slate-400 mb-1">Latitude</label>
                    <input
                      type="number"
                      step="any"
                      required
                      value={latitude}
                      onChange={(e) => setLatitude(e.target.value)}
                      placeholder="e.g. 12.9719"
                      className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white font-mono focus:outline-none focus:border-amber-400"
                    />
                  </div>
                  <div>
                    <label className="block text-slate-400 mb-1">Longitude</label>
                    <input
                      type="number"
                      step="any"
                      required
                      value={longitude}
                      onChange={(e) => setLongitude(e.target.value)}
                      placeholder="e.g. 77.5327"
                      className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white font-mono focus:outline-none focus:border-amber-400"
                    />
                  </div>
                </div>
                <div className="flex items-end justify-between gap-3">
                  <div className="w-40">
                    <label className="block text-slate-400 mb-1">Capacity (vehicles/hr)</label>
                    <input
                      type="number"
                      required
                      value={capacity}
                      onChange={(e) => setCapacity(e.target.value)}
                      className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white font-mono focus:outline-none focus:border-amber-400"
                    />
                  </div>
                  <button
                    type="submit"
                    disabled={submittingZone}
                    className="px-4 py-2 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold cursor-pointer disabled:opacity-50"
                  >
                    {submittingZone ? 'Creating...' : 'Add Zone'}
                  </button>
                </div>
              </form>

              <div className="space-y-1.5">
                <div className="font-semibold text-slate-400 uppercase tracking-wider text-[10px]">
                  Active Monitored Junctions
                </div>
                <div className="max-h-48 overflow-y-auto space-y-1.5 pr-1">
                  {zones.map((z) => (
                    <div
                      key={z.id}
                      className="flex items-center justify-between px-3 py-2 rounded-lg bg-slate-950/60 border border-slate-800"
                    >
                      <div>
                        <span className="font-semibold text-white">{z.junction_name}</span>
                        <span className="ml-2 font-mono text-[10px] text-sky-400">{z.geohash}</span>
                      </div>
                      <div className="flex items-center space-x-3 text-[11px] text-slate-400">
                        <span>{z.zone_tier}</span>
                        <span className="font-mono text-slate-300">Cap: {z.capacity}</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {activeTab === 'users' && (
            <div className="space-y-2">
              <div className="font-semibold text-slate-400 uppercase tracking-wider text-[10px]">
                Registered Accounts & Role Assignment
              </div>
              {users.map((u) => (
                <div
                  key={u.id}
                  className="flex items-center justify-between p-3 rounded-xl bg-slate-950/70 border border-slate-800"
                >
                  <div>
                    <div className="font-bold text-white">{u.name}</div>
                    <div className="text-[11px] text-slate-400 font-mono">{u.email}</div>
                  </div>
                  <select
                    value={u.role}
                    onChange={(e) => handleRoleUpdate(u.id, e.target.value)}
                    className="bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs font-semibold text-slate-200 focus:outline-none focus:border-amber-400 cursor-pointer"
                  >
                    <option value="citizen">Citizen</option>
                    <option value="operator">Operator</option>
                    <option value="admin">Admin</option>
                  </select>
                </div>
              ))}
            </div>
          )}

          {activeTab === 'health' && (
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-3">
                <div className="p-4 rounded-xl bg-slate-950/70 border border-slate-800">
                  <div className="flex items-center space-x-2 text-slate-400 mb-1">
                    <Database className="w-4 h-4 text-sky-400" />
                    <span>Neon PostgreSQL</span>
                  </div>
                  <div className={`font-bold text-sm ${health?.postgres_connected ? 'text-emerald-400' : 'text-amber-400'}`}>
                    {health?.postgres_connected ? 'CONNECTED' : 'OFFLINE / DEMO MODE'}
                  </div>
                </div>
                <div className="p-4 rounded-xl bg-slate-950/70 border border-slate-800">
                  <div className="flex items-center space-x-2 text-slate-400 mb-1">
                    <Database className="w-4 h-4 text-emerald-400" />
                    <span>MongoDB Atlas</span>
                  </div>
                  <div className={`font-bold text-sm ${health?.mongo_connected ? 'text-emerald-400' : 'text-amber-400'}`}>
                    {health?.mongo_connected ? 'CONNECTED' : 'OFFLINE / DEMO MODE'}
                  </div>
                </div>
              </div>

              <div className="p-4 rounded-xl bg-slate-950/70 border border-slate-800 space-y-2">
                <div className="flex items-center justify-between">
                  <div className="font-bold text-slate-200">Learned Ensemble Weights</div>
                  <div className="text-[10px] font-mono text-slate-400">
                    {health?.model_version || 'unavailable'} ({health?.model_source || 'unknown'})
                  </div>
                </div>
                <div className="grid grid-cols-4 gap-2 font-mono text-center">
                  {Object.entries(health?.ml_weights || {}).map(
                    ([k, v]) => (
                      <div key={k} className="p-2 rounded-lg bg-slate-900 border border-slate-800">
                        <div className="text-[10px] uppercase text-slate-400">{k}</div>
                        <div className="text-sky-400 font-bold">{Math.round(v * 100)}%</div>
                      </div>
                    )
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
