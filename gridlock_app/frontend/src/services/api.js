const API_BASE = import.meta.env.VITE_API_BASE_URL 
  ? `${import.meta.env.VITE_API_BASE_URL.replace(/\/$/, '')}/api` 
  : '/api';

const TOKEN_STORAGE_KEY = 'gridlock_auth_token';
const USER_STORAGE_KEY = 'gridlock_auth_user';

export function getAuthToken() {
  return localStorage.getItem(TOKEN_STORAGE_KEY);
}

export function getStoredUser() {
  try {
    const raw = localStorage.getItem(USER_STORAGE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

export function setAuthSession(token, user) {
  if (token) localStorage.setItem(TOKEN_STORAGE_KEY, token);
  if (user) localStorage.setItem(USER_STORAGE_KEY, JSON.stringify(user));
}

export function clearAuthSession() {
  localStorage.removeItem(TOKEN_STORAGE_KEY);
  localStorage.removeItem(USER_STORAGE_KEY);
}

function getAuthHeaders(extra = {}) {
  const token = getAuthToken();
  return {
    'Content-Type': 'application/json',
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
    ...extra,
  };
}

export const FALLBACK_USERS = [
  { id: 1, name: 'Control Admin', email: 'admin@gridlock.city', role: 'admin', created_at: '2026-01-10T08:00:00Z' },
  { id: 2, name: 'Traffic Operator', email: 'operator@gridlock.city', role: 'operator', created_at: '2026-01-12T09:30:00Z' },
  { id: 3, name: 'Bangalore Commuter', email: 'citizen@gridlock.city', role: 'citizen', created_at: '2026-02-01T14:15:00Z' },
];

// Realistic fallback zones mapped to actual Bangalore junction coordinates
export const FALLBACK_ZONES = [
  { id: 1, geohash: 'qp02zt', junction_name: 'Silk Board Chokepoint', latitude: 12.9177, longitude: 77.6238, capacity: 3500, current_congestion_level: 'SEVERE', zone_tier: 'Core City' },
  { id: 2, geohash: 'qp02z1', junction_name: 'MG Road Junction', latitude: 12.9756, longitude: 77.6066, capacity: 2200, current_congestion_level: 'HIGH', zone_tier: 'Core City' },
  { id: 3, geohash: 'qp08bj', junction_name: 'Indiranagar 100ft Rd', latitude: 12.9784, longitude: 77.6408, capacity: 1800, current_congestion_level: 'MEDIUM', zone_tier: 'Mid-Ring' },
  { id: 4, geohash: 'qp08gt', junction_name: 'Hebbal Flyover', latitude: 13.0358, longitude: 77.5970, capacity: 3200, current_congestion_level: 'HIGH', zone_tier: 'Mid-Ring' },
  { id: 5, geohash: 'qp02zm', junction_name: 'Koramangala Sony World', latitude: 12.9345, longitude: 77.6266, capacity: 2000, current_congestion_level: 'SEVERE', zone_tier: 'Core City' },
  { id: 6, geohash: 'qp08fz', junction_name: 'Whitefield ITPL Hub', latitude: 12.9855, longitude: 77.7366, capacity: 2800, current_congestion_level: 'HIGH', zone_tier: 'Periphery' },
  { id: 7, geohash: 'qp02zp', junction_name: 'BTM Layout 2nd Stage', latitude: 12.9166, longitude: 77.6101, capacity: 1600, current_congestion_level: 'MEDIUM', zone_tier: 'Core City' },
  { id: 8, geohash: 'qp08by', junction_name: 'Marathahalli Bridge', latitude: 12.9592, longitude: 77.6974, capacity: 2500, current_congestion_level: 'SEVERE', zone_tier: 'Mid-Ring' },
  { id: 9, geohash: 'qp02ys', junction_name: 'Jayanagar 4th Block', latitude: 12.9299, longitude: 77.5824, capacity: 1500, current_congestion_level: 'LOW', zone_tier: 'Core City' },
  { id: 10, geohash: 'qp08gh', junction_name: 'Yeshwantpur Circle', latitude: 13.0250, longitude: 77.5540, capacity: 2400, current_congestion_level: 'MEDIUM', zone_tier: 'Mid-Ring' },
  { id: 11, geohash: 'qp08c1', junction_name: 'Bellandur Ecospace', latitude: 12.9279, longitude: 77.6762, capacity: 3100, current_congestion_level: 'SEVERE', zone_tier: 'Mid-Ring' },
  { id: 12, geohash: 'qp08dk', junction_name: 'KR Puram Tin Factory', latitude: 12.9968, longitude: 77.6695, capacity: 3000, current_congestion_level: 'SEVERE', zone_tier: 'Mid-Ring' },
  { id: 13, geohash: 'qp02ec', junction_name: 'Electronic City Toll', latitude: 12.8452, longitude: 77.6602, capacity: 2900, current_congestion_level: 'HIGH', zone_tier: 'Periphery' },
  { id: 14, geohash: 'qp02mj', junction_name: 'Majestic Central Hub', latitude: 12.9767, longitude: 77.5713, capacity: 2700, current_congestion_level: 'HIGH', zone_tier: 'Core City' },
  { id: 15, geohash: 'qp08mk', junction_name: 'Mekhri Circle', latitude: 13.0127, longitude: 77.5830, capacity: 2300, current_congestion_level: 'MEDIUM', zone_tier: 'Core City' },
  { id: 16, geohash: 'qp02hs', junction_name: 'HSR Agara Junction', latitude: 12.9221, longitude: 77.6435, capacity: 2100, current_congestion_level: 'HIGH', zone_tier: 'Mid-Ring' },
  { id: 17, geohash: 'qp08dm', junction_name: 'Domlur Flyover', latitude: 12.9610, longitude: 77.6387, capacity: 1900, current_congestion_level: 'MEDIUM', zone_tier: 'Core City' },
  { id: 18, geohash: 'qp02sj', junction_name: 'Sarjapur Iblur Signal', latitude: 12.9196, longitude: 77.6612, capacity: 2600, current_congestion_level: 'SEVERE', zone_tier: 'Mid-Ring' },
  { id: 19, geohash: 'qp02bg', junction_name: 'Bannerghatta Meenakshi', latitude: 12.8772, longitude: 77.5955, capacity: 1800, current_congestion_level: 'MEDIUM', zone_tier: 'Periphery' },
  { id: 20, geohash: 'qp08py', junction_name: 'Peenya Industrial Hub', latitude: 13.0285, longitude: 77.5197, capacity: 2500, current_congestion_level: 'HIGH', zone_tier: 'Periphery' },
  { id: 21, geohash: 'qp02vj', junction_name: 'Vijayanagar TTMC', latitude: 12.9716, longitude: 77.5407, capacity: 2300, current_congestion_level: 'HIGH', zone_tier: 'Core City' },
];

export const FALLBACK_KPIS = {
  total_active_zones: 50,
  average_city_speed_kmh: 21.4,
  city_wide_congestion_index: 68.2,
  active_incidents_count: 8,
  dispatched_units_count: 5,
  recent_forecasts_count: 96,
  highest_congestion_zone: 'Silk Board Chokepoint',
};

export const FALLBACK_INCIDENTS = [
  { id: 101, zone_id: 1, junction_name: 'Silk Board Chokepoint', geohash: 'qp02zt', violation_type: 'PARKING', severity: 'HIGH', status: 'DISPATCHED', occurred_at: '10 mins ago', officer_badge_number: 'KA-TP-1042', description: 'Double parking blocking outer bus lane' },
  { id: 102, zone_id: 8, junction_name: 'Marathahalli Bridge', geohash: 'qp08by', violation_type: 'SIGNAL', severity: 'HIGH', status: 'REPORTED', occurred_at: '15 mins ago', description: 'Traffic signal jump causing cross-intersection gridlock' },
  { id: 103, zone_id: 2, junction_name: 'MG Road Junction', geohash: 'qp02z1', violation_type: 'PARKING', severity: 'MEDIUM', status: 'DISPATCHED', occurred_at: '25 mins ago', officer_badge_number: 'KA-TP-2089', description: 'Commercial loading truck parked on footpath' },
  { id: 104, zone_id: 4, junction_name: 'Hebbal Flyover', geohash: 'qp08gt', violation_type: 'SPEEDING', severity: 'LOW', status: 'REPORTED', occurred_at: '40 mins ago', description: 'Vehicle breakdown on ramp' },
];

export async function fetchDashboardData() {
  try {
    const res = await fetch(`${API_BASE}/analytics/dashboard`, { signal: AbortSignal.timeout(3000) });
    if (res.ok) {
      return await res.json();
    }
  } catch (err) {
    // Backend offline / connecting
  }

  // Generate fallback heatmap points
  const heatmap = FALLBACK_ZONES.map(z => ({
    zone_id: z.id,
    junction_name: z.junction_name,
    geohash: z.geohash,
    latitude: z.latitude,
    longitude: z.longitude,
    weight: z.current_congestion_level === 'SEVERE' ? 0.95 : z.current_congestion_level === 'HIGH' ? 0.75 : z.current_congestion_level === 'MEDIUM' ? 0.50 : 0.25,
    congestion_level: z.current_congestion_level,
    active_violations: z.current_congestion_level === 'SEVERE' ? 3 : z.current_congestion_level === 'HIGH' ? 1 : 0
  }));

  return {
    kpis: FALLBACK_KPIS,
    heatmap,
    active_hotspots: [
      { zone_id: 1, junction_name: 'Silk Board Chokepoint', risk_score: 9, active_violation_count: 3 },
      { zone_id: 8, junction_name: 'Marathahalli Bridge', risk_score: 7, active_violation_count: 2 },
      { zone_id: 5, junction_name: 'Koramangala Sony World', risk_score: 6, active_violation_count: 2 },
    ]
  };
}

export async function fetchZones() {
  try {
    const res = await fetch(`${API_BASE}/zones`, { signal: AbortSignal.timeout(3000) });
    if (res.ok) {
      return await res.json();
    }
  } catch (err) {
    // Fallback
  }
  return FALLBACK_ZONES;
}

export async function fetchIncidents() {
  try {
    const res = await fetch(`${API_BASE}/incidents`, { signal: AbortSignal.timeout(3000) });
    if (res.ok) {
      const data = await res.json();
      if (Array.isArray(data) && data.length > 0) return data;
    }
  } catch (err) {
    // Fallback
  }
  return FALLBACK_INCIDENTS;
}

export async function reportIncident(payload) {
  try {
    const res = await fetch(`${API_BASE}/incidents`, {
      method: 'POST',
      headers: getAuthHeaders(),
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      const data = await res.json();
      return data.incident;
    }
  } catch (err) {
    // Local fallback
  }

  return {
    id: Math.floor(Math.random() * 9000) + 1000,
    zone_id: payload.zone_id,
    junction_name: FALLBACK_ZONES.find(z => z.id === payload.zone_id)?.junction_name || 'Urban Zone',
    violation_type: payload.violation_type,
    severity: payload.severity,
    status: 'REPORTED',
    occurred_at: 'Just now',
    description: payload.description,
  };
}

export async function dispatchOfficer(incidentId, badgeNumber) {
  try {
    const res = await fetch(`${API_BASE}/dispatch`, {
      method: 'POST',
      headers: getAuthHeaders(),
      body: JSON.stringify({ incident_id: incidentId, officer_badge_number: badgeNumber }),
    });
    if (res.status === 401 || res.status === 403) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || 'Unauthorized to dispatch units.');
    }
    return res.ok;
  } catch (err) {
    if (err.message.includes('Unauthorized') || err.message.includes('Forbidden') || err.message.includes('Authentication')) {
      throw err;
    }
    return true; // Local simulation when offline
  }
}

export async function resolveIncident(incidentId, resolutionNotes = 'Bottleneck cleared and traffic restored.') {
  try {
    const res = await fetch(`${API_BASE}/dispatch/resolve`, {
      method: 'POST',
      headers: getAuthHeaders(),
      body: JSON.stringify({ incident_id: incidentId, resolution_notes: resolutionNotes }),
    });
    if (res.status === 401 || res.status === 403) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || 'Unauthorized to resolve incidents.');
    }
    return res.ok;
  } catch (err) {
    if (err.message.includes('Unauthorized') || err.message.includes('Forbidden') || err.message.includes('Authentication')) {
      throw err;
    }
    return true; // Local simulation when offline
  }
}

export async function fetchForecast(zoneId, horizonSlots = 1) {
  try {
    const res = await fetch(`${API_BASE}/forecast`, {
      method: 'POST',
      headers: getAuthHeaders(),
      body: JSON.stringify({ zone_id: zoneId, horizon_slots: horizonSlots }),
    });
    if (res.ok) {
      return await res.json();
    }
  } catch (err) {
    console.warn('[API] Failed to fetch live forecast from ML Engine:', err.message);
  }
  return null;
}

export async function fetchModelInfo() {
  try {
    const res = await fetch(`${API_BASE}/model/info`, {
      headers: getAuthHeaders(),
      signal: AbortSignal.timeout(3000),
    });
    if (res.ok) {
      return await res.json();
    }
  } catch (err) {
    console.warn('[API] Failed to fetch /model/info:', err.message);
  }
  return null;
}

export async function fetchZoneSeries(zoneId) {
  try {
    const res = await fetch(`${API_BASE}/forecast/series/${zoneId}`, {
      headers: getAuthHeaders(),
    });
    if (res.ok) {
      const data = await res.json();
      if (data && Array.isArray(data.points)) {
        return data;
      }
    }
  } catch (err) {
    console.warn('[API] Failed to fetch 24h series from ML Engine:', err.message);
  }
  return { points: [], model_source: 'fallback_heuristic', model_version: 'offline' };
}

export async function loginUser(email, password) {
  const res = await fetch(`${API_BASE}/auth/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || 'Invalid email or password.');
  }
  const user = data.user || { email, name: email.split('@')[0], role: data.role };
  setAuthSession(data.access_token, user);
  return { token: data.access_token, user, permissions: data.permissions };
}

export async function registerUser(name, email, password) {
  const res = await fetch(`${API_BASE}/auth/register`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, email, password }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || 'Registration failed.');
  }
  return data;
}

export async function syncSession() {
  const token = getAuthToken();
  if (!token) return null;
  try {
    const res = await fetch(`${API_BASE}/auth/me`, {
      headers: getAuthHeaders(),
      signal: AbortSignal.timeout(4000),
    });
    if (res.status === 401) {
      clearAuthSession();
      return null;
    }
    if (res.ok) {
      const data = await res.json();
      if (data.access_token && data.user) {
        setAuthSession(data.access_token, data.user);
        return data.user;
      }
    }
  } catch {
    // Keep existing session when backend is offline
  }
  return getStoredUser();
}

export async function fetchUsers() {
  try {
    const res = await fetch(`${API_BASE}/auth/users`, {
      headers: getAuthHeaders(),
      signal: AbortSignal.timeout(3000),
    });
    if (res.ok) return await res.json();
  } catch {
    // Fallback when offline
  }
  return FALLBACK_USERS;
}

export async function updateUserRole(userId, role) {
  const res = await fetch(`${API_BASE}/auth/users/${userId}/role`, {
    method: 'PATCH',
    headers: getAuthHeaders(),
    body: JSON.stringify({ role }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Failed to update role (HTTP ${res.status}).`);
  }
  return data;
}

export async function createZone(payload) {
  try {
    const res = await fetch(`${API_BASE}/zones`, {
      method: 'POST',
      headers: getAuthHeaders(),
      body: JSON.stringify(payload),
    });
    if (res.ok) return await res.json();
    const errData = await res.json().catch(() => ({}));
    if (res.status === 400 || res.status === 401 || res.status === 403) {
      throw new Error(errData.detail || 'Failed to create zone.');
    }
  } catch (err) {
    if (err.message && !err.message.includes('fetch')) throw err;
  }
  return {
    id: Math.floor(Math.random() * 900) + 100,
    ...payload,
    current_congestion_level: 'LOW',
    zone_tier: 'Mid-Ring',
  };
}

export async function fetchSystemHealth() {
  try {
    const res = await fetch(`${API_BASE}/analytics/health`, {
      headers: getAuthHeaders(),
      signal: AbortSignal.timeout(3000),
    });
    if (res.ok) return await res.json();
  } catch {
    // Fallback
  }
  return {
    status: 'OFFLINE_DEMO',
    postgres_connected: false,
    mongo_connected: false,
    uptime_seconds: 0,
    model_source: 'fallback_heuristic',
    ml_weights: {},
  };
}
