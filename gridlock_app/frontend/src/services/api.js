const rawEnvUrl = import.meta.env.VITE_API_BASE_URL || '';
const cleanBase = rawEnvUrl.replace(/\/+$/, '');
const API_BASE = cleanBase ? (cleanBase.endsWith('/api') ? cleanBase : `${cleanBase}/api`) : '/api';

const TOKEN_STORAGE_KEY = 'gridlock_auth_token';
const USER_STORAGE_KEY = 'gridlock_auth_user';
const REQUEST_TIMEOUT_MS = 60000;
const ML_TIMEOUT_MS = 65000;

export function getIstDateStr(dateObj = new Date()) {
  const istMs = dateObj.getTime() + 330 * 60 * 1000;
  return new Date(istMs).toISOString().slice(0, 10);
}

export function addDaysIst(dateStr, days) {
  const dt = new Date(`${dateStr}T00:00:00+05:30`);
  dt.setUTCDate(dt.getUTCDate() + days);
  return getIstDateStr(dt);
}

export function getTomorrowIstDate() {
  return addDaysIst(getIstDateStr(new Date()), 1);
}

export function getYesterdayIstDate() {
  return addDaysIst(getIstDateStr(new Date()), -1);
}

export function formatSlotTime(slot) {
  const h = Math.floor(slot / 4);
  const m = (slot % 4) * 15;
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}`;
}

export function formatIstTimestamp(isoStr) {
  if (!isoStr) return 'N/A';
  const dt = new Date(isoStr);
  if (Number.isNaN(dt.getTime())) return String(isoStr);
  return (
    dt.toLocaleString('en-IN', {
      timeZone: 'Asia/Kolkata',
      year: 'numeric',
      month: 'short',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
    }) + ' IST'
  );
}

export function getAuthToken() {
  const token = localStorage.getItem(TOKEN_STORAGE_KEY);
  if (!token || token === 'undefined' || token === 'null') {
    if (token) localStorage.removeItem(TOKEN_STORAGE_KEY);
    return null;
  }
  return token;
}

export function getStoredUser() {
  try {
    const raw = localStorage.getItem(USER_STORAGE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

export function saveAuthSession(token, user) {
  localStorage.setItem(TOKEN_STORAGE_KEY, token);
  localStorage.setItem(USER_STORAGE_KEY, JSON.stringify(user));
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

export const EMPTY_KPIS = {
  total_active_zones: 0,
  average_city_speed_kmh: null,
  city_wide_congestion_index: null,
  active_incidents_count: 0,
  dispatched_units_count: 0,
  recent_forecasts_count: 0,
  highest_congestion_zone: 'None',
};

export async function fetchDashboardData() {
  const res = await fetch(`${API_BASE}/analytics/dashboard`, { signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS) });
  if (!res.ok) {
    throw new Error(`Dashboard request failed (HTTP ${res.status})`);
  }
  return await res.json();
}

export async function fetchZones() {
  const res = await fetch(`${API_BASE}/zones`, { signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS) });
  if (!res.ok) {
    throw new Error(`Zones request failed (HTTP ${res.status})`);
  }
  return await res.json();
}

export async function fetchIncidents() {
  const res = await fetch(`${API_BASE}/incidents`, { signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS) });
  if (!res.ok) {
    throw new Error(`Incidents request failed (HTTP ${res.status})`);
  }
  const data = await res.json();
  return Array.isArray(data) ? data : [];
}

export async function reportIncident(payload) {
  const res = await fetch(`${API_BASE}/incidents`, {
    method: 'POST',
    headers: getAuthHeaders(),
    body: JSON.stringify(payload),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Failed to report incident (HTTP ${res.status})`);
  }
  return data.incident;
}

export async function dispatchOfficer(incidentId, badgeNumber) {
  const res = await fetch(`${API_BASE}/dispatch`, {
    method: 'POST',
    headers: getAuthHeaders(),
    body: JSON.stringify({ incident_id: incidentId, officer_badge_number: badgeNumber }),
  });
  if (!res.ok) {
    const errData = await res.json().catch(() => ({}));
    throw new Error(errData.detail || `Dispatch failed (HTTP ${res.status})`);
  }
  return true;
}

export async function resolveIncident(incidentId, resolutionNotes = 'Bottleneck cleared and traffic restored.') {
  const res = await fetch(`${API_BASE}/dispatch/resolve`, {
    method: 'POST',
    headers: getAuthHeaders(),
    body: JSON.stringify({ incident_id: incidentId, resolution_notes: resolutionNotes }),
  });
  if (!res.ok) {
    const errData = await res.json().catch(() => ({}));
    throw new Error(errData.detail || `Resolve failed (HTTP ${res.status})`);
  }
  return true;
}

export async function fetchDayForecast(date, zone = null) {
  const qs = new URLSearchParams();
  if (date) qs.set('date', date);
  if (zone !== null && zone !== undefined && `${zone}`.trim() !== '') qs.set('zone', `${zone}`);
  const res = await fetch(`${API_BASE}/forecast/day?${qs.toString()}`, {
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Failed to load stored forecast (HTTP ${res.status})`);
  }
  return await res.json();
}

export async function fetchDayEvaluation(date, zone = null) {
  const qs = new URLSearchParams();
  if (date) qs.set('date', date);
  if (zone !== null && zone !== undefined && `${zone}`.trim() !== '') qs.set('zone', `${zone}`);
  const res = await fetch(`${API_BASE}/forecast/day/evaluation?${qs.toString()}`, {
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Failed to load evaluation (HTTP ${res.status})`);
  }
  return await res.json();
}

export async function fetchWhatIfForecast({ date, zone = null, weather = null, temperature = null }) {
  const res = await fetch(`${API_BASE}/forecast/day/whatif`, {
    method: 'POST',
    headers: getAuthHeaders(),
    body: JSON.stringify({
      date,
      zone,
      ...(weather ? { weather } : {}),
      ...(temperature !== null && temperature !== '' && !Number.isNaN(Number(temperature))
        ? { temperature: Number(temperature) }
        : {}),
    }),
    signal: AbortSignal.timeout(ML_TIMEOUT_MS),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `What-if forecast failed (HTTP ${res.status})`);
  }
  return data;
}

export async function regenerateDayForecast({ date, zone = null }) {
  const res = await fetch(`${API_BASE}/forecast/day/regenerate`, {
    method: 'POST',
    headers: getAuthHeaders(),
    body: JSON.stringify({ date, zone }),
    signal: AbortSignal.timeout(ML_TIMEOUT_MS),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Regenerate failed (HTTP ${res.status})`);
  }
  return data;
}

export async function fetchModelInfo() {
  try {
    const res = await fetch(`${API_BASE}/model/info`, {
      headers: getAuthHeaders(),
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
    if (res.ok) {
      return await res.json();
    }
  } catch (err) {
    console.warn('[API] Failed to fetch /model/info:', err.message);
  }
  return null;
}

export async function loginUser(email, password) {
  const res = await fetch(`${API_BASE}/auth/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Authentication failed (HTTP ${res.status}).`);
  const token = data.access_token || data.token;
  if (!token || !data.user) {
    throw new Error('Invalid login response from server.');
  }
  saveAuthSession(token, data.user);
  return { user: data.user, token, permissions: data.permissions };
}

export async function registerUser(nameOrPayload, emailArg, passwordArg) {
  const payload =
    typeof nameOrPayload === 'object' && nameOrPayload !== null
      ? nameOrPayload
      : { name: nameOrPayload, email: emailArg, password: passwordArg };
  const res = await fetch(`${API_BASE}/auth/register`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Registration failed (HTTP ${res.status}).`);
  const token = data.access_token || data.token || null;
  const user = data.user || data;
  if (token && user) {
    saveAuthSession(token, user);
  }
  return { user, token };
}

export async function syncSession() {
  const token = getAuthToken();
  if (!token) return null;
  try {
    const res = await fetch(`${API_BASE}/auth/me`, {
      headers: { Authorization: `Bearer ${token}` },
    });
    if (!res.ok) {
      clearAuthSession();
      return null;
    }
    const data = await res.json();
    const freshToken = data.access_token || data.token || token;
    if (freshToken && data.user) {
      saveAuthSession(freshToken, data.user);
    }
    return data.user;
  } catch {
    return getStoredUser();
  }
}

export async function fetchUsers() {
  const res = await fetch(`${API_BASE}/auth/users`, {
    headers: getAuthHeaders(),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Failed to fetch users (HTTP ${res.status}).`);
  return data;
}

export async function updateUserRole(userId, role) {
  const res = await fetch(`${API_BASE}/auth/users/${userId}/role`, {
    method: 'PATCH',
    headers: getAuthHeaders(),
    body: JSON.stringify({ role }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Failed to update role (HTTP ${res.status}).`);
  return data;
}

export async function createZone(payload) {
  const res = await fetch(`${API_BASE}/zones`, {
    method: 'POST',
    headers: getAuthHeaders(),
    body: JSON.stringify(payload),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Failed to create zone (HTTP ${res.status}).`);
  return data.zone || data;
}

export async function fetchSystemHealth() {
  try {
    const res = await fetch(`${API_BASE}/analytics/health`, {
      headers: getAuthHeaders(),
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
    if (res.ok) return await res.json();
  } catch {
    // offline
  }
  return { status: 'UNAVAILABLE', postgres_connected: false, mongo_connected: false };
}

export async function fetchPipelineHealth() {
  try {
    const res = await fetch(`${API_BASE}/health/pipeline`, {
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
    if (res.ok) return await res.json();
  } catch {
    // offline
  }
  return null;
}
