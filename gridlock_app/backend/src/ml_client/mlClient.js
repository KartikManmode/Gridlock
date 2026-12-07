import { config } from '../config/env.js';

const DEFAULT_TIMEOUT_MS = 45000;
const CIRCUIT_FAILURE_THRESHOLD = 3;
const CIRCUIT_COOLDOWN_MS = 30000;
const MODEL_INFO_CACHE_MS = 60000;

/**
 * Ensure baseUrl includes a protocol; Render private hostport omits scheme.
 */
export function normalizeBaseUrl(rawUrl) {
  const cleaned = (rawUrl || '').trim().replace(/\/+$/, '');
  if (!cleaned) return '';
  if (/^https?:\/\//i.test(cleaned)) return cleaned;
  return `http://${cleaned}`;
}

function formatFetchError(err) {
  const causeMsg = err?.cause?.code || err?.cause?.message;
  if (causeMsg && !String(err.message || '').includes(String(causeMsg))) {
    return `${err.message || 'ML service request failed'} (${causeMsg})`;
  }
  return err?.message || 'ML service request failed';
}

export class MLClient {
  constructor({
    baseUrl = config.ML_SERVICE_URL,
    internalKey = config.ML_INTERNAL_KEY,
    timeoutMs = DEFAULT_TIMEOUT_MS,
    fetchImpl = fetch,
  } = {}) {
    this.baseUrl = normalizeBaseUrl(baseUrl);
    this.internalKey = internalKey || '';
    this.timeoutMs = timeoutMs;
    this.fetchImpl = fetchImpl;

    this.consecutiveFailures = 0;
    this.circuitOpenedAt = 0;
    this.modelInfoCache = null;
    this.modelInfoCachedAt = 0;
  }

  isCircuitOpen() {
    if (this.consecutiveFailures < CIRCUIT_FAILURE_THRESHOLD) return false;
    if (Date.now() - this.circuitOpenedAt >= CIRCUIT_COOLDOWN_MS) {
      return false;
    }
    return true;
  }

  recordSuccess() {
    this.consecutiveFailures = 0;
    this.circuitOpenedAt = 0;
  }

  recordFailure() {
    this.consecutiveFailures += 1;
    if (this.consecutiveFailures >= CIRCUIT_FAILURE_THRESHOLD) {
      this.circuitOpenedAt = Date.now();
    }
  }

  resetCircuit() {
    this.consecutiveFailures = 0;
    this.circuitOpenedAt = 0;
    this.modelInfoCache = null;
    this.modelInfoCachedAt = 0;
  }

  async _request(path, options = {}) {
    if (!this.baseUrl) {
      throw new Error('ML_SERVICE_URL is not configured.');
    }
    if (this.isCircuitOpen()) {
      throw new Error('ML service circuit breaker is OPEN.');
    }

    const headers = {
      'Content-Type': 'application/json',
      ...(this.internalKey ? { 'X-Internal-Key': this.internalKey } : {}),
      ...(options.headers || {}),
    };

    const maxAttempts = 2;
    let lastError = null;

    for (let attempt = 1; attempt <= maxAttempts; attempt++) {
      try {
        const res = await this.fetchImpl(`${this.baseUrl}${path}`, {
          method: options.method || 'GET',
          headers,
          body: options.body ? JSON.stringify(options.body) : undefined,
          signal: AbortSignal.timeout(this.timeoutMs),
        });

        if (res.ok) {
          const data = await res.json();
          this.recordSuccess();
          return data;
        }

        const errText = await res.text().catch(() => '');
        const err = new Error(`ML service HTTP ${res.status}: ${errText}`);
        if (res.status >= 400 && res.status < 500) {
          this.recordFailure();
          throw err;
        }
        lastError = err;
      } catch (err) {
        const detailed = new Error(formatFetchError(err));
        detailed.name = err?.name || 'Error';
        lastError = detailed;
        if (err.message && err.message.startsWith('ML service HTTP 4')) {
          throw err;
        }
        if (err?.name === 'TimeoutError' || err?.name === 'AbortError') {
          break;
        }
      }
    }

    this.recordFailure();
    throw lastError || new Error('ML service request failed.');
  }

  async getHealth() {
    return await this._request('/health', { method: 'GET' });
  }

  async forecastDay(payload) {
    return await this._request('/forecast/day', { method: 'POST', body: payload });
  }

  async getModelInfo({ bypassCache = false } = {}) {
    if (!bypassCache && this.modelInfoCache && Date.now() - this.modelInfoCachedAt < MODEL_INFO_CACHE_MS) {
      return this.modelInfoCache;
    }
    const info = await this._request('/model/info', { method: 'GET' });
    this.modelInfoCache = info;
    this.modelInfoCachedAt = Date.now();
    return info;
  }
}

export const mlClient = new MLClient();
