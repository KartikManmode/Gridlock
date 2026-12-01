/**
 * Plain baseline fallback for day-ahead forecasting when the Python ML service
 * is unavailable: predicts each slot using the same slot 7 days earlier
 * (lag_7d), falling back to lag_24h or 0.35 if absent.
 */
export class BaselineFallback {
  static VERSION = 'fallback_baseline_v1';
  static SOURCE = 'fallback_baseline';

  static predictSlot({ lag7d = null, lag24h = null } = {}) {
    const raw =
      lag7d !== null && lag7d !== undefined
        ? Number(lag7d)
        : lag24h !== null && lag24h !== undefined
        ? Number(lag24h)
        : 0.35;
    const clamped = Math.max(0.02, Math.min(1.0, raw));
    const band = 0.08;
    return {
      predicted: parseFloat(clamped.toFixed(4)),
      p10: parseFloat(Math.max(0.02, clamped - band).toFixed(4)),
      p90: parseFloat(Math.min(1.0, clamped + band).toFixed(4)),
      model_confidence: 0.50,
      model_source: this.SOURCE,
      model_version: this.VERSION,
    };
  }

  static predictDay(dayDValues = [], dayDMinus6Values = []) {
    const out = [];
    for (let slot = 0; slot < 96; slot++) {
      const lag7d = dayDMinus6Values[slot] ?? null;
      const lag24h = dayDValues[slot] ?? null;
      out.push({ slot, ...this.predictSlot({ lag7d, lag24h }) });
    }
    return out;
  }
}
