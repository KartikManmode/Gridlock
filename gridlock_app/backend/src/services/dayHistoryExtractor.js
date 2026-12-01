import { SensorRepository } from '../repositories/sensorRepository.js';
import { ZoneService } from './zoneService.js';
import { addDaysIstDateStr, istDateBoundsUtc, toIstSlot } from '../utils/istTime.js';

const EXPECTED_SLOTS_PER_DAY = 96;
const DEGRADED_COMPLETENESS_THRESHOLD = 0.95;

/**
 * Extracts aligned 96-slot historical arrays for day-ahead (D+1) forecasting.
 * Strictly causal: only queries readings with recorded_at < targetDate 00:00 IST.
 */
export class DayHistoryExtractor {
  /**
   * Align DB rows for a given IST date into a 96-element array (slots 0..95)
   * plus latest observed weather/temperature on that day.
   */
  static alignDaySlots(records, dateStr, capacity) {
    const slots = new Array(EXPECTED_SLOTS_PER_DAY).fill(null);
    const weathers = new Array(EXPECTED_SLOTS_PER_DAY).fill(null);
    const temperatures = new Array(EXPECTED_SLOTS_PER_DAY).fill(null);
    let filled = 0;

    for (const r of records) {
      const dt = new Date(r.recorded_at);
      if (Number.isNaN(dt.getTime())) continue;
      const ist = toIstSlot(dt);
      if (ist.dateStr !== dateStr) continue;
      if (slots[ist.slotOfDay] === null) filled += 1;
      const demand = Math.max(0.0, Math.min(1.0, r.vehicle_count / capacity));
      slots[ist.slotOfDay] = parseFloat(demand.toFixed(6));
      weathers[ist.slotOfDay] = r.weather_condition || null;
      temperatures[ist.slotOfDay] =
        r.temperature !== null && r.temperature !== undefined ? Number(r.temperature) : null;
    }

    return {
      slots,
      weathers,
      temperatures,
      filledCount: filled,
      completeness: filled / EXPECTED_SLOTS_PER_DAY,
    };
  }

  /**
   * Extract day D (T-1) and day D-6 (T-7) 96-slot arrays for all zones (or one zone).
   * Guarantees zero future leakage by bounding queries strictly below T 00:00 IST.
   */
  static async extractForTargetDay(targetDateStr, zoneIdFilter = null) {
    const dayDStr = addDaysIstDateStr(targetDateStr, -1);
    const dayDMinus6Str = addDaysIstDateStr(targetDateStr, -7);

    const dBounds = istDateBoundsUtc(dayDStr);
    const d6Bounds = istDateBoundsUtc(dayDMinus6Str);

    const allZones = await ZoneService.getAllZones();
    const zones =
      zoneIdFilter !== null && zoneIdFilter !== undefined
        ? allZones.filter((z) => z.id === Number(zoneIdFilter))
        : allZones;

    const perZone = [];
    let totalDayDFilled = 0;

    for (const zone of zones) {
      const capacity = Math.max(1, zone.capacity || 2000);
      const [dayDRecords, dayD6Records] = await Promise.all([
        SensorRepository.findWindowByZone(zone.id, dBounds.startUtcIso, dBounds.endUtcIso),
        SensorRepository.findWindowByZone(zone.id, d6Bounds.startUtcIso, d6Bounds.endUtcIso),
      ]);

      const alignedD = this.alignDaySlots(dayDRecords, dayDStr, capacity);
      const alignedD6 = this.alignDaySlots(dayD6Records, dayDMinus6Str, capacity);
      totalDayDFilled += alignedD.filledCount;

      perZone.push({
        zone_id: zone.id,
        geohash: zone.geohash,
        junction_name: zone.junction_name,
        capacity,
        day_d_values: alignedD.slots,
        day_d_minus_6_values: alignedD6.slots,
        day_d_weathers: alignedD.weathers,
        day_d_temperatures: alignedD.temperatures,
        day_d_completeness: parseFloat(alignedD.completeness.toFixed(4)),
        day_d_minus_6_completeness: parseFloat(alignedD6.completeness.toFixed(4)),
        stale_input: alignedD.filledCount === 0 || alignedD.completeness < DEGRADED_COMPLETENESS_THRESHOLD,
      });
    }

    const expectedTotal = Math.max(1, zones.length * EXPECTED_SLOTS_PER_DAY);
    const overallCompleteness = totalDayDFilled / expectedTotal;

    return {
      target_date: targetDateStr,
      day_d: dayDStr,
      day_d_minus_6: dayDMinus6Str,
      overall_day_d_completeness: parseFloat(overallCompleteness.toFixed(4)),
      stale_input: totalDayDFilled === 0,
      input_quality: overallCompleteness < DEGRADED_COMPLETENESS_THRESHOLD ? 'degraded' : 'ok',
      zones: perZone,
    };
  }
}
