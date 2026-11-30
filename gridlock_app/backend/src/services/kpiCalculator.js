import { AnalyticsRepository } from '../repositories/analyticsRepository.js';

export class KPICalculator {
  static async calculateSummaryKPIs() {
    // Total Zones (D2)
    const zones = await AnalyticsRepository.getZonesForKpi();
    const totalZones = zones.length;

    // Average speed from latest sensor logs (D2)
    const speedRow = await AnalyticsRepository.getSpeedAggregates(100);
    const avgSpeed =
      speedRow && speedRow.avg_spd !== null
        ? parseFloat(Number(speedRow.avg_spd).toFixed(2))
        : 38.5;

    // City-wide Congestion Index from latest prediction logs (D3)
    const predRow = await AnalyticsRepository.getPredictionAggregates(50);
    const avgCong =
      predRow && predRow.avg_cong !== null
        ? parseFloat(Number(predRow.avg_cong).toFixed(2))
        : 42.0;
    const predCnt = predRow && predRow.pred_cnt ? parseInt(predRow.pred_cnt, 10) : 0;

    // Incidents & Dispatches (D4)
    const incRow = await AnalyticsRepository.getIncidentStatusCounts();
    const activeInc = incRow && incRow.active_inc ? parseInt(incRow.active_inc, 10) : 0;
    const dispatchedInc =
      incRow && incRow.dispatched_inc ? parseInt(incRow.dispatched_inc, 10) : 0;

    // Highest Congestion Zone
    const highestZone = await AnalyticsRepository.getHighestCongestionZone();
    const highestName = highestZone
      ? highestZone.junction_name
      : zones.length > 0
      ? zones[0].junction_name
      : 'None';

    return {
      total_active_zones: totalZones,
      average_city_speed_kmh: avgSpeed,
      city_wide_congestion_index: avgCong,
      active_incidents_count: activeInc,
      dispatched_units_count: dispatchedInc,
      recent_forecasts_count: predCnt,
      highest_congestion_zone: highestName,
    };
  }
}
