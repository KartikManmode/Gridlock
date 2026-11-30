import { AnalyticsRepository } from '../repositories/analyticsRepository.js';

export class HotspotAnalyzer {
  static async getActiveHotspots(limit = 10) {
    return await AnalyticsRepository.getActiveHotspots(limit);
  }
}
