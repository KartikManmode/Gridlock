import { SensorRepository } from '../repositories/sensorRepository.js';
import { ZoneRepository } from '../repositories/zoneRepository.js';
import { CongestionLevel } from './zoneService.js';

export class SensorService {
  static async ingestReading(record) {
    let zoneId = record.zone_id;
    let zone = null;

    if (!zoneId) {
      if (!record.geohash) {
        throw new Error('Must provide either zone_id or geohash.');
      }
      zone = await ZoneRepository.findByGeohash(record.geohash);
      if (!zone) {
        throw new Error(`No registered zone found for geohash '${record.geohash}'.`);
      }
      zoneId = zone.id;
    } else {
      zone = await ZoneRepository.findById(zoneId);
      if (!zone) {
        throw new Error(`No registered zone found for ID ${zoneId}.`);
      }
    }

    const weather = (record.weather_condition || 'CLEAR').toUpperCase();

    // Insert sensor record via Repository
    const inserted = await SensorRepository.insertReading({
      zoneId,
      vehicleCount: record.vehicle_count,
      averageSpeed: record.average_speed,
      weatherCondition: weather,
    });

    // Dynamic congestion level calculation
    const capacity = Math.max(1, zone.capacity || 2000);
    const occupancyRatio = record.vehicle_count / capacity;

    let level = CongestionLevel.LOW;
    if (occupancyRatio >= 0.90) {
      level = CongestionLevel.SEVERE;
    } else if (occupancyRatio >= 0.65) {
      level = CongestionLevel.HIGH;
    } else if (occupancyRatio >= 0.35) {
      level = CongestionLevel.MEDIUM;
    }

    await ZoneRepository.updateCongestionLevel(zoneId, level);

    return inserted;
  }

  static async getRecentReadings(zoneId, limit = 20) {
    return await SensorRepository.findRecentByZone(zoneId, limit);
  }
}
