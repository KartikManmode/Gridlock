import { ZoneRepository } from '../repositories/zoneRepository.js';
import { decodeGeohash, classifyZoneTier } from '../utils/geospatial.js';

export const CongestionLevel = {
  LOW: 'LOW',
  MEDIUM: 'MEDIUM',
  HIGH: 'HIGH',
  SEVERE: 'SEVERE',
};

export class ZoneService {
  static async getAllZones() {
    return await ZoneRepository.findAll();
  }

  static async getZoneById(zoneId) {
    return await ZoneRepository.findById(zoneId);
  }

  static async getZoneByGeohash(geohash) {
    return await ZoneRepository.findByGeohash(geohash);
  }

  static async createZone({ geohash, junction_name, latitude, longitude, capacity }) {
    const existing = await this.getZoneByGeohash(geohash);
    if (existing) {
      throw new Error(`Zone with geohash '${geohash}' already exists (ID: ${existing.id}).`);
    }

    let lat = latitude;
    let lon = longitude;
    if (lat === undefined || lon === undefined) {
      const decoded = decodeGeohash(geohash);
      lat = decoded.lat;
      lon = decoded.lon;
    }

    const tier = classifyZoneTier(lat, lon);

    return await ZoneRepository.create({
      geohash,
      junction_name,
      latitude: lat,
      longitude: lon,
      capacity,
      zone_tier: tier,
    });
  }

  static async updateCongestionLevel(zoneId, level) {
    await ZoneRepository.updateCongestionLevel(zoneId, level);
  }

  static async getZoneMetadata(zoneId) {
    const zone = await this.getZoneById(zoneId);
    if (!zone) {
      throw new Error(`Zone with ID ${zoneId} not found.`);
    }
    const tier = zone.zone_tier || classifyZoneTier(zone.latitude, zone.longitude);
    return { ...zone, zone_tier: tier };
  }
}
