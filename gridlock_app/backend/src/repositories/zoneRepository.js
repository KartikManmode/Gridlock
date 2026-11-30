import { db } from '../config/postgres.js';

export class ZoneRepository {
  static async findAll() {
    return await db.fetchAll('SELECT * FROM zones ORDER BY junction_name ASC');
  }

  static async findById(zoneId) {
    return await db.fetchOne('SELECT * FROM zones WHERE id = $1', [zoneId]);
  }

  static async findByGeohash(geohash) {
    return await db.fetchOne('SELECT * FROM zones WHERE geohash = $1', [geohash]);
  }

  static async create({ geohash, junction_name, latitude, longitude, capacity, zone_tier }) {
    return await db.fetchOne(
      `INSERT INTO zones (geohash, junction_name, latitude, longitude, capacity, current_congestion_level, zone_tier)
       VALUES ($1, $2, $3, $4, $5, 'LOW', $6)
       RETURNING *`,
      [geohash, junction_name, latitude, longitude, capacity || 2000, zone_tier]
    );
  }

  static async updateCongestionLevel(zoneId, level) {
    await db.query(
      'UPDATE zones SET current_congestion_level = $1 WHERE id = $2',
      [level, zoneId]
    );
  }
}
