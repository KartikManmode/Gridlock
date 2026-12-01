import { db } from '../config/postgres.js';
import { mongo } from '../config/mongo.js';

export class PredictionRepository {
  // PostgreSQL Operations
  static async insertPostgresLog({
    zoneId,
    requestedBy,
    targetTimestamp,
    horizonSlots = 1,
    predictedVolume,
    congestionIndex,
    confidence,
    modelSource = 'trained',
    modelVersion = 'unknown',
  }) {
    return await db.fetchOne(
      `INSERT INTO prediction_logs 
       (zone_id, requested_by, target_timestamp, horizon_slots, predicted_volume, congestion_index, model_confidence, model_source, model_version)
       VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
       RETURNING id`,
      [
        zoneId,
        requestedBy,
        targetTimestamp,
        horizonSlots,
        predictedVolume,
        congestionIndex,
        confidence,
        modelSource,
        modelVersion,
      ]
    );
  }

  static async findRecentPostgresLogs(limit = 50) {
    return await db.fetchAll(
      `SELECT p.*, z.junction_name, z.geohash, z.latitude, z.longitude
       FROM prediction_logs p
       JOIN zones z ON p.zone_id = z.id
       ORDER BY p.created_at DESC LIMIT $1`,
      [limit]
    );
  }

  // MongoDB Operations
  static async insertMongoDoc(doc) {
    return await mongo.insertPrediction(doc);
  }

  static async findMongoSlot(targetTimestamp) {
    return await mongo.getPredictionsForSlot(targetTimestamp);
  }

  static async findMongoSeries(zoneId, limit = 96) {
    return await mongo.getZoneForecastSeries(zoneId, limit);
  }

  static async findRecentMongoDocs(limit = 50) {
    const col = await mongo.getPredictionLogsCollection();
    return col ? await col.find({}, { projection: { _id: 0 } }).limit(limit).toArray() : [];
  }

  static async isMongoConnected() {
    return await mongo.isConnected();
  }
}
