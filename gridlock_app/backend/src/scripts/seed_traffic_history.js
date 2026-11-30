import { db } from '../config/postgres.js';
import { mongo } from '../config/mongo.js';
import { ZoneService } from '../services/zoneService.js';
import { DataStreamEngine } from '../services/dataStreamEngine.js';
import { MLEngine } from '../ml_engine/inference.js';

async function seedHistory() {
  console.log('Seeding 24-hour historical sensor telemetry & ML predictions from Bangalore dataset...');

  try {
    DataStreamEngine.loadDataset();
    const zones = await ZoneService.getAllZones();
    console.log(`Loaded ${zones.length} zones for historical backfill.`);

    const now = new Date();
    let totalSensors = 0;
    let totalPredictions = 0;

    // We generate 96 slots (every 15 mins) across the past 24 hours
    for (const zone of zones) {
      const sensorInserts = [];
      const predictionInserts = [];

      for (let i = 95; i >= 0; i--) {
        const slotTime = new Date(now.getTime() - i * 15 * 60 * 1000);
        const hour = slotTime.getHours();
        const minute = slotTime.getMinutes();
        const slotMin = Math.floor(minute / 15) * 15;

        const record = DataStreamEngine.getTrainingReading(zone.geohash, hour, slotMin);
        const capacity = zone.capacity || 2000;
        const vehicleCount = Math.max(15, Math.round(record.demand * capacity));
        const speed = Math.max(10, Math.round(65.0 * (1.0 - record.demand * 0.75)));
        const weather = (record.weather || 'CLEAR').toUpperCase();

        // Sensor record
        sensorInserts.push([
          zone.id,
          vehicleCount,
          speed,
          weather,
          slotTime.toISOString()
        ]);

        // ML inference
        const fv = {
          zone_id: zone.id,
          geohash: zone.geohash,
          latitude: zone.latitude,
          longitude: zone.longitude,
          capacity: zone.capacity,
          zone_tier: zone.zone_tier || 'Core City',
          hour: hour,
          minute: slotMin,
          lag_15m_demand: record.demand,
          lag_30m_demand: record.demand,
          lag_24h_demand: record.demand,
          rolling_mean_demand: record.demand,
          weather_condition: weather,
          temperature: record.temp || 26.5,
          active_incidents: 0,
          is_artery: zone.capacity >= 2000,
        };

        const mlRes = MLEngine.predict(fv);
        const predictedVolume = Math.round(mlRes.predictedVolume * capacity);
        const congestionIndex = parseFloat((mlRes.predictedVolume * 100).toFixed(2));

        predictionInserts.push([
          zone.id,
          null, // requested_by (int, nullable)
          slotTime.toISOString(),
          predictedVolume,
          congestionIndex,
          mlRes.confidence
        ]);
      }

      // Multi-row batch insert sensor records
      if (sensorInserts.length > 0) {
        const valPlaceholders = sensorInserts.map((_, idx) => `($${idx * 5 + 1}, $${idx * 5 + 2}, $${idx * 5 + 3}, $${idx * 5 + 4}, $${idx * 5 + 5})`).join(', ');
        const flatSensor = sensorInserts.flat();
        await db.query(`
          INSERT INTO traffic_sensor_records (zone_id, vehicle_count, average_speed, weather_condition, recorded_at)
          VALUES ${valPlaceholders};
        `, flatSensor);
      }
      totalSensors += sensorInserts.length;

      // Multi-row batch insert prediction records
      if (predictionInserts.length > 0) {
        const valPlaceholders = predictionInserts.map((_, idx) => `($${idx * 6 + 1}, $${idx * 6 + 2}, $${idx * 6 + 3}, $${idx * 6 + 4}, $${idx * 6 + 5}, $${idx * 6 + 6})`).join(', ');
        const flatPred = predictionInserts.flat();
        await db.query(`
          INSERT INTO prediction_logs (zone_id, requested_by, target_timestamp, predicted_volume, congestion_index, model_confidence)
          VALUES ${valPlaceholders};
        `, flatPred);
      }
      totalPredictions += predictionInserts.length;

      // Update current congestion level based on latest reading
      const latestReading = sensorInserts[sensorInserts.length - 1];
      const occRatio = latestReading[1] / (zone.capacity || 2000);
      let level = 'LOW';
      if (occRatio >= 0.90) level = 'SEVERE';
      else if (occRatio >= 0.65) level = 'HIGH';
      else if (occRatio >= 0.35) level = 'MEDIUM';

      await db.query('UPDATE zones SET current_congestion_level = $1 WHERE id = $2;', [level, zone.id]);

      process.stdout.write(`✓ Backfilled Zone ${zone.id.toString().padStart(2, ' ')} (${zone.junction_name})\n`);
    }

    console.log(`\n========================================`);
    console.log(`Backfill Complete!`);
    console.log(`- Total Sensor Records Created: ${totalSensors}`);
    console.log(`- Total ML Predictions Logged:  ${totalPredictions}`);
    console.log(`- Zones Updated:                ${zones.length}`);
    console.log(`========================================`);

  } catch (err) {
    console.error('Backfill failed:', err);
    process.exit(1);
  } finally {
    if (db.pool) await db.pool.end();
    process.exit(0);
  }
}

seedHistory();
