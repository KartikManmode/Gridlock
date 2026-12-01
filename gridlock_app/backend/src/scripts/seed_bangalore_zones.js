import { db } from '../config/postgres.js';

const BANGALORE_ZONES = [
  [1, 'qp02zt', 'Silk Board Chokepoint', 12.9177, 77.6238, 3500, 'SEVERE', 'Core City'],
  [2, 'qp02z1', 'MG Road Junction', 12.9756, 77.6066, 2200, 'HIGH', 'Core City'],
  [3, 'qp08bj', 'Indiranagar 100ft Rd', 12.9784, 77.6408, 1800, 'MEDIUM', 'Mid-Ring'],
  [4, 'qp08gt', 'Hebbal Flyover', 13.0358, 77.5970, 3200, 'HIGH', 'Mid-Ring'],
  [5, 'qp02zm', 'Koramangala Sony World', 12.9345, 77.6266, 2000, 'SEVERE', 'Core City'],
  [6, 'qp08fz', 'Whitefield ITPL Hub', 12.9855, 77.7366, 2800, 'HIGH', 'Periphery'],
  [7, 'qp02zp', 'BTM Layout 2nd Stage', 12.9166, 77.6101, 1600, 'MEDIUM', 'Core City'],
  [8, 'qp08by', 'Marathahalli Bridge', 12.9592, 77.6974, 2500, 'SEVERE', 'Mid-Ring'],
  [9, 'qp02ys', 'Jayanagar 4th Block', 12.9299, 77.5824, 1500, 'LOW', 'Core City'],
  [10, 'qp08gh', 'Yeshwantpur Circle', 13.0250, 77.5540, 2400, 'MEDIUM', 'Mid-Ring'],
  [11, 'qp08c1', 'Bellandur Ecospace', 12.9279, 77.6762, 3100, 'SEVERE', 'Mid-Ring'],
  [12, 'qp08dk', 'KR Puram Tin Factory', 12.9968, 77.6695, 3000, 'SEVERE', 'Mid-Ring'],
  [13, 'qp02ec', 'Electronic City Toll', 12.8452, 77.6602, 2900, 'HIGH', 'Periphery'],
  [14, 'qp02mj', 'Majestic Central Hub', 12.9767, 77.5713, 2700, 'HIGH', 'Core City'],
  [15, 'qp08mk', 'Mekhri Circle', 13.0127, 77.5830, 2300, 'MEDIUM', 'Core City'],
  [16, 'qp02hs', 'HSR Agara Junction', 12.9221, 77.6435, 2100, 'HIGH', 'Mid-Ring'],
  [17, 'qp08dm', 'Domlur Flyover', 12.9610, 77.6387, 1900, 'MEDIUM', 'Core City'],
  [18, 'qp02sj', 'Sarjapur Iblur Signal', 12.9196, 77.6612, 2600, 'SEVERE', 'Mid-Ring'],
  [19, 'qp02bg', 'Bannerghatta Meenakshi', 12.8772, 77.5955, 1800, 'MEDIUM', 'Periphery'],
  [20, 'qp08py', 'Peenya Industrial Hub', 13.0285, 77.5197, 2500, 'HIGH', 'Periphery'],
  [21, 'qp02vj', 'Vijayanagar TTMC', 12.9716, 77.5407, 2300, 'HIGH', 'Core City'],
];

async function seed() {
  console.log('Seeding 21 canonical Bangalore major zones into PostgreSQL...');
  let exitCode = 0;
  try {
    await db.query('BEGIN;');

    // Clear dependent tables first
    await db.query('DELETE FROM incident_violations;');
    await db.query('DELETE FROM forecast_evaluation;');
    await db.query('DELETE FROM daily_forecasts;');
    await db.query('DELETE FROM prediction_logs;');
    await db.query('DELETE FROM traffic_sensor_records;');
    await db.query('DELETE FROM zones;');

    for (const [id, geohash, name, lat, lon, capacity, congestion, tier] of BANGALORE_ZONES) {
      await db.query(`
        INSERT INTO zones (id, geohash, junction_name, latitude, longitude, capacity, current_congestion_level, zone_tier)
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8);
      `, [id, geohash, name, lat, lon, capacity, congestion, tier]);
    }

    await db.query(`SELECT setval(pg_get_serial_sequence('zones', 'id'), COALESCE((SELECT MAX(id) FROM zones), 1));`);
    await db.query('COMMIT;');
    console.log('✓ Successfully reset and inserted 21 Bangalore major zones.');

    const res = await db.query('SELECT id, geohash, junction_name, latitude, longitude, capacity, current_congestion_level FROM zones ORDER BY id ASC;');
    console.log(`\n--- Verified ${res.rows.length} Zones in Database ---`);
    for (const row of res.rows) {
      console.log(`Zone ${row.id.toString().padStart(2, ' ')}: ${row.junction_name.padEnd(25, ' ')} (${row.geohash}) at [${row.latitude}, ${row.longitude}] - Cap: ${row.capacity} - ${row.current_congestion_level}`);
    }

  } catch (err) {
    await db.query('ROLLBACK;').catch(() => {});
    console.error('Error seeding zones:', err);
    exitCode = 1;
  } finally {
    if (db.pool) await db.pool.end();
    process.exit(exitCode);
  }
}

seed();
