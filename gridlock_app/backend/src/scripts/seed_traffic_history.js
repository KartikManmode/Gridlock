import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { db } from '../config/postgres.js';
import { ZoneService } from '../services/zoneService.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function resolveWeeklyDir() {
  const candidates = [
    path.resolve(__dirname, '../../../data/weekly'),
    path.resolve(process.cwd(), 'data/weekly'),
    path.resolve(process.cwd(), 'gridlock_app/data/weekly'),
  ];
  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  throw new Error('Weekly data directory not found (expected gridlock_app/data/weekly).');
}

function getWeeklyFilesToSeed(weeklyDir, maxWeeks = 8) {
  const indexPath = path.join(weeklyDir, '_index.json');
  if (fs.existsSync(indexPath)) {
    const indexData = JSON.parse(fs.readFileSync(indexPath, 'utf8'));
    const closed = (indexData.weeks || []).filter((w) => w.status === 'closed');
    if (closed.length > 0) {
      return closed.slice(-maxWeeks).map((w) => path.join(weeklyDir, w.file));
    }
  }
  return fs
    .readdirSync(weeklyDir)
    .filter((f) => /^\d{4}-W\d{2}\.csv$/.test(f))
    .sort()
    .slice(-maxWeeks)
    .map((f) => path.join(weeklyDir, f));
}

async function seedHistory() {
  console.log('Seeding up to last 8 closed weekly CSVs into PostgreSQL traffic_sensor_records...');
  let exitCode = 0;

  try {
    const weeklyDir = resolveWeeklyDir();
    const weeklyFiles = getWeeklyFilesToSeed(weeklyDir, 8);
    if (weeklyFiles.length === 0) {
      throw new Error(`No weekly CSV files found in ${weeklyDir}`);
    }

    const zones = await ZoneService.getAllZones();
    const zoneByGeohash = new Map(zones.map((z) => [z.geohash, z]));
    console.log(`Loaded ${zones.length} zones; importing ${weeklyFiles.length} weekly file(s).`);

    let totalUpserted = 0;
    const latestByZone = new Map();

    for (const filePath of weeklyFiles) {
      const content = fs.readFileSync(filePath, 'utf8');
      const lines = content.split(/\r?\n/);
      const batch = [];

      for (let i = 1; i < lines.length; i++) {
        const line = lines[i].trim();
        if (!line) continue;
        const [ts, geohash, demandStr, vehicleCountStr, tempStr, weather, source] = line.split(',');
        const zone = zoneByGeohash.get(geohash);
        if (!zone) continue;

        const demand = Math.min(1.0, Math.max(0.0, parseFloat(demandStr)));
        const vehicleCount = parseInt(vehicleCountStr, 10);
        const parsedTemp = parseFloat(tempStr);
        const temperature = Number.isFinite(parsedTemp) ? parsedTemp : 26.5;
        const speed = Math.max(10, Math.round(65.0 * (1.0 - demand * 0.75)));
        const weatherCond = (weather || 'Sunny').trim();
        const src = source === 'sensor' ? 'sensor' : 'synthetic';
        const recordedAt = new Date(ts).toISOString();

        batch.push([zone.id, recordedAt, vehicleCount, speed, weatherCond, temperature, src]);

        const prev = latestByZone.get(zone.id);
        if (!prev || recordedAt > prev.recordedAt) {
          latestByZone.set(zone.id, { recordedAt, occupancyRatio: demand });
        }
      }

      const chunkSize = 1000;
      for (let i = 0; i < batch.length; i += chunkSize) {
        const chunk = batch.slice(i, i + chunkSize);
        const placeholders = chunk
          .map(
            (_, idx) =>
              `($${idx * 7 + 1}, $${idx * 7 + 2}, $${idx * 7 + 3}, $${idx * 7 + 4}, $${idx * 7 + 5}, $${idx * 7 + 6}, $${idx * 7 + 7})`
          )
          .join(', ');
        await db.query(
          `INSERT INTO traffic_sensor_records
             (zone_id, recorded_at, vehicle_count, average_speed, weather_condition, temperature, source)
           VALUES ${placeholders}
           ON CONFLICT (zone_id, recorded_at) DO UPDATE SET
             vehicle_count = EXCLUDED.vehicle_count,
             average_speed = EXCLUDED.average_speed,
             weather_condition = EXCLUDED.weather_condition,
             temperature = EXCLUDED.temperature,
             source = EXCLUDED.source;`,
          chunk.flat()
        );
        totalUpserted += chunk.length;
      }

      console.log(`✓ Loaded ${path.basename(filePath)} (${batch.length} rows)`);
    }

    for (const [zoneId, latest] of latestByZone.entries()) {
      let level = 'LOW';
      if (latest.occupancyRatio >= 0.90) level = 'SEVERE';
      else if (latest.occupancyRatio >= 0.65) level = 'HIGH';
      else if (latest.occupancyRatio >= 0.35) level = 'MEDIUM';
      await db.query('UPDATE zones SET current_congestion_level = $1 WHERE id = $2;', [level, zoneId]);
    }

    console.log(`\n========================================`);
    console.log(`Weekly History Seed Complete!`);
    console.log(`- Weekly Files Imported:   ${weeklyFiles.length}`);
    console.log(`- Sensor Records Upserted: ${totalUpserted}`);
    console.log(`- Zones Updated:           ${latestByZone.size}`);
    console.log(`========================================`);
  } catch (err) {
    console.error('Backfill failed:', err);
    exitCode = 1;
  } finally {
    if (db.pool) await db.pool.end();
    process.exit(exitCode);
  }
}

seedHistory();
