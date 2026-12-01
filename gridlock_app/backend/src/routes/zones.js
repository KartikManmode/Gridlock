import express from 'express';
import { ZoneController } from '../controllers/zoneController.js';
import { SensorController } from '../controllers/sensorController.js';
import { checkPermission } from '../middlewares/authorize.js';
import { requireSensorKey } from '../middlewares/sensorAuth.js';
import { validateBody, clampLimit } from '../middlewares/validate.js';

const router = express.Router();

router.get('/zones', ZoneController.listZones);

router.get('/zones/:zone_id', ZoneController.getZoneById);

router.post(
  '/zones',
  checkPermission('zones:manage', { required: true }),
  validateBody(['geohash', 'junction_name']),
  ZoneController.createZone
);

router.post(
  '/data/daily',
  requireSensorKey,
  SensorController.ingestDailyBatch
);

router.post(
  '/data/daily/csv',
  requireSensorKey,
  SensorController.ingestDailyCsv
);

router.get(
  '/sensors/:zone_id/recent',
  clampLimit(20, 100),
  SensorController.getReadings
);

export default router;
