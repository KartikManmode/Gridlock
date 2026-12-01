import express from 'express';
import { IncidentController } from '../controllers/incidentController.js';
import { DispatchController } from '../controllers/dispatchController.js';
import { optionalAuth } from '../middlewares/authenticate.js';
import { checkPermission } from '../middlewares/authorize.js';
import { validateBody, clampLimit } from '../middlewares/validate.js';

const router = express.Router();

router.post(
  '/incidents',
  validateBody(['zone_id', 'violation_type']),
  optionalAuth,
  IncidentController.reportIncident
);

router.get(
  '/incidents',
  clampLimit(50, 100),
  IncidentController.listIncidents
);

router.post(
  '/dispatch',
  checkPermission('dispatch:manage', { required: true }),
  validateBody(['incident_id', 'officer_badge_number']),
  DispatchController.dispatchOfficer
);

router.post(
  '/dispatch/resolve',
  checkPermission('dispatch:manage', { required: true }),
  validateBody(['incident_id']),
  DispatchController.resolveIncident
);

export default router;
