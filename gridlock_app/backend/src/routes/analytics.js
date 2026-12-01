import express from 'express';
import { AnalyticsController } from '../controllers/analyticsController.js';
import { requireAuth } from '../middlewares/authenticate.js';
import { requirePermission } from '../middlewares/authorize.js';

const router = express.Router();

router.get('/dashboard', AnalyticsController.getDashboard);

router.get(
  '/health',
  requireAuth,
  requirePermission('admin:all'),
  AnalyticsController.getHealth
);

router.get('/pipeline', AnalyticsController.getPipelineHealth);

export default router;
