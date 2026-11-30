import express from 'express';
import { AnalyticsService } from '../services/analyticsService.js';
import { db } from '../config/postgres.js';
import { mongo } from '../config/mongo.js';
import { requireAuth, requirePermission } from '../middleware/auth.js';

const router = express.Router();

router.get('/dashboard', async (req, res) => {
  try {
    const summary = await AnalyticsService.getDashboardSummary();
    return res.json(summary);
  } catch (err) {
    return res.status(500).json({ detail: err.message });
  }
});

router.get('/health', requireAuth, requirePermission('admin:all'), async (req, res) => {
  try {
    const [pgConnected, mongoConnected] = await Promise.all([
      db.isConnected(),
      mongo.isConnected(),
    ]);
    return res.json({
      status: 'OPERATIONAL',
      postgres_connected: pgConnected,
      mongo_connected: mongoConnected,
      uptime_seconds: Math.round(process.uptime()),
      ml_weights: {
        signal: 0.35,
        spatial: 0.25,
        shock: 0.20,
        oracle: 0.20,
      },
    });
  } catch (err) {
    return res.status(500).json({ detail: err.message });
  }
});

export default router;
