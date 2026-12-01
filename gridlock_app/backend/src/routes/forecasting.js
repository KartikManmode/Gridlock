import express from 'express';
import { ForecastingController } from '../controllers/forecastingController.js';
import { optionalAuth } from '../middlewares/authenticate.js';
import { clampLimit, validateBody } from '../middlewares/validate.js';
import { rateLimiter } from '../middlewares/rateLimiter.js';

const router = express.Router();

const forecastLimiter = rateLimiter({
  windowMs: 60 * 1000,
  max: 60,
  message: 'Forecast rate limit exceeded. Please wait a moment before requesting more forecasts.',
});

router.post(
  '/forecast',
  forecastLimiter,
  validateBody(['zone_id']),
  optionalAuth,
  ForecastingController.createForecast
);

router.get('/model/info', ForecastingController.getModelInfo);

router.get(
  '/forecast/logs',
  clampLimit(50, 100),
  ForecastingController.getForecastLogs
);

router.get('/forecast/atlas-rollouts', ForecastingController.getAtlasRollouts);

router.get(
  '/forecast/atlas-series/:zone_id',
  clampLimit(96, 200),
  ForecastingController.getAtlasSeries
);

router.get(
  '/forecast/series/:zone_id',
  ForecastingController.getZone24hCurve
);

export default router;
