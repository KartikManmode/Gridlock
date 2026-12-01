import express from 'express';
import { ForecastingController } from '../controllers/forecastingController.js';
import { requireAuth } from '../middlewares/authenticate.js';
import { requirePermission } from '../middlewares/authorize.js';
import { rateLimiter } from '../middlewares/rateLimiter.js';

const router = express.Router();

const whatIfLimiter = rateLimiter({
  windowMs: 60 * 1000,
  max: 60,
  message: 'Forecast rate limit exceeded. Please wait a moment before running more simulations.',
});

router.get('/forecast/day', ForecastingController.getDayForecast);
router.get('/forecast/day/evaluation', ForecastingController.getDayEvaluation);

router.post(
  '/forecast/day/whatif',
  whatIfLimiter,
  ForecastingController.whatIfForecast
);

router.post(
  '/forecast/day/regenerate',
  requireAuth,
  requirePermission('forecast:generate'),
  ForecastingController.regenerateDayForecast
);

router.get('/model/info', ForecastingController.getModelInfo);

export default router;
