import express from 'express';
import cors from 'cors';

import { config } from './config/env.js';
import authRouter from './routes/auth.js';
import zonesRouter from './routes/zones.js';
import forecastingRouter from './routes/forecasting.js';
import incidentsRouter from './routes/incidents.js';
import analyticsRouter from './routes/analytics.js';
import { errorHandler } from './middlewares/errorHandler.js';
import { rateLimiter } from './middlewares/rateLimiter.js';

export const app = express();

// Security: Global rate limiter (500 requests per minute per IP)
app.use(
  rateLimiter({
    windowMs: 60 * 1000,
    max: 500,
    message: 'Global rate limit exceeded. Please slow down your requests.',
  })
);

app.use(
  cors({
    origin: config.CORS_ORIGIN,
    methods: ['GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'OPTIONS'],
    allowedHeaders: ['Content-Type', 'Authorization', 'X-Requested-With', 'X-Sensor-Key'],
  })
);

app.use(express.json({ limit: '5mb' }));
app.use(express.text({ type: 'text/csv', limit: '5mb' }));

// Mount API routes under /api
app.use('/api/auth', authRouter);
app.use('/api', zonesRouter);
app.use('/api', forecastingRouter);
app.use('/api', incidentsRouter);
app.use('/api/analytics', analyticsRouter);

// Health check / root entrypoint
app.get('/', (req, res) => {
  res.json({
    platform: 'Project Gridlock Traffic Forecasting System',
    status: 'OPERATIONAL',
    stack: 'Node.js + Express 2.0 (Controller-Service-Repository Architecture)',
    architecture: {
      P1: '1.0 Authentication & RBAC',
      P2: '2.0 Zone & Sensor Management',
      P3: '3.0 Predictive Congestion Forecasting',
      P4: '4.0 Incident & Enforcement Dispatch',
      P5: '5.0 Analytics & Dashboard Aggregation',
      ML_Engine: 'Python 4-Expert ML Service (with explicit fallback heuristic)',
      Model_Info: '/api/model/info',
      Data_Stores: [
        'D1: Neon PostgreSQL (users)',
        'D2: Neon PostgreSQL (zones/sensor records)',
        'D3: Neon & MongoDB Atlas (prediction_logs / rollouts)',
        'D4: Neon PostgreSQL (incidents/dispatches)',
      ],
      Layers: [
        'Middlewares: Auth, RBAC, RateLimiter, Validator, ErrorHandler',
        'Controllers: Auth, Zone, Sensor, Forecast, Incident, Dispatch, Analytics',
        'Services: Business orchestration & ML pipeline execution',
        'Repositories: Isolated SQL and Mongo data access',
      ],
    },
    docs_url: '/api/analytics/dashboard',
  });
});

// Fallback 404
app.use((req, res) => {
  res.status(404).json({ detail: `Cannot ${req.method} ${req.url}` });
});

// Centralized error handler
app.use(errorHandler);
