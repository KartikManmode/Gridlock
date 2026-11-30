import express from 'express';
import { AuthController } from '../controllers/authController.js';
import { requireAuth, optionalAuth } from '../middlewares/authenticate.js';
import { requirePermission } from '../middlewares/authorize.js';
import { validateBody } from '../middlewares/validate.js';
import { rateLimiter } from '../middlewares/rateLimiter.js';

const router = express.Router();

const authLimiter = rateLimiter({
  windowMs: 15 * 60 * 1000,
  max: 30,
  message: 'Too many authentication attempts. Please try again after 15 minutes.',
});

router.post(
  '/register',
  authLimiter,
  validateBody(['name', 'email', 'password']),
  optionalAuth,
  AuthController.register
);

router.post(
  '/login',
  authLimiter,
  validateBody(['email', 'password']),
  AuthController.login
);

router.get('/me', requireAuth, AuthController.me);

router.get(
  '/users',
  requireAuth,
  requirePermission('users:manage'),
  AuthController.listUsers
);

router.patch(
  '/users/:id/role',
  requireAuth,
  requirePermission('users:manage'),
  validateBody(['role']),
  AuthController.updateUserRole
);

export default router;
