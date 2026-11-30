import { AuthService, ROLE_PERMISSIONS } from '../services/authService.js';

/**
 * Middleware that strictly checks if the authenticated user has a specific permission.
 * Requires requireAuth to have run prior to this middleware.
 */
export function requirePermission(permission) {
  return (req, res, next) => {
    if (!req.user) {
      return res.status(401).json({ detail: 'Authentication required.' });
    }

    const perms = ROLE_PERMISSIONS[req.user.role] || [];
    if (!perms.includes(permission) && !perms.includes('admin:all')) {
      return res.status(403).json({
        detail: `Forbidden: missing required permission '${permission}'.`,
      });
    }

    next();
  };
}

/**
 * Middleware that validates token and permission if Authorization header is provided.
 * If required = true, returns 401 if header is absent.
 */
export function checkPermission(permission, { required = false } = {}) {
  return (req, res, next) => {
    const authHeader = req.headers.authorization;

    if (!authHeader || !authHeader.startsWith('Bearer ')) {
      if (required) {
        return res.status(401).json({ detail: 'Missing or invalid Bearer token.' });
      }
      return next();
    }

    const token = authHeader.split(' ')[1];
    const payload = AuthService.verifyToken(token);
    if (!payload) {
      return res.status(401).json({ detail: 'Session expired or invalid.' });
    }

    const perms = ROLE_PERMISSIONS[payload.role] || [];
    if (!perms.includes(permission) && !perms.includes('admin:all')) {
      return res.status(403).json({
        detail: `Forbidden: missing required permission '${permission}'.`,
      });
    }

    req.user = payload;
    next();
  };
}
