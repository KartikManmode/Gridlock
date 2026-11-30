import { AuthService, ROLE_PERMISSIONS } from '../services/authService.js';

/**
 * Extracts and verifies a Bearer JWT from the Authorization header.
 */
function extractUser(req) {
  const authHeader = req.headers.authorization;
  if (!authHeader || !authHeader.startsWith('Bearer ')) {
    return null;
  }
  const token = authHeader.split(' ')[1];
  return AuthService.verifyToken(token);
}

/**
 * Attaches req.user if a valid token is present, otherwise sets req.user = null.
 */
export function optionalAuth(req, res, next) {
  req.user = extractUser(req);
  next();
}

/**
 * Rejects unauthenticated requests with 401.
 */
export function requireAuth(req, res, next) {
  const payload = extractUser(req);
  if (!payload) {
    return res.status(401).json({ detail: 'Authentication required. Provide a valid Bearer token.' });
  }
  req.user = payload;
  next();
}

/**
 * Enforces that the authenticated user has the required RBAC permission.
 */
export function requirePermission(permission) {
  return (req, res, next) => {
    if (!req.user) {
      return res.status(401).json({ detail: 'Authentication required.' });
    }
    const perms = ROLE_PERMISSIONS[req.user.role] || [];
    if (!perms.includes(permission) && !perms.includes('admin:all')) {
      return res.status(403).json({
        detail: `Forbidden: role '${req.user.role}' lacks '${permission}' permission.`,
      });
    }
    next();
  };
}
