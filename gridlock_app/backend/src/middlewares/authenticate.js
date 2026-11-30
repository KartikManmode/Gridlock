import { AuthService } from '../services/authService.js';

/**
 * Middleware that requires a valid Bearer JWT.
 * Rejects requests with 401 if token is missing or invalid.
 */
export function requireAuth(req, res, next) {
  const authHeader = req.headers.authorization;
  if (!authHeader || !authHeader.startsWith('Bearer ')) {
    return res.status(401).json({ detail: 'Missing or invalid Bearer token.' });
  }

  const token = authHeader.split(' ')[1];
  const payload = AuthService.verifyToken(token);
  if (!payload) {
    return res.status(401).json({ detail: 'Session expired or invalid.' });
  }

  req.user = payload;
  next();
}

/**
 * Middleware that extracts Bearer JWT if provided, but allows request to continue if not.
 */
export function optionalAuth(req, res, next) {
  const authHeader = req.headers.authorization;
  if (authHeader && authHeader.startsWith('Bearer ')) {
    const token = authHeader.split(' ')[1];
    const payload = AuthService.verifyToken(token);
    if (payload) {
      req.user = payload;
    }
  }
  next();
}
