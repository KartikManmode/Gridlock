/**
 * Validates that required fields are present in req.body
 */
export function validateBody(requiredFields = []) {
  return (req, res, next) => {
    if (!req.body || typeof req.body !== 'object') {
      return res.status(400).json({ detail: 'Request body must be a valid JSON object.' });
    }

    const missing = requiredFields.filter(
      (field) => req.body[field] === undefined || req.body[field] === null || req.body[field] === ''
    );

    if (missing.length > 0) {
      return res.status(400).json({
        detail: `Missing required field(s): ${missing.join(', ')}`,
      });
    }

    next();
  };
}

/**
 * Sanitizes and bounds the `limit` query parameter to prevent OOM DOS attacks.
 */
export function clampLimit(defaultLimit = 50, maxLimit = 100) {
  return (req, res, next) => {
    if (req.query.limit !== undefined) {
      const parsed = parseInt(req.query.limit, 10);
      if (isNaN(parsed) || parsed <= 0) {
        req.query.limit = defaultLimit;
      } else {
        req.query.limit = Math.min(parsed, maxLimit);
      }
    } else {
      req.query.limit = defaultLimit;
    }
    next();
  };
}
