/**
 * In-memory sliding-window rate limiter middleware.
 * Tracks request counts per client IP over a sliding time window.
 */
export function rateLimiter({
  windowMs = 60 * 1000, // 1 minute default
  max = 120,             // 120 requests per windowMs default
  message = 'Too many requests from this IP, please try again later.',
} = {}) {
  const hits = new Map();

  // Periodic cleanup of expired client records every 5 minutes
  const cleanupInterval = setInterval(() => {
    const now = Date.now();
    for (const [ip, timestamps] of hits.entries()) {
      const valid = timestamps.filter((t) => now - t < windowMs);
      if (valid.length === 0) {
        hits.delete(ip);
      } else {
        hits.set(ip, valid);
      }
    }
  }, Math.max(windowMs, 60000));

  if (cleanupInterval.unref) {
    cleanupInterval.unref(); // Prevent timer from keeping Node process alive
  }

  return (req, res, next) => {
    const ip =
      req.headers['x-forwarded-for']?.split(',')[0].trim() ||
      req.socket.remoteAddress ||
      '127.0.0.1';

    const now = Date.now();
    const timestamps = hits.get(ip) || [];

    // Filter out timestamps outside the active window
    const recent = timestamps.filter((t) => now - t < windowMs);

    if (recent.length >= max) {
      const oldest = recent[0];
      const resetTime = Math.ceil((oldest + windowMs - now) / 1000);
      res.setHeader('Retry-After', resetTime);
      res.setHeader('X-RateLimit-Limit', max);
      res.setHeader('X-RateLimit-Remaining', 0);
      res.setHeader('X-RateLimit-Reset', resetTime);

      return res.status(429).json({ detail: message });
    }

    recent.push(now);
    hits.set(ip, recent);

    res.setHeader('X-RateLimit-Limit', max);
    res.setHeader('X-RateLimit-Remaining', Math.max(0, max - recent.length));

    next();
  };
}
