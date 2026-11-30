/**
 * Centralized error handler middleware.
 * Sanitizes errors and returns consistent JSON responses.
 */
export function errorHandler(err, req, res, next) {
  const statusCode = err.status || err.statusCode || 500;

  // Log unhandled 5xx errors server-side
  if (statusCode >= 500) {
    console.error(`[Unhandled Error] ${req.method} ${req.url}:`, err);
  }

  res.status(statusCode).json({
    detail: err.message || 'Internal Server Error',
  });
}
