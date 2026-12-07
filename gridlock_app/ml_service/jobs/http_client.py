"""Shared HTTP helper for ML service cron jobs (supports Render host:port values)."""

from __future__ import annotations

import json
import urllib.request
from typing import Any


def normalize_service_url(raw_url: str) -> str:
    """Normalize base URL, prepending http:// when scheme-less host:port is provided."""
    cleaned = (raw_url or "").strip().rstrip("/")
    if not cleaned:
        return ""
    if cleaned.startswith(("http://", "https://")):
        return cleaned
    return f"http://{cleaned}"


def post_json(
    base_url: str,
    path: str,
    *,
    internal_key: str = "",
    body: dict[str, Any] | None = None,
    timeout_s: int = 60,
) -> dict[str, Any]:
    """Send a JSON POST request to the ML service and parse the response."""
    normalized = normalize_service_url(base_url)
    url = f"{normalized}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else b""
    headers: dict[str, str] = {}
    if body is not None:
        headers["Content-Type"] = "application/json"
    if internal_key:
        headers["X-Internal-Key"] = internal_key

    req = urllib.request.Request(url, data=data, method="POST", headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))
