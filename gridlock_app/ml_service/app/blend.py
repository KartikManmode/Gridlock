"""Learned expert blending, optional post-processors, and prediction intervals."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from app.features import MAX_DEMAND, MIN_DEMAND, normalize_weather

DEFAULT_POST_PROCESSOR_FLAGS = {
    "pluviometer": False,
    "thermo_spike": False,
    "extreme_heat": False,
}

HORIZON_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("1", 1, 1),
    ("2-4", 2, 4),
    ("5-12", 5, 12),
    ("13-24", 13, 24),
    ("25-48", 25, 48),
    ("49-96", 49, 96),
)


def horizon_bucket(horizon_slots: int) -> str:
    h = max(1, int(horizon_slots))
    for label, lo, hi in HORIZON_BUCKETS:
        if lo <= h <= hi:
            return label
    return "49-96"


def fit_blend_weights(
    expert_preds: dict[str, np.ndarray],
    y_true: np.ndarray,
    expert_order: list[str],
) -> dict[str, float]:
    """Learn non-negative convex combination weights minimizing MSE on validation data."""
    if not expert_order:
        raise ValueError("expert_order must be non-empty.")
    if len(expert_order) == 1:
        return {expert_order[0]: 1.0}

    P = np.column_stack([expert_preds[name] for name in expert_order]).astype(np.float64)
    y = y_true.astype(np.float64)
    k = len(expert_order)
    w0 = np.full(k, 1.0 / k, dtype=np.float64)

    def loss_fn(w: np.ndarray) -> float:
        pred = np.sum(P * w[None, :], axis=1)
        diff = pred - y
        return float(np.mean(diff * diff))

    res = minimize(
        loss_fn,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"ftol": 1e-10, "maxiter": 500},
    )
    w_opt = np.clip(res.x if res.success else w0, 0.0, 1.0)
    total = float(np.sum(w_opt))
    if total <= 0.0:
        w_opt = w0
    else:
        w_opt = w_opt / total
    return {name: round(float(w), 6) for name, w in zip(expert_order, w_opt)}


def combine_predictions(
    expert_preds: dict[str, np.ndarray],
    weights: dict[str, float],
) -> np.ndarray:
    """Weighted linear blend of expert outputs clipped to [0.02, 1.0]."""
    out = None
    for name, weight in weights.items():
        if name not in expert_preds:
            continue
        term = float(weight) * np.asarray(expert_preds[name], dtype=np.float64)
        out = term if out is None else out + term
    if out is None:
        raise ValueError("No matching experts found in expert_preds for given weights.")
    return np.clip(out, MIN_DEMAND, MAX_DEMAND)


def apply_post_processors(
    preds: np.ndarray,
    zone_tiers: np.ndarray,
    weathers: np.ndarray,
    temperatures: np.ndarray,
    capacities: np.ndarray,
    flags: dict[str, bool] | None = None,
) -> np.ndarray:
    """Apply competition-tuned post-processors ONLY when explicitly enabled in flags."""
    active = {**DEFAULT_POST_PROCESSOR_FLAGS, **(flags or {})}
    out = np.asarray(preds, dtype=np.float64).copy()

    if active.get("pluviometer", False):
        is_rain = np.array([normalize_weather(w) == "Rainy" for w in weathers], dtype=bool)
        is_core = np.array([str(t).strip() == "Core City" for t in zone_tiers], dtype=bool)
        out[is_rain & is_core] *= 0.986
        out[is_rain & ~is_core] *= 1.050

    if active.get("thermo_spike", False):
        mask = out > 0.40
        out[mask] = np.power(out[mask], 0.93)

    if active.get("extreme_heat", False):
        temps = np.asarray(temperatures, dtype=np.float64)
        caps = np.asarray(capacities, dtype=np.float64)
        mask = (temps > 40.0) & (caps >= 2000.0)
        out[mask] = np.power(out[mask], 0.70)

    return np.clip(out, MIN_DEMAND, MAX_DEMAND)


def select_post_processors(
    preds: np.ndarray,
    y_true: np.ndarray,
    zone_tiers: np.ndarray,
    weathers: np.ndarray,
    temperatures: np.ndarray,
    capacities: np.ndarray,
    min_improvement: float = 1e-5,
) -> dict[str, bool]:
    """Evaluate each post-processor independently on validation data; off by default."""
    base_rmse = float(np.sqrt(np.mean((y_true - preds) ** 2)))
    base_mae = float(np.mean(np.abs(y_true - preds)))
    selected = dict(DEFAULT_POST_PROCESSOR_FLAGS)

    for flag_name in ("pluviometer", "thermo_spike", "extreme_heat"):
        trial_flags = {**DEFAULT_POST_PROCESSOR_FLAGS, flag_name: True}
        adj = apply_post_processors(preds, zone_tiers, weathers, temperatures, capacities, trial_flags)
        rmse = float(np.sqrt(np.mean((y_true - adj) ** 2)))
        mae = float(np.mean(np.abs(y_true - adj)))
        if (base_rmse - rmse) > min_improvement and mae <= base_mae:
            selected[flag_name] = True

    return selected


def fit_interval_quantiles(residuals_by_bucket: dict[str, list[np.ndarray] | np.ndarray]) -> dict[str, dict[str, float]]:
    """Compute empirical P10/P90 residual quantiles per horizon bucket from validation residuals."""
    quantiles: dict[str, dict[str, float]] = {}
    all_res = []

    for bucket, res_vals in residuals_by_bucket.items():
        if isinstance(res_vals, list):
            arr = np.concatenate(res_vals) if res_vals else np.array([], dtype=np.float64)
        else:
            arr = np.asarray(res_vals, dtype=np.float64)
        if arr.size == 0:
            continue
        all_res.append(arr)
        q10 = float(np.quantile(arr, 0.10))
        q90 = float(np.quantile(arr, 0.90))
        quantiles[bucket] = {"q10": round(q10, 6), "q90": round(q90, 6), "n": int(arr.size)}

    if all_res:
        merged = np.concatenate(all_res)
        quantiles["default"] = {
            "q10": round(float(np.quantile(merged, 0.10)), 6),
            "q90": round(float(np.quantile(merged, 0.90)), 6),
            "n": int(merged.size),
        }
    else:
        quantiles["default"] = {"q10": -0.05, "q90": 0.05, "n": 0}

    return quantiles


def compute_interval_and_confidence(
    pred: float,
    horizon_slots: int,
    quantiles: dict[str, dict[str, float]],
) -> tuple[float, float, float]:
    """Compute (p10, p90, model_confidence) from validation residual quantiles.

    Formula: model_confidence = clip(1.0 - (p90 - p10), 0.05, 0.99).
    """
    bucket = horizon_bucket(horizon_slots)
    q = quantiles.get(bucket) or quantiles.get("default") or {"q10": -0.05, "q90": 0.05}

    p10 = float(np.clip(pred + q["q10"], MIN_DEMAND, MAX_DEMAND))
    p90 = float(np.clip(pred + q["q90"], MIN_DEMAND, MAX_DEMAND))
    if p10 > p90:
        p10, p90 = p90, p10
    width = max(0.0, p90 - p10)
    confidence = float(np.clip(1.0 - width, 0.05, 0.99))
    return round(p10, 4), round(p90, 4), round(confidence, 4)
