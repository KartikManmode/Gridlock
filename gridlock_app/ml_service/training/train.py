"""CLI training entrypoint for Gridlock 4-expert demand forecaster.

Usage (from gridlock_app/ml_service):
    python -m training.train
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch

from app.blend import (
    DEFAULT_POST_PROCESSOR_FLAGS,
    apply_post_processors,
    combine_predictions,
    fit_blend_weights,
    fit_interval_quantiles,
    horizon_bucket,
    select_post_processors,
)
from app.features import (
    FEATURE_COLUMNS,
    IST,
    ORACLE_FEATURE_COLUMNS,
    SlotProfileStore,
)
from training.data import (
    add_time_and_lag_features,
    get_closed_weeks,
    load_weeks_dataframe,
)
from training.evaluate import (
    ALL_EXPERT_NAMES,
    EVAL_HORIZONS,
    evaluate_forward_chaining,
    format_metrics_table,
    instantiate_experts,
    rollout_model_predictions,
)

os.environ.setdefault("OMP_NUM_THREADS", "1")


def get_git_sha(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def train_and_evaluate(
    *,
    weekly_dir: Path,
    zones_csv: Path,
    output_dir: Path,
    max_weeks: int = 12,
    seed: int = 42,
    model_version: str | None = None,
    skip_eval: bool = False,
) -> dict[str, Any]:
    """Run forward-chaining evaluation, train final model bundle, and write artifacts."""
    closed_weeks = get_closed_weeks(weekly_dir, max_weeks=max_weeks)
    if not closed_weeks:
        raise RuntimeError(f"No closed weekly files found in {weekly_dir}")

    week_labels = [w["week"] for w in closed_weeks]
    total_rows = sum(w["row_count"] for w in closed_weeks)
    synthetic_rows = sum(w["synthetic_rows"] for w in closed_weeks)
    sensor_rows = sum(w["sensor_rows"] for w in closed_weeks)
    synthetic_share = round(synthetic_rows / total_rows, 6) if total_rows else 0.0

    labels = []
    if len(closed_weeks) < 3:
        labels.append("provisional")
    if synthetic_rows > 0:
        labels.append("synthetic-only" if sensor_rows == 0 else "mixed-synthetic")

    use_dow_features = len(closed_weeks) >= 2
    full_df, zones_meta, road_vocab = load_weeks_dataframe(
        weekly_dir, zones_csv, week_labels=week_labels, closed_only=True
    )

    # 1. Forward-chaining evaluation (only when >= 4 weeks so >= 3 earlier weeks exist)
    if not skip_eval and len(closed_weeks) >= 4:
        eval_result = evaluate_forward_chaining(full_df, closed_weeks, min_prior_weeks=3, seed=seed)
    else:
        reason = (
            "Skipped by flag"
            if skip_eval
            else f"Fewer than 4 closed weeks ({len(closed_weeks)}); forward-chaining requires >= 3 training weeks."
        )
        eval_result = {
            "status": "skipped",
            "reason": reason,
            "folds": [],
            "active_experts": list(ALL_EXPERT_NAMES),
            "dropped_experts": [],
        }

    active_experts = eval_result.get("active_experts") or list(ALL_EXPERT_NAMES)

    # 2. Fit inner split on weeks[:-1] -> weeks[-1] for final blend weights,
    #    post-processor selection, and multi-horizon residual quantiles.
    if len(week_labels) >= 2:
        inner_train_weeks = week_labels[:-1]
        inner_val_week = week_labels[-1]
        inner_train_raw = full_df[full_df["week"].isin(inner_train_weeks)].copy()
        inner_val_raw = full_df[full_df["week"] == inner_val_week].copy()

        inner_profile = SlotProfileStore.fit(
            inner_train_raw, use_dow_features=len(inner_train_weeks) >= 2
        )
        inner_train_feat = add_time_and_lag_features(
            inner_train_raw,
            inner_train_raw,
            inner_profile,
            use_dow_features=len(inner_train_weeks) >= 2,
        )
        inner_val_feat = add_time_and_lag_features(
            inner_val_raw,
            full_df,
            inner_profile,
            use_dow_features=len(inner_train_weeks) >= 2,
        )

        inner_experts = instantiate_experts(active_experts, seed=seed)
        y_itr = inner_train_feat["demand"].to_numpy(dtype=np.float64)
        for exp in inner_experts.values():
            exp.fit(inner_train_feat, y_itr)

        inner_val_preds = {n: exp.predict(inner_val_feat) for n, exp in inner_experts.items()}
        y_ival = inner_val_feat["demand"].to_numpy(dtype=np.float64)
        learned_weights = fit_blend_weights(inner_val_preds, y_ival, active_experts)

        blend_ival = combine_predictions(inner_val_preds, learned_weights)
        pp_flags = select_post_processors(
            blend_ival,
            y_ival,
            inner_val_feat["zone_tier"].to_numpy(),
            inner_val_feat["weather_norm"].to_numpy(),
            inner_val_feat["temperature"].to_numpy(),
            inner_val_feat["capacity"].to_numpy(),
        )

        # Residual quantiles across horizon buckets using inner_val rollouts
        residuals_by_bucket: dict[str, list[np.ndarray]] = {
            "1": [y_ival - apply_post_processors(
                blend_ival,
                inner_val_feat["zone_tier"].to_numpy(),
                inner_val_feat["weather_norm"].to_numpy(),
                inner_val_feat["temperature"].to_numpy(),
                inner_val_feat["capacity"].to_numpy(),
                pp_flags,
            )],
            "2-4": [],
            "5-12": [],
            "13-24": [],
            "25-48": [],
            "49-96": [],
        }

        val_slots = sorted(inner_val_raw["slot_idx"].unique().tolist())
        rollout_horizons = (4, 12, 24, 48, 96)
        origins = [s for s in val_slots[::12] if s + 96 <= val_slots[-1]]

        def inner_blend_fn(sdf: pd.DataFrame) -> np.ndarray:
            ep = {n: inner_experts[n].predict(sdf) for n in active_experts}
            return apply_post_processors(
                combine_predictions(ep, learned_weights),
                sdf["zone_tier"].to_numpy(),
                sdf["weather_norm"].to_numpy(),
                sdf["temperature"].to_numpy(),
                sdf["capacity"].to_numpy(),
                pp_flags,
            )

        roll_res = rollout_model_predictions(
            test_df=inner_val_raw,
            context_df=full_df,
            slot_profile_store=inner_profile,
            origin_slots=origins,
            horizons=rollout_horizons,
            predict_fn=inner_blend_fn,
            use_dow_features=len(inner_train_weeks) >= 2,
        )
        for h in rollout_horizons:
            yt_h, yp_h = roll_res[h]
            residuals_by_bucket[horizon_bucket(h)].append(yt_h - yp_h)
        interval_quantiles = fit_interval_quantiles(residuals_by_bucket)
    else:
        learned_weights = {n: round(1.0 / len(active_experts), 6) for n in active_experts}
        pp_flags = dict(DEFAULT_POST_PROCESSOR_FLAGS)
        interval_quantiles = fit_interval_quantiles({})

    # 3. Train final production experts on ALL closed weeks
    final_profile = SlotProfileStore.fit(full_df, use_dow_features=use_dow_features)
    final_feat = add_time_and_lag_features(
        full_df, full_df, final_profile, use_dow_features=use_dow_features
    )
    final_experts = instantiate_experts(active_experts, seed=seed)
    y_full = final_feat["demand"].to_numpy(dtype=np.float64)
    for exp in final_experts.values():
        exp.fit(final_feat, y_full)

    # 4. Save artifacts, metrics.json, and manifest.json
    output_dir.mkdir(parents=True, exist_ok=True)
    version = model_version or f"model_{week_labels[-1]}"
    repo_root = Path(__file__).resolve().parents[3]

    bundle = {
        "version": version,
        "experts": final_experts,
        "active_experts": active_experts,
        "blend_weights": learned_weights,
        "post_processor_flags": pp_flags,
        "interval_quantiles": interval_quantiles,
        "slot_profile_store": final_profile,
        "zones_meta": zones_meta,
        "road_vocab": road_vocab,
        "use_dow_features": use_dow_features,
        "feature_columns": list(FEATURE_COLUMNS),
        "oracle_feature_columns": list(ORACLE_FEATURE_COLUMNS),
    }
    bundle_path = output_dir / "model_bundle.pkl"
    with bundle_path.open("wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)

    metrics_payload = {
        "model_version": version,
        "generated_at": datetime.now(IST).isoformat(),
        "labels": labels,
        "weeks_used": [
            {
                "week": w["week"],
                "row_count": w["row_count"],
                "completeness": w["completeness"],
                "content_hash": w["content_hash"],
                "synthetic_share": w["synthetic_share"],
            }
            for w in closed_weeks
        ],
        "source_mix": {
            "total_rows": total_rows,
            "synthetic_rows": synthetic_rows,
            "sensor_rows": sensor_rows,
            "synthetic_share": synthetic_share,
        },
        "learned_weights": learned_weights,
        "post_processor_flags": pp_flags,
        "interval_quantiles": interval_quantiles,
        "evaluation": eval_result,
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    manifest_payload = {
        "model_version": version,
        "created_at": datetime.now(IST).isoformat(),
        "git_sha": get_git_sha(repo_root),
        "seed": seed,
        "labels": labels,
        "use_dow_features": use_dow_features,
        "feature_columns": list(FEATURE_COLUMNS),
        "oracle_feature_columns": list(ORACLE_FEATURE_COLUMNS),
        "active_experts": active_experts,
        "dropped_experts": eval_result.get("dropped_experts", []),
        "blend_weights": learned_weights,
        "post_processor_flags": pp_flags,
        "interval_quantiles": interval_quantiles,
        "confidence_formula": "clip(1.0 - (P90 - P10), 0.05, 0.99)",
        "output_range": [0.02, 1.0],
        "weather_limitation": (
            "Future target slots use requested weather/temperature or default to latest observed values."
        ),
        "weeks_used": metrics_payload["weeks_used"],
        "source_mix": metrics_payload["source_mix"],
        "metrics_summary": eval_result.get("overall", {}),
        "per_horizon_metrics": eval_result.get("per_horizon", {}),
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "lightgbm": lgb.__version__,
            "catboost": cb.__version__,
            "torch": torch.__version__,
        },
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    print("\n" + format_metrics_table(eval_result))
    print(f"\nLabels: {labels}")
    print(f"Learned Blend Weights: {learned_weights}")
    print(f"Post-Processors Enabled: {pp_flags}")
    print(f"Artifacts written to: {output_dir}")

    return manifest_payload


def main() -> None:
    ml_dir = Path(__file__).resolve().parents[1]
    data_dir = ml_dir.parent / "data"
    parser = argparse.ArgumentParser(description="Train and evaluate Gridlock 4-expert forecaster.")
    parser.add_argument("--weekly-dir", type=Path, default=data_dir / "weekly")
    parser.add_argument("--zones-csv", type=Path, default=data_dir / "zones.csv")
    parser.add_argument("--output-dir", type=Path, default=ml_dir / "artifacts" / "local_current")
    parser.add_argument("--max-weeks", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-version", default=None)
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    train_and_evaluate(
        weekly_dir=args.weekly_dir,
        zones_csv=args.zones_csv,
        output_dir=args.output_dir,
        max_weeks=args.max_weeks,
        seed=args.seed,
        model_version=args.model_version,
        skip_eval=args.skip_eval,
    )


if __name__ == "__main__":
    main()
