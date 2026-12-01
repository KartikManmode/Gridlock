"""Weekly scheduled retrain job (Monday 00:30 IST): champion/challenger promotion.

Closes the previous ISO week, exports it (unless skipped), trains a challenger
on an expanding window of closed weeks (default cap: 12), evaluates on the
just-closed week, promotes ONLY if it beats both baselines and is within 2%
MAE of the current champion, updates the registry pointer, and triggers
POST /admin/reload. Supports one-command rollback via --rollback <version>.

Usage (from gridlock_app/ml_service):
    python -m jobs.weekly_retrain
    python -m jobs.weekly_retrain --rollback model_2026-W48
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import tempfile
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from app.blend import apply_post_processors, combine_predictions
from app.features import IST, MAX_DEMAND, MIN_DEMAND, SlotProfileStore
from jobs.export_week import export_week
from jobs.weekly_index import refresh_weekly_index
from registry.storage import ModelRegistryStorage, build_storage_from_env
from training.data import add_time_and_lag_features, get_closed_weeks, load_weeks_dataframe
from training.evaluate import compute_metrics
from training.train import train_and_evaluate

DEFAULT_MAX_MAE_REGRESSION = 0.02  # Allow at most +2% MAE regression vs current champion


def previous_closed_iso_week(now_ist: datetime | None = None) -> str:
    now_ist = now_ist or datetime.now(IST)
    last_week_day = (now_ist - timedelta(days=7)).date()
    iso_year, iso_wk, _ = last_week_day.isocalendar()
    return f"{iso_year}-W{iso_wk:02d}"


def should_promote_challenger(
    *,
    challenger_mae: float,
    challenger_rmse: float,
    persistence_mae: float,
    persistence_rmse: float,
    lag7d_mae: float,
    lag7d_rmse: float,
    champion_mae: float | None = None,
    max_mae_regression: float = DEFAULT_MAX_MAE_REGRESSION,
) -> tuple[bool, str]:
    """Champion/challenger promotion gate."""
    if not (challenger_mae < persistence_mae and challenger_rmse < persistence_rmse):
        return (
            False,
            f"Challenger failed persistence baseline (mae={challenger_mae:.5f} vs {persistence_mae:.5f}, "
            f"rmse={challenger_rmse:.5f} vs {persistence_rmse:.5f}).",
        )
    if not (challenger_mae < lag7d_mae and challenger_rmse < lag7d_rmse):
        return (
            False,
            f"Challenger failed lag_7d baseline (mae={challenger_mae:.5f} vs {lag7d_mae:.5f}, "
            f"rmse={challenger_rmse:.5f} vs {lag7d_rmse:.5f}).",
        )
    if champion_mae is not None and champion_mae > 0.0:
        max_allowed = champion_mae * (1.0 + max_mae_regression)
        if challenger_mae > max_allowed:
            return (
                False,
                f"Challenger MAE {challenger_mae:.5f} exceeds champion threshold {max_allowed:.5f} "
                f"(champion={champion_mae:.5f}, max_regression={max_mae_regression:.2%}).",
            )
    return True, "Challenger beat both baselines and satisfied champion MAE gate."


def evaluate_bundle_on_week(
    bundle: dict[str, Any],
    weekly_dir: Path,
    zones_csv: Path,
    eval_week: str,
    context_weeks: list[str],
) -> dict[str, Any]:
    """Evaluate a trained model bundle on `eval_week` (h=1 against baselines)."""
    full_df, _, _ = load_weeks_dataframe(
        weekly_dir, zones_csv, week_labels=context_weeks + [eval_week], closed_only=False
    )
    eval_raw = full_df[full_df["week"] == eval_week].copy()
    feat_df = add_time_and_lag_features(
        eval_raw,
        full_df,
        bundle["slot_profile_store"],
        use_dow_features=bool(bundle.get("use_dow_features", True)),
    )
    y_true = feat_df["demand"].to_numpy(dtype=np.float64)
    exp_preds = {n: bundle["experts"][n].predict(feat_df) for n in bundle["active_experts"]}
    blended = combine_predictions(exp_preds, bundle["blend_weights"])
    final_pred = apply_post_processors(
        blended,
        feat_df["zone_tier"].to_numpy(),
        feat_df["weather_norm"].to_numpy(),
        feat_df["temperature"].to_numpy(),
        feat_df["capacity"].to_numpy(),
        bundle["post_processor_flags"],
    )
    pers_pred = np.clip(feat_df["lag_1"].to_numpy(dtype=np.float64), MIN_DEMAND, MAX_DEMAND)
    lag7_pred = np.clip(feat_df["lag_7d"].to_numpy(dtype=np.float64), MIN_DEMAND, MAX_DEMAND)

    return {
        "challenger": compute_metrics(y_true, final_pred),
        "persistence": compute_metrics(y_true, pers_pred),
        "lag7d": compute_metrics(y_true, lag7_pred),
    }


def trigger_admin_reload(ml_service_url: str, internal_key: str) -> dict[str, Any]:
    url = f"{ml_service_url.rstrip('/')}/admin/reload"
    req = urllib.request.Request(
        url,
        data=b"",
        method="POST",
        headers={"X-Internal-Key": internal_key} if internal_key else {},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def rollback_version(
    version: str,
    storage: ModelRegistryStorage | None = None,
    ml_service_url: str | None = None,
    internal_key: str | None = None,
) -> dict[str, Any]:
    storage = storage or build_storage_from_env()
    pointer = storage.set_current_version(version)
    reload_res = None
    if ml_service_url:
        try:
            reload_res = trigger_admin_reload(ml_service_url, internal_key or "")
        except Exception as err:
            reload_res = {"error": str(err)}
    return {"status": "rolled_back", "pointer": pointer, "reload": reload_res}


def run_weekly_retrain(
    *,
    target_week: str | None = None,
    weekly_dir: Path | None = None,
    zones_csv: Path | None = None,
    storage: ModelRegistryStorage | None = None,
    max_weeks: int = 12,
    max_mae_regression: float = DEFAULT_MAX_MAE_REGRESSION,
    skip_export: bool = False,
    ml_service_url: str | None = None,
    internal_key: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    ml_root = Path(__file__).resolve().parents[1]
    data_dir = Path(os.environ.get("DATA_DIR", str(ml_root.parent / "data")))
    weekly_dir = weekly_dir or (data_dir / "weekly")
    zones_csv = zones_csv or (data_dir / "zones.csv")
    storage = storage or build_storage_from_env()

    closed_week_label = target_week or previous_closed_iso_week()

    if not skip_export and os.environ.get("DATABASE_URL"):
        export_week(closed_week_label, weekly_dir, zones_csv)
    else:
        refresh_weekly_index(weekly_dir, zones_csv)

    closed_weeks = get_closed_weeks(weekly_dir, max_weeks=max_weeks)
    if not closed_weeks:
        raise RuntimeError(f"No closed weeks available in {weekly_dir}")

    # Evaluate challenger on `eval_week` (just-closed week) trained strictly on earlier weeks
    eval_week = closed_week_label if any(w["week"] == closed_week_label for w in closed_weeks) else closed_weeks[-1]["week"]
    earlier_weeks = [w["week"] for w in closed_weeks if w["week"] < eval_week]

    # Train strictly on earlier_weeks (zero leakage) using an isolated temp weekly dir
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        if len(earlier_weeks) >= 1:
            prior_dir = tmp_path / "prior_weekly"
            prior_dir.mkdir(parents=True, exist_ok=True)
            for wk in earlier_weeks:
                (prior_dir / f"{wk}.csv").write_bytes((weekly_dir / f"{wk}.csv").read_bytes())
            refresh_weekly_index(prior_dir, zones_csv)

            eval_out_dir = tmp_path / "eval_model"
            train_and_evaluate(
                weekly_dir=prior_dir,
                zones_csv=zones_csv,
                output_dir=eval_out_dir,
                max_weeks=len(earlier_weeks),
                seed=seed,
                model_version=f"eval_{eval_week}",
                skip_eval=True,
            )
            eval_bundle = pickle.loads((eval_out_dir / "model_bundle.pkl").read_bytes())
            eval_scores = evaluate_bundle_on_week(
                eval_bundle, weekly_dir, zones_csv, eval_week, earlier_weeks
            )
        else:
            eval_scores = None

        # Check current champion on the same eval_week (if one exists)
        champion_mae = None
        current_ver = storage.get_current_version()
        if current_ver and eval_scores is not None:
            try:
                champ_bundle, _ = storage.load_version(current_ver)
                champ_scores = evaluate_bundle_on_week(
                    champ_bundle, weekly_dir, zones_csv, eval_week, earlier_weeks
                )
                champion_mae = champ_scores["challenger"]["mae"]
            except Exception:
                champion_mae = None

        if eval_scores is not None:
            promote, reason = should_promote_challenger(
                challenger_mae=eval_scores["challenger"]["mae"],
                challenger_rmse=eval_scores["challenger"]["rmse"],
                persistence_mae=eval_scores["persistence"]["mae"],
                persistence_rmse=eval_scores["persistence"]["rmse"],
                lag7d_mae=eval_scores["lag7d"]["mae"],
                lag7d_rmse=eval_scores["lag7d"]["rmse"],
                champion_mae=champion_mae,
                max_mae_regression=max_mae_regression,
            )
        else:
            # First week bootstrap: promote provisional model
            promote, reason = True, "Bootstrap provisional model (fewer than 2 closed weeks)."

        if not promote:
            print(f"[weekly_retrain] REJECTED challenger for {eval_week}: {reason}")
            return {
                "promoted": False,
                "reason": reason,
                "eval_week": eval_week,
                "kept_champion": current_ver,
                "eval_scores": eval_scores,
                "champion_mae": champion_mae,
            }

        # Train final promotable model on expanding window including eval_week (up to max_weeks)
        final_dir = tmp_path / "final_model"
        new_version = f"model_{eval_week}"
        manifest = train_and_evaluate(
            weekly_dir=weekly_dir,
            zones_csv=zones_csv,
            output_dir=final_dir,
            max_weeks=max_weeks,
            seed=seed,
            model_version=new_version,
            skip_eval=len(closed_weeks) < 4,
        )
        bundle_bytes = (final_dir / "model_bundle.pkl").read_bytes()
        metrics_data = json.loads((final_dir / "metrics.json").read_text(encoding="utf-8"))

        storage.save_version(new_version, bundle_bytes, manifest, metrics_data)
        pointer = storage.set_current_version(new_version)
        storage.set_drift_status({"drift_detected": False, "consecutive_drift_days": 0})

    reload_res = None
    if ml_service_url:
        try:
            reload_res = trigger_admin_reload(ml_service_url, internal_key or "")
        except Exception as err:
            reload_res = {"error": str(err)}

    print(f"[weekly_retrain] PROMOTED {new_version}: {reason}")
    return {
        "promoted": True,
        "reason": reason,
        "model_version": new_version,
        "pointer": pointer,
        "eval_week": eval_week,
        "eval_scores": eval_scores,
        "champion_mae": champion_mae,
        "reload": reload_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gridlock weekly champion/challenger retrain job.")
    parser.add_argument("--week", default=None, help="Closed ISO week label (default: previous ISO week).")
    parser.add_argument("--max-weeks", type=int, default=12)
    parser.add_argument("--max-mae-regression", type=float, default=DEFAULT_MAX_MAE_REGRESSION)
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--rollback", default=None, help="Roll back current pointer to given model version.")
    args = parser.parse_args()

    ml_url = os.environ.get("ML_SERVICE_URL", "").strip() or None
    ml_key = os.environ.get("ML_INTERNAL_KEY", "").strip()

    if args.rollback:
        res = rollback_version(args.rollback, ml_service_url=ml_url, internal_key=ml_key)
        print(json.dumps(res, indent=2))
        return

    res = run_weekly_retrain(
        target_week=args.week,
        max_weeks=args.max_weeks,
        max_mae_regression=args.max_mae_regression,
        skip_export=args.skip_export,
        ml_service_url=ml_url,
        internal_key=ml_key,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "eval_scores"}, indent=2))


if __name__ == "__main__":
    main()
