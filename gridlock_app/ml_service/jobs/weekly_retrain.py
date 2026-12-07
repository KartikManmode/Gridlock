"""Weekly scheduled job (Monday ~00:45 IST): train challenger on closed weeks,
test day-ahead against baselines + current champion on just-closed week, promote or keep champion.

Usage (from gridlock_app/ml_service):
    python -m jobs.weekly_retrain [--week YYYY-Www] [--skip-export] [--rollback VERSION]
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
from app.features import ClimatologyStore, IST, MAX_DEMAND, MIN_DEMAND
from jobs.export_week import export_week, resolve_database_url
from jobs.weekly_index import parse_iso_week_bounds, refresh_weekly_index
from registry.storage import ModelRegistryStorage, build_storage_from_env
from training.data import (
    add_day_ahead_features,
    get_closed_weeks,
    load_weeks_dataframe,
)
from training.evaluate import compute_metrics
from training.train import train_and_evaluate

DEFAULT_MAX_MAE_REGRESSION = 0.02  # Allow at most +2% MAE regression vs current champion
BASELINE_NAMES = [
    "same_slot_yesterday",
    "same_slot_last_week",
    "zone_dow_slot_mean",
    "same_weekday_4w_mean",
]


def previous_closed_iso_week(now_ist: datetime | None = None) -> str:
    now_ist = now_ist or datetime.now(IST)
    last_week_day = (now_ist - timedelta(days=7)).date()
    iso_year, iso_wk, _ = last_week_day.isocalendar()
    return f"{iso_year}-W{iso_wk:02d}"


def should_promote_challenger(
    *,
    challenger_mae: float,
    challenger_rmse: float,
    best_baseline_name: str,
    best_baseline_mae: float,
    best_baseline_rmse: float,
    champion_mae: float | None = None,
    max_mae_regression: float = DEFAULT_MAX_MAE_REGRESSION,
) -> tuple[bool, str]:
    """Day-ahead champion/challenger promotion gate.

    Promote only if challenger beats the best baseline AND is <= 2% worse
    than the current champion on MAE over the just-closed week.
    """
    if challenger_mae >= best_baseline_mae:
        return (
            False,
            f"Challenger MAE ({challenger_mae:.5f}) did not beat best baseline "
            f"'{best_baseline_name}' (mae={best_baseline_mae:.5f}, rmse={best_baseline_rmse:.5f}).",
        )
    if champion_mae is not None and champion_mae > 0.0:
        max_allowed = champion_mae * (1.0 + max_mae_regression)
        if challenger_mae > max_allowed:
            return (
                False,
                f"Challenger MAE {challenger_mae:.5f} exceeds champion threshold {max_allowed:.5f} "
                f"(champion={champion_mae:.5f}, max_regression={max_mae_regression:.2%}).",
            )
    return (
        True,
        f"Challenger beat best baseline '{best_baseline_name}' "
        f"(mae={challenger_mae:.5f} < {best_baseline_mae:.5f}) and satisfied champion gate.",
    )


def evaluate_bundle_on_week(
    bundle: dict[str, Any],
    weekly_dir: Path,
    zones_csv: Path,
    eval_week: str,
    context_weeks: list[str],
    *,
    use_climatology_for_weather: bool = True,
) -> dict[str, Any]:
    """Evaluate a trained day-ahead bundle on `eval_week` vs all 4 D+1 baselines."""
    full_df, _, _ = load_weeks_dataframe(
        weekly_dir, zones_csv, week_labels=context_weeks + [eval_week], closed_only=False
    )
    eval_raw = full_df[full_df["week"] == eval_week].copy()

    climatology_store: ClimatologyStore = bundle.get("climatology_store") or ClimatologyStore()
    feat_df = add_day_ahead_features(
        eval_raw,
        full_df,
        bundle["slot_profile_store"],
        climatology_store,
        use_dow_features=bool(bundle.get("use_dow_features", True)),
        use_climatology_weather=use_climatology_for_weather,
    )
    y_true = feat_df["demand"].to_numpy(dtype=np.float64)
    exp_preds = {n: bundle["experts"][n].predict(feat_df) for n in bundle["active_experts"]}
    blended = combine_predictions(exp_preds, bundle["blend_weights"])
    final_pred = np.clip(
        apply_post_processors(
            blended,
            feat_df["zone_tier"].to_numpy(),
            feat_df["weather_norm"].to_numpy(),
            feat_df["temperature"].to_numpy(),
            feat_df["capacity"].to_numpy(),
            bundle["post_processor_flags"],
        ),
        MIN_DEMAND,
        MAX_DEMAND,
    )

    baseline_preds = {
        "same_slot_yesterday": np.clip(feat_df["lag_24h"].to_numpy(dtype=np.float64), MIN_DEMAND, MAX_DEMAND),
        "same_slot_last_week": np.clip(feat_df["lag_7d"].to_numpy(dtype=np.float64), MIN_DEMAND, MAX_DEMAND),
        "zone_dow_slot_mean": np.clip(feat_df["slot_profile"].to_numpy(dtype=np.float64), MIN_DEMAND, MAX_DEMAND),
        "same_weekday_4w_mean": np.clip(
            feat_df["same_weekday_4w_mean"].to_numpy(dtype=np.float64),
            MIN_DEMAND,
            MAX_DEMAND,
        ),
    }

    baselines = {name: compute_metrics(y_true, pred) for name, pred in baseline_preds.items()}
    best_baseline_name = min(baselines.keys(), key=lambda k: baselines[k]["mae"])

    return {
        "challenger": compute_metrics(y_true, final_pred),
        "baselines": baselines,
        "best_baseline_name": best_baseline_name,
        "best_baseline": baselines[best_baseline_name],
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


def _sync_missing_closed_weeks_from_db(
    db_url: str,
    weekly_dir: Path,
    zones_csv: Path,
    up_to_week: str,
    max_weeks: int,
) -> None:
    """Export any prior closed ISO weeks present in Postgres that are missing on disk."""
    import psycopg2

    is_local = "localhost" in db_url or "127.0.0.1" in db_url
    conn = psycopg2.connect(db_url, sslmode="disable" if is_local else "require")
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT DISTINCT TO_CHAR((recorded_at AT TIME ZONE 'Asia/Kolkata')::date, 'IYYY-"W"IW') AS wk
                FROM traffic_sensor_records
                ORDER BY wk ASC
                """
            )
            weeks_in_db = [str(r[0]) for r in cur.fetchall() if r[0] and str(r[0]) <= up_to_week]
    finally:
        conn.close()

    for wk in weeks_in_db[-(max_weeks + 1):]:
        if wk == up_to_week or not (weekly_dir / f"{wk}.csv").exists():
            export_week(wk, weekly_dir, zones_csv, database_url=db_url)


def run_weekly_retrain(
    *,
    target_week: str | None = None,
    weekly_dir: Path | None = None,
    zones_csv: Path | None = None,
    storage: ModelRegistryStorage | None = None,
    max_weeks: int = 12,
    challenger_train_weeks: int | None = None,
    max_mae_regression: float = DEFAULT_MAX_MAE_REGRESSION,
    skip_export: bool = False,
    ml_service_url: str | None = None,
    internal_key: str | None = None,
    seed: int = 42,
    version_tag: str | None = None,
    as_of_ist: datetime | None = None,
) -> dict[str, Any]:
    ml_root = Path(__file__).resolve().parents[1]
    try:
        from dotenv import load_dotenv

        load_dotenv(ml_root.parent / ".env", override=False)
    except ImportError:
        pass

    data_dir = Path(os.environ.get("DATA_DIR", str(ml_root.parent / "data")))
    weekly_dir = weekly_dir or (data_dir / "weekly")
    zones_csv = zones_csv or (data_dir / "zones.csv")
    storage = storage or build_storage_from_env()

    closed_week_label = target_week or previous_closed_iso_week()
    now_ref = as_of_ist
    if now_ref is None and target_week:
        _, target_end_ist = parse_iso_week_bounds(target_week)
        now_ref = max(datetime.now(IST), target_end_ist + timedelta(minutes=16))

    if not skip_export:
        try:
            db_url = resolve_database_url()
        except RuntimeError:
            db_url = ""
        if db_url:
            _sync_missing_closed_weeks_from_db(
                db_url, weekly_dir, zones_csv, closed_week_label, max_weeks
            )
            if now_ref is not None:
                refresh_weekly_index(weekly_dir, zones_csv, now_ist=now_ref)
        else:
            refresh_weekly_index(weekly_dir, zones_csv, now_ist=now_ref)
    else:
        refresh_weekly_index(weekly_dir, zones_csv, now_ist=now_ref)

    closed_weeks = [w for w in get_closed_weeks(weekly_dir, max_weeks=max_weeks) if int(w.get("row_count", 0)) > 0]
    if not closed_weeks:
        raise RuntimeError(f"No non-empty closed weeks available in {weekly_dir}")

    eval_week = closed_week_label if any(w["week"] == closed_week_label for w in closed_weeks) else closed_weeks[-1]["week"]
    earlier_weeks = [w["week"] for w in closed_weeks if w["week"] < eval_week]
    if challenger_train_weeks is not None and challenger_train_weeks > 0:
        train_earlier = earlier_weeks[-challenger_train_weeks:]
    else:
        train_earlier = earlier_weeks

    previous_pointer = storage.get_current_version()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        if len(train_earlier) >= 1:
            prior_dir = tmp_path / "prior_weekly"
            prior_dir.mkdir(parents=True, exist_ok=True)
            for wk in train_earlier:
                (prior_dir / f"{wk}.csv").write_bytes((weekly_dir / f"{wk}.csv").read_bytes())
            refresh_weekly_index(prior_dir, zones_csv, now_ist=now_ref)

            eval_out_dir = tmp_path / "eval_model"
            train_and_evaluate(
                weekly_dir=prior_dir,
                zones_csv=zones_csv,
                output_dir=eval_out_dir,
                max_weeks=len(train_earlier),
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

        champion_mae = None
        champion_rmse = None
        if previous_pointer and eval_scores is not None:
            try:
                champ_bundle, _ = storage.load_version(previous_pointer)
                champ_scores = evaluate_bundle_on_week(
                    champ_bundle, weekly_dir, zones_csv, eval_week, earlier_weeks
                )
                champion_mae = champ_scores["challenger"]["mae"]
                champion_rmse = champ_scores["challenger"]["rmse"]
            except Exception as err:
                print(f"[weekly_retrain] Warning: unable to score champion '{previous_pointer}': {err}")
                champion_mae = None

        if eval_scores is not None:
            promote, reason = should_promote_challenger(
                challenger_mae=eval_scores["challenger"]["mae"],
                challenger_rmse=eval_scores["challenger"]["rmse"],
                best_baseline_name=eval_scores["best_baseline_name"],
                best_baseline_mae=eval_scores["best_baseline"]["mae"],
                best_baseline_rmse=eval_scores["best_baseline"]["rmse"],
                champion_mae=champion_mae,
                max_mae_regression=max_mae_regression,
            )
        else:
            promote, reason = True, "Bootstrap provisional model (fewer than 2 closed weeks)."

        now_iso = datetime.now(IST).isoformat()
        if not promote:
            print(f"[weekly_retrain] REJECTED challenger for {eval_week}: {reason}")
            promotion_record = {
                "promoted": False,
                "reason": reason,
                "eval_week": eval_week,
                "kept_champion": previous_pointer,
                "previous_pointer": previous_pointer,
                "new_pointer": previous_pointer,
                "challenger_mae": eval_scores["challenger"]["mae"] if eval_scores else None,
                "champion_mae": champion_mae,
                "best_baseline_name": eval_scores["best_baseline_name"] if eval_scores else None,
                "best_baseline_mae": eval_scores["best_baseline"]["mae"] if eval_scores else None,
                "decided_at": now_iso,
            }
            storage.update_pipeline_status({
                "last_weekly_run_at": now_iso,
                "last_promotion": promotion_record,
            })
            return {
                **promotion_record,
                "eval_scores": eval_scores,
                "champion_rmse": champion_rmse,
            }

        final_dir = tmp_path / "final_model"
        new_version = version_tag or f"model_{eval_week}"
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
        promotion_record = {
            "promoted": True,
            "reason": reason,
            "eval_week": eval_week,
            "model_version": new_version,
            "previous_pointer": previous_pointer,
            "new_pointer": pointer["version"],
            "challenger_mae": eval_scores["challenger"]["mae"] if eval_scores else None,
            "champion_mae": champion_mae,
            "best_baseline_name": eval_scores["best_baseline_name"] if eval_scores else None,
            "best_baseline_mae": eval_scores["best_baseline"]["mae"] if eval_scores else None,
            "decided_at": now_iso,
        }
        storage.update_pipeline_status({
            "last_weekly_run_at": now_iso,
            "last_promotion": promotion_record,
        })

    reload_res = None
    if ml_service_url:
        try:
            reload_res = trigger_admin_reload(ml_service_url, internal_key or "")
        except Exception as err:
            reload_res = {"error": str(err)}

    print(f"[weekly_retrain] PROMOTED {new_version}: {reason}")
    return {
        **promotion_record,
        "pointer": pointer,
        "eval_scores": eval_scores,
        "champion_rmse": champion_rmse,
        "reload": reload_res,
    }


def main() -> None:
    try:
        from dotenv import load_dotenv

        ml_root = Path(__file__).resolve().parents[1]
        load_dotenv(ml_root.parent / ".env", override=False)
    except ImportError:
        pass

    parser = argparse.ArgumentParser(description="Gridlock day-ahead weekly champion/challenger retrain job.")
    parser.add_argument("--week", default=None, help="Closed ISO week label (default: previous ISO week).")
    parser.add_argument("--max-weeks", type=int, default=12)
    parser.add_argument("--challenger-train-weeks", type=int, default=None, help="Limit challenger prior weeks (e.g. 1 for rejection drill).")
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
        challenger_train_weeks=args.challenger_train_weeks,
        max_mae_regression=args.max_mae_regression,
        skip_export=args.skip_export,
        ml_service_url=ml_url,
        internal_key=ml_key,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
