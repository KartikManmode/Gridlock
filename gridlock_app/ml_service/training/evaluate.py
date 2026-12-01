"""Day-ahead forward-chaining evaluation across days, baselines, breakdowns, and ablation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.blend import (
    apply_post_processors,
    combine_predictions,
    compute_interval_and_confidence,
    fit_blend_weights,
    fit_hour_interval_quantiles,
    select_post_processors,
)
from app.experts.oracle import OracleExpert
from app.experts.shock import ShockExpert
from app.experts.signal import SignalExpert
from app.experts.spatial import SpatialExpert
from app.features import ClimatologyStore, MAX_DEMAND, MIN_DEMAND, SlotProfileStore
from training.data import add_day_ahead_features

ALL_EXPERT_NAMES: tuple[str, ...] = ("signal", "spatial", "shock", "oracle")
BASELINES: tuple[str, ...] = (
    "same_slot_yesterday",
    "same_slot_last_week",
    "zone_dow_slot_mean",
    "same_weekday_4w_mean",
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    return {
        "r2": round(float(r2_score(y_t, y_p)), 6),
        "rmse": round(float(np.sqrt(mean_squared_error(y_t, y_p))), 6),
        "mae": round(float(mean_absolute_error(y_t, y_p)), 6),
    }


def instantiate_experts(expert_names: list[str] | tuple[str, ...], seed: int) -> dict[str, Any]:
    factories = {
        "signal": lambda: SignalExpert(seed=seed),
        "spatial": lambda: SpatialExpert(seed=seed),
        "shock": lambda: ShockExpert(seed=seed),
        "oracle": lambda: OracleExpert(seed=seed),
    }
    return {name: factories[name]() for name in expert_names}


def evaluate_forward_chaining(
    full_df: pd.DataFrame,
    closed_weeks: list[dict],
    *,
    min_prior_weeks: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Forward-chaining evaluation over days in each closed week k with >= 3 earlier weeks.

    For each fold (test week W_k):
      - Inner split: weeks[:k-1] train, week[k-1] val (with climatological weather) ->
        learns blend weights, post-processor flags, and hourly P10/P90 quantiles.
      - Outer fit: experts, SlotProfileStore, ClimatologyStore fitted strictly on weeks[:k].
      - For each calendar day T of W_k: predicts all 96 x 21 slots using ONLY data with
        ts < T 00:00 IST. Reports climatology-weather blend (headline) AND actual-weather
        blend (diagnostic only).
    """
    week_labels = [w["week"] for w in closed_weeks]
    if len(week_labels) <= min_prior_weeks:
        return {
            "status": "skipped",
            "reason": f"Need > {min_prior_weeks} closed weeks; found {len(week_labels)}.",
            "folds": [],
            "overall": {},
        }

    all_models = [
        *BASELINES,
        *ALL_EXPERT_NAMES,
        "blend",
        "blend_actual_weather_diagnostic",
    ]

    fold_records: list[dict[str, Any]] = []
    # Store concatenated test-day frames and model predictions for rich breakdowns
    test_meta_frames: list[pd.DataFrame] = []
    model_preds_chunks: dict[str, list[np.ndarray]] = {m: [] for m in all_models}
    p10_chunks: list[np.ndarray] = []
    p90_chunks: list[np.ndarray] = []
    ablation_folds: list[dict[str, Any]] = []

    for idx in range(min_prior_weeks, len(week_labels)):
        train_weeks = week_labels[:idx]
        test_week = week_labels[idx]
        inner_train_weeks = train_weeks[:-1]
        inner_val_week = train_weeks[-1]
        use_dow = len(train_weeks) >= 2

        print(f"\n[Day-Ahead Fold {idx - min_prior_weeks + 1}] Train={train_weeks[0]}..{train_weeks[-1]} -> Test={test_week}")

        # --- Inner validation (climatological weather at forecast time) ---
        inner_tr_raw = full_df[full_df["week"].isin(inner_train_weeks)].copy()
        inner_val_raw = full_df[full_df["week"] == inner_val_week].copy()
        inner_profile = SlotProfileStore.fit(inner_tr_raw, use_dow_features=len(inner_train_weeks) >= 2)
        inner_clim = ClimatologyStore.fit(inner_tr_raw)

        inner_tr_feat = add_day_ahead_features(
            inner_tr_raw, inner_tr_raw, inner_profile, inner_clim,
            use_dow_features=len(inner_train_weeks) >= 2, use_climatology_weather=False,
        )
        # Inner val simulates real D+1 forecast: day-by-day context < T, climatology weather
        val_day_frames = []
        for t_day in sorted(inner_val_raw["day_idx"].unique().tolist()):
            ctx_lt_t = full_df[(full_df["week"].isin(inner_train_weeks + [inner_val_week])) & (full_df["day_idx"] < t_day)]
            day_raw = inner_val_raw[inner_val_raw["day_idx"] == t_day]
            val_day_frames.append(
                add_day_ahead_features(
                    day_raw, ctx_lt_t, inner_profile, inner_clim,
                    use_dow_features=len(inner_train_weeks) >= 2, use_climatology_weather=True,
                )
            )
        inner_val_feat = pd.concat(val_day_frames, ignore_index=True)

        inner_experts = instantiate_experts(ALL_EXPERT_NAMES, seed=seed)
        y_itr = inner_tr_feat["demand"].to_numpy(dtype=np.float64)
        for exp in inner_experts.values():
            exp.fit(inner_tr_feat, y_itr)

        inner_val_preds = {n: exp.predict(inner_val_feat) for n, exp in inner_experts.items()}
        y_ival = inner_val_feat["demand"].to_numpy(dtype=np.float64)
        fold_weights = fit_blend_weights(inner_val_preds, y_ival, list(ALL_EXPERT_NAMES))

        blend_ival = combine_predictions(inner_val_preds, fold_weights)
        fold_pp = select_post_processors(
            blend_ival, y_ival,
            inner_val_feat["zone_tier"].to_numpy(),
            inner_val_feat["weather_norm"].to_numpy(),
            inner_val_feat["temperature"].to_numpy(),
            inner_val_feat["capacity"].to_numpy(),
        )
        blend_ival_adj = apply_post_processors(
            blend_ival,
            inner_val_feat["zone_tier"].to_numpy(),
            inner_val_feat["weather_norm"].to_numpy(),
            inner_val_feat["temperature"].to_numpy(),
            inner_val_feat["capacity"].to_numpy(),
            fold_pp,
        )
        fold_quantiles = fit_hour_interval_quantiles(
            y_ival - blend_ival_adj, inner_val_feat["hour"].to_numpy(dtype=np.int64)
        )
        print(f"  Inner weights: {fold_weights} | Post-proc: {fold_pp}")

        # --- Outer fit on all weeks[:idx] ---
        train_raw = full_df[full_df["week"].isin(train_weeks)].copy()
        test_raw = full_df[full_df["week"] == test_week].copy()
        outer_profile = SlotProfileStore.fit(train_raw, use_dow_features=use_dow)
        outer_clim = ClimatologyStore.fit(train_raw)

        train_feat = add_day_ahead_features(
            train_raw, train_raw, outer_profile, outer_clim,
            use_dow_features=use_dow, use_climatology_weather=False,
        )
        experts = instantiate_experts(ALL_EXPERT_NAMES, seed=seed)
        y_tr = train_feat["demand"].to_numpy(dtype=np.float64)
        for exp in experts.values():
            exp.fit(train_feat, y_tr)

        # --- Day-by-day D+1 evaluation across all 7 days of test_week ---
        day_clim_frames = []
        day_actual_frames = []
        for t_day in sorted(test_raw["day_idx"].unique().tolist()):
            ctx_lt_t = full_df[(full_df["week"].isin(train_weeks + [test_week])) & (full_df["day_idx"] < t_day)]
            day_raw = test_raw[test_raw["day_idx"] == t_day]
            day_clim_frames.append(
                add_day_ahead_features(
                    day_raw, ctx_lt_t, outer_profile, outer_clim,
                    use_dow_features=use_dow, use_climatology_weather=True,
                )
            )
            day_actual_frames.append(
                add_day_ahead_features(
                    day_raw, ctx_lt_t, outer_profile, outer_clim,
                    use_dow_features=use_dow, use_climatology_weather=False,
                )
            )

        test_clim = pd.concat(day_clim_frames, ignore_index=True)
        test_actual = pd.concat(day_actual_frames, ignore_index=True)
        y_test = test_clim["demand"].to_numpy(dtype=np.float64)

        exp_preds = {n: exp.predict(test_clim) for n, exp in experts.items()}
        blend_pred = apply_post_processors(
            combine_predictions(exp_preds, fold_weights),
            test_clim["zone_tier"].to_numpy(),
            test_clim["weather_norm"].to_numpy(),
            test_clim["temperature"].to_numpy(),
            test_clim["capacity"].to_numpy(),
            fold_pp,
        )

        # Diagnostic only: blend given actual D+1 weather
        exp_preds_act = {n: exp.predict(test_actual) for n, exp in experts.items()}
        blend_act_pred = apply_post_processors(
            combine_predictions(exp_preds_act, fold_weights),
            test_actual["zone_tier"].to_numpy(),
            test_actual["weather_norm"].to_numpy(),
            test_actual["temperature"].to_numpy(),
            test_actual["capacity"].to_numpy(),
            fold_pp,
        )

        # Baselines
        fold_preds: dict[str, np.ndarray] = {
            "same_slot_yesterday": np.clip(test_clim["lag_24h"].to_numpy(dtype=np.float64), MIN_DEMAND, MAX_DEMAND),
            "same_slot_last_week": np.clip(test_clim["lag_7d"].to_numpy(dtype=np.float64), MIN_DEMAND, MAX_DEMAND),
            "zone_dow_slot_mean": np.clip(test_clim["slot_profile"].to_numpy(dtype=np.float64), MIN_DEMAND, MAX_DEMAND),
            "same_weekday_4w_mean": np.clip(test_clim["same_weekday_4w_mean"].to_numpy(dtype=np.float64), MIN_DEMAND, MAX_DEMAND),
            **exp_preds,
            "blend": blend_pred,
            "blend_actual_weather_diagnostic": blend_act_pred,
        }

        # P10-P90 intervals on blend
        hrs = test_clim["hour"].to_numpy(dtype=np.int64)
        fp10 = np.empty(len(blend_pred), dtype=np.float64)
        fp90 = np.empty(len(blend_pred), dtype=np.float64)
        for i, (pv, hr) in enumerate(zip(blend_pred, hrs)):
            lo, hi, _ = compute_interval_and_confidence(float(pv), int(hr), fold_quantiles)
            fp10[i] = lo
            fp90[i] = hi

        test_meta_frames.append(
            test_clim[["week", "date_ist", "geohash", "zone_id", "hour", "is_weekend", "demand"]].copy()
        )
        for m in all_models:
            model_preds_chunks[m].append(fold_preds[m])
        p10_chunks.append(fp10)
        p90_chunks.append(fp90)

        ablation_folds.append({
            "inner_val_preds": inner_val_preds,
            "y_inner_val": y_ival,
            "test_exp_preds": exp_preds,
            "y_test": y_test,
        })

        fold_met = {m: compute_metrics(y_test, fold_preds[m]) for m in all_models}
        cov = float(np.mean((y_test >= fp10) & (y_test <= fp90)))
        fold_records.append({
            "fold": idx - min_prior_weeks + 1,
            "train_weeks": train_weeks,
            "test_week": test_week,
            "learned_weights": fold_weights,
            "post_processors": fold_pp,
            "interval_coverage": round(cov, 4),
            "metrics": fold_met,
        })
        print(
            f"  Test RMSE: blend={fold_met['blend']['rmse']:.4f} | "
            f"diag_actual_wx={fold_met['blend_actual_weather_diagnostic']['rmse']:.4f} | "
            f"lag7d={fold_met['same_slot_last_week']['rmse']:.4f} | "
            f"4w_mean={fold_met['same_weekday_4w_mean']['rmse']:.4f} | cov={cov:.3f}"
        )

    # --- Aggregate overall, per-zone, per-hour, and weekday vs weekend ---
    eval_meta = pd.concat(test_meta_frames, ignore_index=True)
    y_all = eval_meta["demand"].to_numpy(dtype=np.float64)
    preds_all = {m: np.concatenate(model_preds_chunks[m]) for m in all_models}
    p10_all = np.concatenate(p10_chunks)
    p90_all = np.concatenate(p90_chunks)

    overall = {m: compute_metrics(y_all, preds_all[m]) for m in all_models}
    # Add mean ± std across folds for headline comparison
    fold_stats: dict[str, dict[str, float]] = {}
    for m in all_models:
        r2s = [fr["metrics"][m]["r2"] for fr in fold_records]
        rmses = [fr["metrics"][m]["rmse"] for fr in fold_records]
        maes = [fr["metrics"][m]["mae"] for fr in fold_records]
        fold_stats[m] = {
            "r2_mean": round(float(np.mean(r2s)), 6),
            "r2_std": round(float(np.std(r2s)), 6),
            "rmse_mean": round(float(np.mean(rmses)), 6),
            "rmse_std": round(float(np.std(rmses)), 6),
            "mae_mean": round(float(np.mean(maes)), 6),
            "mae_std": round(float(np.std(maes)), 6),
        }

    # Weekday vs Weekend
    wk_mask = eval_meta["is_weekend"].to_numpy(dtype=int) == 0
    weekday_vs_weekend = {
        "weekday": {m: compute_metrics(y_all[wk_mask], preds_all[m][wk_mask]) for m in all_models},
        "weekend": {m: compute_metrics(y_all[~wk_mask], preds_all[m][~wk_mask]) for m in all_models},
    }

    # Per-zone (21 zones)
    per_zone: dict[str, dict[str, Any]] = {}
    for gh in sorted(eval_meta["geohash"].unique().tolist()):
        z_mask = (eval_meta["geohash"] == gh).to_numpy()
        per_zone[gh] = {m: compute_metrics(y_all[z_mask], preds_all[m][z_mask]) for m in all_models}

    # Per-hour of day (0..23)
    per_hour: dict[str, dict[str, Any]] = {}
    hr_arr = eval_meta["hour"].to_numpy(dtype=int)
    for hr in range(24):
        h_mask = hr_arr == hr
        per_hour[str(hr)] = {m: compute_metrics(y_all[h_mask], preds_all[m][h_mask]) for m in all_models}

    # Empirical P10-P90 coverage (overall + weekday/weekend)
    coverage_overall = round(float(np.mean((y_all >= p10_all) & (y_all <= p90_all))), 4)
    coverage_weekday = round(float(np.mean((y_all[wk_mask] >= p10_all[wk_mask]) & (y_all[wk_mask] <= p90_all[wk_mask]))), 4)
    coverage_weekend = round(float(np.mean((y_all[~wk_mask] >= p10_all[~wk_mask]) & (y_all[~wk_mask] <= p90_all[~wk_mask]))), 4)

    # --- Leave-one-expert-out ablation ---
    def eval_ablation_subset(subset: list[str]) -> dict[str, Any]:
        yt_list, yp_list = [], []
        for af in ablation_folds:
            w_sub = fit_blend_weights(af["inner_val_preds"], af["y_inner_val"], subset)
            yt_list.append(af["y_test"])
            yp_list.append(combine_predictions(af["test_exp_preds"], w_sub))
        met = compute_metrics(np.concatenate(yt_list), np.concatenate(yp_list))
        return {"experts": subset, **met}

    ablation: dict[str, dict[str, Any]] = {"full_blend": eval_ablation_subset(list(ALL_EXPERT_NAMES))}
    for ex in ALL_EXPERT_NAMES:
        ablation[f"drop_{ex}"] = eval_ablation_subset([e for e in ALL_EXPERT_NAMES if e != ex])

    active_experts = list(ALL_EXPERT_NAMES)
    dropped_experts: list[str] = []
    cur_rmse = ablation["full_blend"]["rmse"]
    while len(active_experts) > 1:
        best_cand = None
        best_rmse = cur_rmse
        for ex in active_experts:
            trial = [e for e in active_experts if e != ex]
            res_t = eval_ablation_subset(trial)
            if res_t["rmse"] <= best_rmse:
                best_rmse = res_t["rmse"]
                best_cand = ex
        if best_cand is None:
            break
        active_experts.remove(best_cand)
        dropped_experts.append(best_cand)
        cur_rmse = best_rmse

    return {
        "status": "completed",
        "num_folds": len(fold_records),
        "total_eval_rows": int(len(y_all)),
        "folds": fold_records,
        "overall": overall,
        "fold_stats": fold_stats,
        "weekday_vs_weekend": weekday_vs_weekend,
        "per_zone": per_zone,
        "per_hour": per_hour,
        "interval_coverage": {
            "overall": coverage_overall,
            "weekday": coverage_weekday,
            "weekend": coverage_weekend,
            "target": 0.80,
        },
        "ablation": ablation,
        "active_experts": active_experts,
        "dropped_experts": dropped_experts,
    }


def format_metrics_table(eval_result: dict[str, Any]) -> str:
    if eval_result.get("status") != "completed":
        return f"Evaluation skipped: {eval_result.get('reason')}"

    lines = [
        f"Day-Ahead Forward-Chaining Folds: {eval_result['num_folds']} "
        f"({eval_result['total_eval_rows']} rows) | Active Experts: {eval_result['active_experts']}",
        "-" * 96,
        f"{'Model':<34} {'R2 (mean±std)':<19} {'RMSE (mean±std)':<19} {'MAE (mean±std)':<19}",
        "-" * 96,
    ]
    for m, st in eval_result["fold_stats"].items():
        r2_s = f"{st['r2_mean']:.4f}±{st['r2_std']:.4f}"
        rmse_s = f"{st['rmse_mean']:.4f}±{st['rmse_std']:.4f}"
        mae_s = f"{st['mae_mean']:.4f}±{st['mae_std']:.4f}"
        lines.append(f"{m:<34} {r2_s:<19} {rmse_s:<19} {mae_s:<19}")

    lines.append("-" * 96)
    cov = eval_result["interval_coverage"]
    lines.append(
        f"P10-P90 Empirical Coverage: overall={cov['overall']:.1%} | "
        f"weekday={cov['weekday']:.1%} | weekend={cov['weekend']:.1%} (target ~80%)"
    )

    lines.append("\nWeekday vs Weekend (Blend vs Best Baseline):")
    for split in ("weekday", "weekend"):
        s = eval_result["weekday_vs_weekend"][split]
        lines.append(
            f"  {split:<8} -> blend RMSE={s['blend']['rmse']:.5f} MAE={s['blend']['mae']:.5f} | "
            f"4w_mean RMSE={s['same_weekday_4w_mean']['rmse']:.5f} MAE={s['same_weekday_4w_mean']['mae']:.5f} | "
            f"lag7d RMSE={s['same_slot_last_week']['rmse']:.5f}"
        )

    lines.append("\nAblation (Leave-One-Expert-Out):")
    lines.append(f"{'Variant':<16} {'R2':<10} {'RMSE':<12} {'MAE':<12}")
    for var_name, row in eval_result["ablation"].items():
        lines.append(f"{var_name:<16} {row['r2']:<10.5f} {row['rmse']:<12.5f} {row['mae']:<12.5f}")
    lines.append(
        f"Dropped non-contributing experts: {eval_result['dropped_experts']}"
        if eval_result["dropped_experts"]
        else "All 4 experts contributed; none dropped."
    )
    return "\n".join(lines)
