"""Forward-chaining weekly evaluation, recursive horizon rollout, baselines, and ablation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.blend import (
    apply_post_processors,
    combine_predictions,
    fit_blend_weights,
    fit_interval_quantiles,
    horizon_bucket,
    select_post_processors,
)
from app.experts.oracle import OracleExpert
from app.experts.shock import ShockExpert
from app.experts.signal import SignalExpert
from app.experts.spatial import SpatialExpert
from app.features import (
    MAX_DEMAND,
    MIN_DEMAND,
    SlotProfileStore,
    normalize_weather,
)
from training.data import add_time_and_lag_features

EVAL_HORIZONS: tuple[int, ...] = (1, 4, 12, 24, 48, 96)
ALL_EXPERT_NAMES: tuple[str, ...] = ("signal", "spatial", "shock", "oracle")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    return {
        "r2": float(r2_score(y_t, y_p)),
        "rmse": float(np.sqrt(mean_squared_error(y_t, y_p))),
        "mae": float(mean_absolute_error(y_t, y_p)),
    }


def js_heuristic_predict_batch(df: pd.DataFrame) -> np.ndarray:
    """Faithful Python port of the legacy JS heuristic engine (backend/src/ml_engine/)."""
    t_hours = df["hour"].to_numpy(dtype=np.float64) + df["minute"].to_numpy(dtype=np.float64) / 60.0
    lag1 = df["lag_1"].to_numpy(dtype=np.float64)
    lag2 = df["lag_2"].to_numpy(dtype=np.float64)
    rolling_mean = df["rolling_mean_4"].to_numpy(dtype=np.float64)
    lat = df["lat"].to_numpy(dtype=np.float64)
    lon = df["lon"].to_numpy(dtype=np.float64)
    cap = df["capacity"].to_numpy(dtype=np.float64)
    tiers = df["zone_tier"].astype(str).to_numpy()
    weathers = df["weather_norm"].astype(str).to_numpy()
    temps = df["temperature"].to_numpy(dtype=np.float64)

    # 1. JS SignalExpert
    m_peak = np.exp(-((t_hours - 9.0) ** 2) / (2.0 * (1.8**2)))
    e_peak = np.exp(-((t_hours - 18.0) ** 2) / (2.0 * (2.2**2)))
    base_cycle = 0.05 + 0.55 * np.maximum(m_peak, e_peak * 1.1)
    p_signal = 0.4 * base_cycle + 0.6 * lag1

    # 2. JS SpatialExpert
    b1 = np.sin(lat * 120.0) * np.cos(lon * 120.0)
    b2 = np.sin(lat * 360.0) * np.cos(lon * 360.0)
    spatial_factor = 0.5 + 0.3 * b1 + 0.2 * b2
    tier_map = {"Core City": 0.55, "Mid-Ring": 0.40, "Periphery": 0.25}
    tier_base = np.array([tier_map.get(t, 0.35) for t in tiers], dtype=np.float64)
    cap_factor = np.minimum(1.2, cap / 2000.0)
    p_spatial = (tier_base * 0.7 + spatial_factor * 0.3) * cap_factor

    # 3. JS ShockExpert
    vel = lag1 - lag2
    shock_premium = np.where(vel > 0.08, vel * 1.5, 0.0)
    p_shock = np.minimum(1.0, lag1 + shock_premium)

    # 4. JS OracleExpert (legacy lagExtractor.js mapped lag_24h_demand to rollingMean)
    p_oracle = rolling_mean

    base = 0.35 * p_signal + 0.25 * p_spatial + 0.20 * p_shock + 0.20 * p_oracle
    stab_mask = (rolling_mean > 0.0) & ((base / np.maximum(rolling_mean, 1e-9)) > 1.15)
    base[stab_mask] *= 0.95

    is_rain = np.array([normalize_weather(w) == "Rainy" for w in weathers], dtype=bool)
    is_core = tiers == "Core City"
    base[is_rain & is_core] *= 0.986
    base[is_rain & ~is_core] *= 1.05

    thermo_mask = base > 0.40
    base[thermo_mask] = np.power(base[thermo_mask], 0.93)

    heat_mask = (temps > 40.0) & (cap >= 2000.0)
    base[heat_mask] = np.power(base[heat_mask], 0.70)

    return np.clip(base, 0.05, 1.0)


def instantiate_experts(expert_names: list[str] | tuple[str, ...], seed: int) -> dict[str, Any]:
    factories = {
        "signal": lambda: SignalExpert(seed=seed),
        "spatial": lambda: SpatialExpert(seed=seed),
        "shock": lambda: ShockExpert(seed=seed),
        "oracle": lambda: OracleExpert(seed=seed),
    }
    return {name: factories[name]() for name in expert_names}


def rollout_model_predictions(
    *,
    test_df: pd.DataFrame,
    context_df: pd.DataFrame,
    slot_profile_store: SlotProfileStore,
    origin_slots: list[int],
    horizons: tuple[int, ...],
    predict_fn,
    use_dow_features: bool = True,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Run causal recursive rollout from each origin slot up to max(horizons).

    At step s = 1, target_slot = origin_slot + 1, using true observed lags up to origin_slot.
    At step s > 1, lag_1..lag_4 shift in the model's own prior predictions, while
    lag_24h and lag_7d come from true observed history (since s <= 96 => target - 96 <= origin).
    Returns {horizon: (y_true, y_pred)}.
    """
    max_h = max(horizons)
    eval_set = set(horizons)

    # Index target slot metadata & observed demand
    row_by_key: dict[tuple[str, int], int] = {
        (str(gh), int(s)): idx
        for idx, (gh, s) in enumerate(zip(test_df["geohash"], test_df["slot_idx"]))
    }
    demand_lookup: dict[tuple[str, int], float] = dict(
        zip(
            zip(context_df["geohash"].astype(str), context_df["slot_idx"].astype(int)),
            context_df["demand"].astype(float),
        )
    )
    geohashes = sorted(test_df["geohash"].unique().tolist())

    # Initialize trajectory state at origin_slot (before step 1)
    traj_meta: list[tuple[str, int]] = []
    lag_buf: list[list[float]] = []  # [lag_1, lag_2, lag_3, lag_4] at origin

    for orig in origin_slots:
        for gh in geohashes:
            if (gh, orig + max_h) not in row_by_key:
                continue
            traj_meta.append((gh, orig))
            # Initial lags for step 1: demand at orig, orig-1, orig-2, orig-3
            init_lags = []
            for k in (0, 1, 2, 3):
                val = demand_lookup.get((gh, orig - k))
                if val is None:
                    val = float(slot_profile_store.global_mean)
                init_lags.append(val)
            lag_buf.append(init_lags)

    lag_arr = np.array(lag_buf, dtype=np.float64)  # shape (M, 4) -> [lag1, lag2, lag3, lag4]
    results: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for step in range(1, max_h + 1):
        row_indices = [row_by_key[(gh, orig + step)] for gh, orig in traj_meta]
        step_df = test_df.iloc[row_indices].copy().reset_index(drop=True)

        # Populate cyclical IST features
        step_df["hour_sin"] = np.sin(2.0 * np.pi * step_df["hour"] / 24.0)
        step_df["hour_cos"] = np.cos(2.0 * np.pi * step_df["hour"] / 24.0)
        step_df["minute_sin"] = np.sin(2.0 * np.pi * step_df["minute_of_day"] / 1440.0)
        step_df["minute_cos"] = np.cos(2.0 * np.pi * step_df["minute_of_day"] / 1440.0)
        if use_dow_features:
            step_df["dow_sin"] = np.sin(2.0 * np.pi * step_df["dow"] / 7.0)
            step_df["dow_cos"] = np.cos(2.0 * np.pi * step_df["dow"] / 7.0)
            step_df["is_weekend"] = (step_df["dow"] >= 5).astype(np.float32)
        else:
            step_df["dow_sin"] = 0.0
            step_df["dow_cos"] = 0.0
            step_df["is_weekend"] = 0.0

        step_df["slot_profile"] = slot_profile_store.lookup_series(
            step_df["geohash"], step_df["dow"], step_df["is_weekend"], step_df["slot_of_day"]
        )

        # Inject recursive short-term lags
        step_df["lag_1"] = lag_arr[:, 0]
        step_df["lag_2"] = lag_arr[:, 1]
        step_df["lag_3"] = lag_arr[:, 2]
        step_df["lag_4"] = lag_arr[:, 3]

        # True historical lag_24h and lag_7d (both <= origin_slot for step <= 96)
        profiles = step_df["slot_profile"].to_numpy(dtype=np.float64)
        l24 = np.empty(len(step_df), dtype=np.float64)
        l7d = np.empty(len(step_df), dtype=np.float64)
        imp = np.zeros(len(step_df), dtype=np.float32)
        for i, ((gh, orig), prof) in enumerate(zip(traj_meta, profiles)):
            t_slot = orig + step
            v24 = demand_lookup.get((gh, t_slot - 96))
            v7d = demand_lookup.get((gh, t_slot - 672))
            if v24 is None:
                v24 = prof
                imp[i] = 1.0
            if v7d is None:
                v7d = prof
                imp[i] = 1.0
            l24[i] = v24
            l7d[i] = v7d

        step_df["lag_24h"] = l24
        step_df["lag_7d"] = l7d
        step_df["is_imputed"] = imp
        step_df["demand_velocity"] = step_df["lag_1"] - step_df["lag_2"]
        step_df["demand_accel"] = step_df["demand_velocity"] - (step_df["lag_2"] - step_df["lag_3"])
        step_df["rolling_mean_4"] = (
            step_df["lag_1"] + step_df["lag_2"] + step_df["lag_3"] + step_df["lag_4"]
        ) / 4.0

        preds = np.asarray(predict_fn(step_df), dtype=np.float64)
        y_true = step_df["demand"].to_numpy(dtype=np.float64)

        if step in eval_set:
            results[step] = (y_true, preds)

        # Shift recursive buffer: new lag_1 = preds, lag_2 = old lag_1, ...
        lag_arr = np.column_stack([preds, lag_arr[:, 0], lag_arr[:, 1], lag_arr[:, 2]])

    return results


def evaluate_forward_chaining(
    full_df: pd.DataFrame,
    closed_weeks: list[dict],
    *,
    min_prior_weeks: int = 3,
    seed: int = 42,
    rollout_stride: int = 8,
) -> dict[str, Any]:
    """Run leak-free forward-chaining evaluation across closed weeks.

    For each closed week k with >= min_prior_weeks earlier weeks:
      - Inner split: weeks[:k-1] train, week[k-1] val -> learns blend weights,
        post-processor flags, and validation residuals without seeing week k.
      - Outer fit: retrain experts on weeks[:k] -> evaluate on week k across
        h in {1, 4, 12, 24, 48, 96}.
    Also runs leave-one-expert-out ablation across the fold predictions.
    """
    week_labels = [w["week"] for w in closed_weeks]
    if len(week_labels) <= min_prior_weeks:
        return {
            "status": "skipped",
            "reason": f"Need > {min_prior_weeks} closed weeks for forward-chaining; found {len(week_labels)}.",
            "folds": [],
            "summary": {},
        }

    fold_records: list[dict] = []
    # Collect predictions per model & horizon across folds: model -> horizon -> list[(y_true, y_pred)]
    all_models = ["persistence", "same_slot_last_week", "js_heuristic", *ALL_EXPERT_NAMES, "blend"]
    collected: dict[str, dict[int, list[tuple[np.ndarray, np.ndarray]]]] = {
        m: {h: [] for h in EVAL_HORIZONS} for m in all_models
    }
    # Store expert predictions on blend's rollout trajectories for leave-one-out ablation
    ablation_trajectories: list[dict[str, Any]] = []

    for idx in range(min_prior_weeks, len(week_labels)):
        train_weeks = week_labels[:idx]
        test_week = week_labels[idx]
        inner_train_weeks = train_weeks[:-1]
        inner_val_week = train_weeks[-1]
        use_dow = len(train_weeks) >= 2

        print(f"\n[Eval Fold {idx - min_prior_weeks + 1}] Train={train_weeks[0]}..{train_weeks[-1]} -> Test={test_week}")

        # --- Inner validation for leak-free blend weights & post-processors ---
        inner_train_raw = full_df[full_df["week"].isin(inner_train_weeks)].copy()
        inner_val_raw = full_df[full_df["week"] == inner_val_week].copy()
        inner_ctx = full_df[full_df["week"].isin(inner_train_weeks + [inner_val_week])].copy()

        inner_profile = SlotProfileStore.fit(inner_train_raw, use_dow_features=len(inner_train_weeks) >= 2)
        inner_train_feat = add_time_and_lag_features(
            inner_train_raw, inner_train_raw, inner_profile, use_dow_features=len(inner_train_weeks) >= 2
        )
        inner_val_feat = add_time_and_lag_features(
            inner_val_raw, inner_ctx, inner_profile, use_dow_features=len(inner_train_weeks) >= 2
        )

        inner_experts = instantiate_experts(ALL_EXPERT_NAMES, seed=seed)
        y_inner_tr = inner_train_feat["demand"].to_numpy(dtype=np.float64)
        for exp in inner_experts.values():
            exp.fit(inner_train_feat, y_inner_tr)

        inner_val_preds = {name: exp.predict(inner_val_feat) for name, exp in inner_experts.items()}
        y_inner_val = inner_val_feat["demand"].to_numpy(dtype=np.float64)
        fold_weights = fit_blend_weights(inner_val_preds, y_inner_val, list(ALL_EXPERT_NAMES))

        blend_inner_val = combine_predictions(inner_val_preds, fold_weights)
        fold_pp_flags = select_post_processors(
            blend_inner_val,
            y_inner_val,
            inner_val_feat["zone_tier"].to_numpy(),
            inner_val_feat["weather_norm"].to_numpy(),
            inner_val_feat["temperature"].to_numpy(),
            inner_val_feat["capacity"].to_numpy(),
        )
        print(f"  Learned inner weights: {fold_weights} | Post-processors: {fold_pp_flags}")

        # --- Outer training on all weeks[:idx] ---
        train_raw = full_df[full_df["week"].isin(train_weeks)].copy()
        test_raw = full_df[full_df["week"] == test_week].copy()
        outer_ctx = full_df[full_df["week"].isin(train_weeks + [test_week])].copy()

        outer_profile = SlotProfileStore.fit(train_raw, use_dow_features=use_dow)
        train_feat = add_time_and_lag_features(train_raw, train_raw, outer_profile, use_dow_features=use_dow)
        test_feat_1step = add_time_and_lag_features(test_raw, outer_ctx, outer_profile, use_dow_features=use_dow)

        experts = instantiate_experts(ALL_EXPERT_NAMES, seed=seed)
        y_tr = train_feat["demand"].to_numpy(dtype=np.float64)
        for exp in experts.values():
            exp.fit(train_feat, y_tr)

        # --- Evaluate h=1 across all 14,112 rows of test_week ---
        y_test_1 = test_feat_1step["demand"].to_numpy(dtype=np.float64)
        exp_preds_1 = {name: exp.predict(test_feat_1step) for name, exp in experts.items()}
        blend_1 = apply_post_processors(
            combine_predictions(exp_preds_1, fold_weights),
            test_feat_1step["zone_tier"].to_numpy(),
            test_feat_1step["weather_norm"].to_numpy(),
            test_feat_1step["temperature"].to_numpy(),
            test_feat_1step["capacity"].to_numpy(),
            fold_pp_flags,
        )

        collected["persistence"][1].append((y_test_1, np.clip(test_feat_1step["lag_1"].to_numpy(dtype=np.float64), MIN_DEMAND, MAX_DEMAND)))
        collected["same_slot_last_week"][1].append((y_test_1, np.clip(test_feat_1step["lag_7d"].to_numpy(dtype=np.float64), MIN_DEMAND, MAX_DEMAND)))
        collected["js_heuristic"][1].append((y_test_1, js_heuristic_predict_batch(test_feat_1step)))
        for name in ALL_EXPERT_NAMES:
            collected[name][1].append((y_test_1, exp_preds_1[name]))
        collected["blend"][1].append((y_test_1, blend_1))

        # --- Evaluate recursive rollout for h in (4, 12, 24, 48, 96) ---
        long_horizons = tuple(h for h in EVAL_HORIZONS if h > 1)
        test_slots = sorted(test_raw["slot_idx"].unique().tolist())
        max_h = max(long_horizons)
        origin_slots = [s for s in test_slots[::rollout_stride] if s + max_h <= test_slots[-1]]

        # 1. Persistence (constant last observed value at origin_slot)
        demand_lookup = dict(
            zip(
                zip(outer_ctx["geohash"].astype(str), outer_ctx["slot_idx"].astype(int)),
                outer_ctx["demand"].astype(float),
            )
        )
        test_lookup = dict(
            zip(
                zip(test_raw["geohash"].astype(str), test_raw["slot_idx"].astype(int)),
                test_raw["demand"].astype(float),
            )
        )
        geohashes = sorted(test_raw["geohash"].unique().tolist())
        for h in long_horizons:
            yt_pers, yp_pers = [], []
            yt_7d, yp_7d = [], []
            for orig in origin_slots:
                t_slot = orig + h
                for gh in geohashes:
                    y_act = test_lookup.get((gh, t_slot))
                    if y_act is None:
                        continue
                    yt_pers.append(y_act)
                    yp_pers.append(demand_lookup.get((gh, orig), outer_profile.global_mean))
                    yt_7d.append(y_act)
                    yp_7d.append(demand_lookup.get((gh, t_slot - 672), outer_profile.global_mean))
            collected["persistence"][h].append((np.array(yt_pers), np.clip(yp_pers, MIN_DEMAND, MAX_DEMAND)))
            collected["same_slot_last_week"][h].append((np.array(yt_7d), np.clip(yp_7d, MIN_DEMAND, MAX_DEMAND)))

        # 2. JS heuristic rollout
        js_roll = rollout_model_predictions(
            test_df=test_raw,
            context_df=outer_ctx,
            slot_profile_store=outer_profile,
            origin_slots=origin_slots,
            horizons=long_horizons,
            predict_fn=js_heuristic_predict_batch,
            use_dow_features=use_dow,
        )
        for h in long_horizons:
            collected["js_heuristic"][h].append(js_roll[h])

        # 3. Oracle (non-autoregressive on lag_1..4 -> single batch over target slots)
        for h in long_horizons:
            target_slots = {orig + h for orig in origin_slots}
            sub_feat = test_feat_1step[test_feat_1step["slot_idx"].isin(target_slots)]
            collected["oracle"][h].append(
                (sub_feat["demand"].to_numpy(dtype=np.float64), experts["oracle"].predict(sub_feat))
            )

        # 4. Individual autoregressive experts (signal, spatial, shock)
        for name in ("signal", "spatial", "shock"):
            exp_roll = rollout_model_predictions(
                test_df=test_raw,
                context_df=outer_ctx,
                slot_profile_store=outer_profile,
                origin_slots=origin_slots,
                horizons=long_horizons,
                predict_fn=experts[name].predict,
                use_dow_features=use_dow,
            )
            for h in long_horizons:
                collected[name][h].append(exp_roll[h])

        # 5. Blend rollout (collect individual expert outputs along blend trajectory for ablation)
        traj_expert_store: dict[int, tuple[np.ndarray, dict[str, np.ndarray]]] = {
            1: (y_test_1, exp_preds_1)
        }

        def blend_predict_fn(step_df: pd.DataFrame) -> np.ndarray:
            ep = {n: experts[n].predict(step_df) for n in ALL_EXPERT_NAMES}
            combined = combine_predictions(ep, fold_weights)
            out = apply_post_processors(
                combined,
                step_df["zone_tier"].to_numpy(),
                step_df["weather_norm"].to_numpy(),
                step_df["temperature"].to_numpy(),
                step_df["capacity"].to_numpy(),
                fold_pp_flags,
            )
            step_df.attrs["_last_ep"] = ep
            return out

        # Capture step-level expert preds cleanly during blend rollout
        max_h = max(long_horizons)
        row_by_key = {
            (str(gh), int(s)): i
            for i, (gh, s) in enumerate(zip(test_raw["geohash"], test_raw["slot_idx"]))
        }
        traj_meta = []
        lag_buf = []
        for orig in origin_slots:
            for gh in geohashes:
                if (gh, orig + max_h) not in row_by_key:
                    continue
                traj_meta.append((gh, orig))
                lag_buf.append([demand_lookup.get((gh, orig - k), outer_profile.global_mean) for k in (0, 1, 2, 3)])
        lag_arr = np.array(lag_buf, dtype=np.float64)

        for step in range(1, max_h + 1):
            row_indices = [row_by_key[(gh, orig + step)] for gh, orig in traj_meta]
            step_df = test_raw.iloc[row_indices].copy().reset_index(drop=True)
            step_df["hour_sin"] = np.sin(2.0 * np.pi * step_df["hour"] / 24.0)
            step_df["hour_cos"] = np.cos(2.0 * np.pi * step_df["hour"] / 24.0)
            step_df["minute_sin"] = np.sin(2.0 * np.pi * step_df["minute_of_day"] / 1440.0)
            step_df["minute_cos"] = np.cos(2.0 * np.pi * step_df["minute_of_day"] / 1440.0)
            if use_dow:
                step_df["dow_sin"] = np.sin(2.0 * np.pi * step_df["dow"] / 7.0)
                step_df["dow_cos"] = np.cos(2.0 * np.pi * step_df["dow"] / 7.0)
                step_df["is_weekend"] = (step_df["dow"] >= 5).astype(np.float32)
            else:
                step_df["dow_sin"] = 0.0
                step_df["dow_cos"] = 0.0
                step_df["is_weekend"] = 0.0
            step_df["slot_profile"] = outer_profile.lookup_series(
                step_df["geohash"], step_df["dow"], step_df["is_weekend"], step_df["slot_of_day"]
            )
            step_df["lag_1"] = lag_arr[:, 0]
            step_df["lag_2"] = lag_arr[:, 1]
            step_df["lag_3"] = lag_arr[:, 2]
            step_df["lag_4"] = lag_arr[:, 3]
            profiles = step_df["slot_profile"].to_numpy(dtype=np.float64)
            l24 = np.array([demand_lookup.get((gh, orig + step - 96), prof) for (gh, orig), prof in zip(traj_meta, profiles)])
            l7d = np.array([demand_lookup.get((gh, orig + step - 672), prof) for (gh, orig), prof in zip(traj_meta, profiles)])
            step_df["lag_24h"] = l24
            step_df["lag_7d"] = l7d
            step_df["is_imputed"] = 0.0
            step_df["demand_velocity"] = step_df["lag_1"] - step_df["lag_2"]
            step_df["demand_accel"] = step_df["demand_velocity"] - (step_df["lag_2"] - step_df["lag_3"])
            step_df["rolling_mean_4"] = (step_df["lag_1"] + step_df["lag_2"] + step_df["lag_3"] + step_df["lag_4"]) / 4.0

            ep = {n: experts[n].predict(step_df) for n in ALL_EXPERT_NAMES}
            preds = apply_post_processors(
                combine_predictions(ep, fold_weights),
                step_df["zone_tier"].to_numpy(),
                step_df["weather_norm"].to_numpy(),
                step_df["temperature"].to_numpy(),
                step_df["capacity"].to_numpy(),
                fold_pp_flags,
            )
            if step in long_horizons:
                y_true_s = step_df["demand"].to_numpy(dtype=np.float64)
                collected["blend"][step].append((y_true_s, preds))
                traj_expert_store[step] = (y_true_s, ep)
            lag_arr = np.column_stack([preds, lag_arr[:, 0], lag_arr[:, 1], lag_arr[:, 2]])

        ablation_trajectories.append({
            "test_week": test_week,
            "inner_val_preds": inner_val_preds,
            "y_inner_val": y_inner_val,
            "traj_expert_store": traj_expert_store,
        })

        fold_summary = {
            "fold": idx - min_prior_weeks + 1,
            "train_weeks": train_weeks,
            "test_week": test_week,
            "learned_weights": fold_weights,
            "post_processors": fold_pp_flags,
            "h1_blend": compute_metrics(*collected["blend"][1][-1]),
            "h1_persistence": compute_metrics(*collected["persistence"][1][-1]),
            "h1_lag7d": compute_metrics(*collected["same_slot_last_week"][1][-1]),
            "h1_js_heuristic": compute_metrics(*collected["js_heuristic"][1][-1]),
        }
        fold_records.append(fold_summary)
        print(
            f"  h=1 RMSE: blend={fold_summary['h1_blend']['rmse']:.4f} | "
            f"js={fold_summary['h1_js_heuristic']['rmse']:.4f} | "
            f"pers={fold_summary['h1_persistence']['rmse']:.4f} | "
            f"lag7d={fold_summary['h1_lag7d']['rmse']:.4f}"
        )

    # Aggregate mean ± std across folds per model & horizon
    per_horizon: dict[str, dict[str, dict[str, float]]] = {}
    for h in EVAL_HORIZONS:
        h_key = str(h)
        per_horizon[h_key] = {}
        for m in all_models:
            fold_metrics = [compute_metrics(yt, yp) for yt, yp in collected[m][h]]
            per_horizon[h_key][m] = {
                "r2_mean": round(float(np.mean([fm["r2"] for fm in fold_metrics])), 6),
                "r2_std": round(float(np.std([fm["r2"] for fm in fold_metrics])), 6),
                "rmse_mean": round(float(np.mean([fm["rmse"] for fm in fold_metrics])), 6),
                "rmse_std": round(float(np.std([fm["rmse"] for fm in fold_metrics])), 6),
                "mae_mean": round(float(np.mean([fm["mae"] for fm in fold_metrics])), 6),
                "mae_std": round(float(np.std([fm["mae"] for fm in fold_metrics])), 6),
            }

    # Overall summary across all evaluated horizons
    overall: dict[str, dict[str, float]] = {}
    for m in all_models:
        all_yt = np.concatenate([yt for h in EVAL_HORIZONS for yt, _ in collected[m][h]])
        all_yp = np.concatenate([yp for h in EVAL_HORIZONS for _, yp in collected[m][h]])
        met = compute_metrics(all_yt, all_yp)
        overall[m] = {k: round(v, 6) for k, v in met.items()}

    # Leave-one-expert-out ablation (refit convex weights without each expert on inner_val)
    def eval_subset(subset: list[str]) -> dict[str, Any]:
        per_h_rmse = []
        var_yt_all, var_yp_all = [], []
        var_h1_rmse, var_h96_rmse = [], []
        for fold_t in ablation_trajectories:
            w_sub = fit_blend_weights(fold_t["inner_val_preds"], fold_t["y_inner_val"], subset)
            for h in EVAL_HORIZONS:
                yt_h, ep_h = fold_t["traj_expert_store"][h]
                yp_h = combine_predictions(ep_h, w_sub)
                var_yt_all.append(yt_h)
                var_yp_all.append(yp_h)
                m_h = compute_metrics(yt_h, yp_h)
                per_h_rmse.append((h, m_h["rmse"]))
                if h == 1:
                    var_h1_rmse.append(m_h["rmse"])
                if h == 96:
                    var_h96_rmse.append(m_h["rmse"])
        m_all = compute_metrics(np.concatenate(var_yt_all), np.concatenate(var_yp_all))
        mean_h_rmse = float(np.mean([
            np.mean([r for hh, r in per_h_rmse if hh == h]) for h in EVAL_HORIZONS
        ]))
        return {
            "experts": subset,
            "overall_r2": round(m_all["r2"], 6),
            "overall_rmse": round(m_all["rmse"], 6),
            "overall_mae": round(m_all["mae"], 6),
            "mean_horizon_rmse": round(mean_h_rmse, 6),
            "h1_rmse_mean": round(float(np.mean(var_h1_rmse)), 6),
            "h96_rmse_mean": round(float(np.mean(var_h96_rmse)), 6),
        }

    ablation: dict[str, dict[str, Any]] = {"full_blend": eval_subset(list(ALL_EXPERT_NAMES))}
    for ex in ALL_EXPERT_NAMES:
        ablation[f"drop_{ex}"] = eval_subset([e for e in ALL_EXPERT_NAMES if e != ex])

    # Greedy backward elimination: only drop an expert if removing it improves or preserves mean_horizon_rmse
    active_experts = list(ALL_EXPERT_NAMES)
    dropped_experts: list[str] = []
    cur_score = ablation["full_blend"]["mean_horizon_rmse"]
    while len(active_experts) > 1:
        best_candidate = None
        best_score = cur_score
        for ex in active_experts:
            trial = [e for e in active_experts if e != ex]
            res_t = eval_subset(trial)
            if res_t["mean_horizon_rmse"] <= best_score:
                best_score = res_t["mean_horizon_rmse"]
                best_candidate = ex
        if best_candidate is None:
            break
        active_experts.remove(best_candidate)
        dropped_experts.append(best_candidate)
        cur_score = best_score

    return {
        "status": "completed",
        "num_folds": len(fold_records),
        "horizons": list(EVAL_HORIZONS),
        "folds": fold_records,
        "per_horizon": per_horizon,
        "overall": overall,
        "ablation": ablation,
        "active_experts": active_experts,
        "dropped_experts": dropped_experts,
    }


def format_metrics_table(eval_result: dict[str, Any]) -> str:
    """Render a readable per-horizon and overall summary table."""
    if eval_result.get("status") != "completed":
        return f"Evaluation skipped: {eval_result.get('reason')}"

    lines = []
    lines.append(f"Forward-Chaining Folds: {eval_result['num_folds']} | Active Experts: {eval_result['active_experts']}")
    lines.append("-" * 105)
    header = f"{'Horizon':<8} {'Model':<21} {'R2 (mean±std)':<20} {'RMSE (mean±std)':<20} {'MAE (mean±std)':<20}"
    lines.append(header)
    lines.append("-" * 105)

    models_order = ["persistence", "same_slot_last_week", "js_heuristic", *ALL_EXPERT_NAMES, "blend"]
    for h in eval_result["horizons"]:
        h_data = eval_result["per_horizon"][str(h)]
        for m in models_order:
            s = h_data[m]
            r2_s = f"{s['r2_mean']:.4f}±{s['r2_std']:.4f}"
            rmse_s = f"{s['rmse_mean']:.4f}±{s['rmse_std']:.4f}"
            mae_s = f"{s['mae_mean']:.4f}±{s['mae_std']:.4f}"
            lines.append(f"h={h:<6} {m:<21} {r2_s:<20} {rmse_s:<20} {mae_s:<20}")
        lines.append("-" * 105)

    lines.append("\nAblation (Leave-One-Expert-Out across all folds & horizons):")
    lines.append(
        f"{'Variant':<16} {'R2':<10} {'Overall RMSE':<14} {'Mean-H RMSE':<13} "
        f"{'Overall MAE':<13} {'h=1 RMSE':<11} {'h=96 RMSE':<11}"
    )
    for var_name, row in eval_result["ablation"].items():
        lines.append(
            f"{var_name:<16} {row['overall_r2']:<10.5f} {row['overall_rmse']:<14.5f} "
            f"{row['mean_horizon_rmse']:<13.5f} {row['overall_mae']:<13.5f} "
            f"{row['h1_rmse_mean']:<11.5f} {row['h96_rmse_mean']:<11.5f}"
        )
    if eval_result["dropped_experts"]:
        lines.append(f"Dropped non-contributing experts: {eval_result['dropped_experts']}")
    else:
        lines.append("All 4 experts contributed to held-out accuracy; none dropped.")
    return "\n".join(lines)
