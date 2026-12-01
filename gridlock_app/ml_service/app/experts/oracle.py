"""Oracle Expert: Seasonal historical memory anchor (lag_7d, lag_24h, slot_profile).

Intentionally omits short-term lags (lag_1..lag_4) so it serves as an
anti-drift anchor during multi-horizon recursive rollouts.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from app.features import MAX_DEMAND, MIN_DEMAND, ORACLE_FEATURE_COLUMNS


class OracleExpert:
    """Seasonal memory expert anchored on lag_7d, lag_24h, and slot_profile."""

    name = "oracle"

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.lgb_model = lgb.LGBMRegressor(
            n_estimators=400,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.9,
            colsample_bytree=0.9,
            verbose=-1,
            n_jobs=1,
            random_state=seed,
        )

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "OracleExpert":
        X = df[list(ORACLE_FEATURE_COLUMNS)].astype(np.float32)
        self.lgb_model.fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[list(ORACLE_FEATURE_COLUMNS)].astype(np.float32)
        preds = self.lgb_model.predict(X)
        return np.clip(preds, MIN_DEMAND, MAX_DEMAND)
