"""Shock Expert: Huber loss + asymmetric high-demand weights + lag-1 jitter."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.experts.neural import BaseNeuralGBDTExpert, NeuralEmbeddingExtractor


class ShockExpert(BaseNeuralGBDTExpert):
    """Anomaly-aware model prioritizing peak surges and sudden shifts."""

    name = "shock"

    def __init__(self, seed: int = 42, shock_weight: float = 2.0):
        self.shock_weight = shock_weight
        super().__init__(
            embedder=NeuralEmbeddingExtractor(
                fourier_dim=32,
                spatial_dim=16,
                temporal_dim=16,
                epochs=8,
                lr=1.5e-3,
                jitter_lag1=True,
                seed=seed + 2,
            ),
            lgb_params=dict(
                objective="huber",
                n_estimators=400,
                learning_rate=0.04,
                num_leaves=63,
                verbose=-1,
                n_jobs=1,
                random_state=seed,
            ),
            cat_params=dict(
                iterations=400,
                learning_rate=0.04,
                depth=6,
                verbose=False,
                thread_count=1,
                random_seed=seed,
            ),
        )

    def _sample_weights(self, df: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        weights = np.ones(len(df), dtype=np.float64)
        weights[y > 0.70] *= self.shock_weight
        lag1 = df["lag_1"].to_numpy(dtype=np.float64)
        weights[np.abs(y - lag1) > 0.20] *= self.shock_weight
        return weights
