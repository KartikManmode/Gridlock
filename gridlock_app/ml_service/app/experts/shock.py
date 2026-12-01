"""Shock Expert (Day-Ahead): Huber loss + high-demand sample weighting (no lag-1 jitter)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.experts.neural import BaseNeuralGBDTExpert, NeuralEmbeddingExtractor


class ShockExpert(BaseNeuralGBDTExpert):
    """Prioritizes peak congestion demand (> 0.70) and strong week-over-week shifts."""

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
                allow_writing_files=False,
                thread_count=1,
                random_seed=seed,
            ),
        )

    def _sample_weights(self, df: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        weights = np.ones(len(df), dtype=np.float64)
        weights[y > 0.70] *= self.shock_weight
        lag7d = df["lag_7d"].to_numpy(dtype=np.float64)
        weights[np.abs(y - lag7d) > 0.15] *= self.shock_weight
        return weights
