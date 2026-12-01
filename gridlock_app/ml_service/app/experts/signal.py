"""Signal Expert: Neural spatio-temporal embedding + LightGBM + CatBoost."""

from __future__ import annotations

from app.experts.neural import BaseNeuralGBDTExpert, NeuralEmbeddingExtractor


class SignalExpert(BaseNeuralGBDTExpert):
    """Captures cyclical throughput and short-term momentum via neural embeddings + GBDT."""

    name = "signal"

    def __init__(self, seed: int = 42):
        super().__init__(
            embedder=NeuralEmbeddingExtractor(
                fourier_dim=32,
                spatial_dim=16,
                temporal_dim=16,
                epochs=6,
                lr=1.5e-3,
                jitter_lag1=False,
                seed=seed,
            ),
            lgb_params=dict(
                n_estimators=400,
                learning_rate=0.04,
                num_leaves=63,
                subsample=0.9,
                colsample_bytree=0.9,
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
