"""Spatial Expert: High-res Fourier coordinate embeddings + Huber GBDT."""

from __future__ import annotations

from app.experts.neural import BaseNeuralGBDTExpert, NeuralEmbeddingExtractor


class SpatialExpert(BaseNeuralGBDTExpert):
    """High-resolution Fourier spatial mapper + GBDT (ablation checks value on 21 zones)."""

    name = "spatial"

    def __init__(self, seed: int = 42):
        super().__init__(
            embedder=NeuralEmbeddingExtractor(
                fourier_dim=64,
                spatial_dim=32,
                temporal_dim=16,
                epochs=6,
                lr=2e-3,
                seed=seed + 1,
            ),
            lgb_params=dict(
                objective="huber",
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
                allow_writing_files=False,
                thread_count=1,
                random_seed=seed,
            ),
        )
