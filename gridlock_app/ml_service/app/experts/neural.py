"""Shared PyTorch day-ahead spatio-temporal neural embedding module and GBDT base."""

from __future__ import annotations

import math
import random

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from app.features import (
    FEATURE_COLUMNS,
    MAX_DEMAND,
    MIN_DEMAND,
    NEURAL_CONTEXT_COLUMNS,
    build_feature_matrix,
    extract_neural_context_array,
)


def seed_torch_and_numpy(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class FourierFeatures(nn.Module):
    """Maps scaled (lat, lon) coordinates to multi-scale sinusoidal Fourier features."""

    def __init__(self, in_features: int = 2, out_features: int = 32, scale: float = 10.0):
        super().__init__()
        self.B = nn.Parameter(
            torch.randn(in_features, out_features // 2) * scale,
            requires_grad=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_proj = (2.0 * math.pi * x) @ self.B
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


class DayAheadNeuralNet(nn.Module):
    """Fourier-Spatial + Day-Ahead Context MLP embedding extractor."""

    def __init__(
        self,
        fourier_dim: int = 32,
        spatial_dim: int = 16,
        temporal_dim: int = 16,
        context_features: int = len(NEURAL_CONTEXT_COLUMNS),
    ):
        super().__init__()
        self.fourier_dim = fourier_dim
        self.spatial_dim = spatial_dim
        self.temporal_dim = temporal_dim

        self.spatial = nn.Sequential(
            FourierFeatures(in_features=2, out_features=fourier_dim),
            nn.Linear(fourier_dim, spatial_dim * 2),
            nn.GELU(),
            nn.Linear(spatial_dim * 2, spatial_dim),
        )
        self.temporal = nn.Sequential(
            nn.Linear(context_features, temporal_dim * 2),
            nn.GELU(),
            nn.Linear(temporal_dim * 2, temporal_dim),
        )
        self.head = nn.Sequential(
            nn.Linear(spatial_dim + temporal_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(
        self, coords: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_emb = self.spatial(coords)
        t_emb = self.temporal(context)
        combined = torch.cat([s_emb, t_emb], dim=-1)
        pred = self.head(combined)
        return combined, pred


class NeuralEmbeddingExtractor:
    """Trains DayAheadNeuralNet on CPU and extracts deterministic embeddings."""

    def __init__(
        self,
        fourier_dim: int = 32,
        spatial_dim: int = 16,
        temporal_dim: int = 16,
        epochs: int = 6,
        lr: float = 1.5e-3,
        batch_size: int = 512,
        seed: int = 42,
    ):
        self.fourier_dim = fourier_dim
        self.spatial_dim = spatial_dim
        self.temporal_dim = temporal_dim
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.seed = seed
        self.coord_scaler = StandardScaler()
        self.net: DayAheadNeuralNet | None = None

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "NeuralEmbeddingExtractor":
        seed_torch_and_numpy(self.seed)
        coords = self.coord_scaler.fit_transform(
            df[["lat", "lon"]].to_numpy(dtype=np.float64)
        ).astype(np.float32)
        ctx = extract_neural_context_array(df)

        coords_t = torch.from_numpy(coords)
        ctx_t = torch.from_numpy(ctx)
        targets_t = torch.from_numpy(y.astype(np.float32)[:, None])

        self.net = DayAheadNeuralNet(
            fourier_dim=self.fourier_dim,
            spatial_dim=self.spatial_dim,
            temporal_dim=self.temporal_dim,
        )
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        criterion = nn.MSELoss()

        rng = np.random.default_rng(self.seed)
        n = len(coords_t)
        indices = np.arange(n)

        self.net.train()
        for _ in range(self.epochs):
            rng.shuffle(indices)
            for start in range(0, n, self.batch_size):
                b_idx = indices[start : start + self.batch_size]
                optimizer.zero_grad()
                _, pred = self.net(coords_t[b_idx], ctx_t[b_idx])
                loss = criterion(pred, targets_t[b_idx])
                loss.backward()
                optimizer.step()

        self.net.eval()
        return self

    @torch.no_grad()
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("NeuralEmbeddingExtractor must be fitted before transform().")
        self.net.eval()
        coords = self.coord_scaler.transform(
            df[["lat", "lon"]].to_numpy(dtype=np.float64)
        ).astype(np.float32)
        ctx = extract_neural_context_array(df)

        coords_t = torch.from_numpy(coords)
        ctx_t = torch.from_numpy(ctx)

        embs = []
        for start in range(0, len(coords_t), 1024):
            emb, _ = self.net(coords_t[start : start + 1024], ctx_t[start : start + 1024])
            embs.append(emb.numpy())
        return (
            np.vstack(embs).astype(np.float32)
            if embs
            else np.empty((0, self.spatial_dim + self.temporal_dim), dtype=np.float32)
        )


class BaseNeuralGBDTExpert:
    """Shared base for day-ahead neural-embedding + LightGBM/CatBoost experts."""

    name: str = "base"

    def __init__(
        self,
        *,
        embedder: NeuralEmbeddingExtractor,
        lgb_params: dict,
        cat_params: dict,
    ):
        self.embedder = embedder
        self.lgb_model = lgb.LGBMRegressor(**lgb_params)
        self.cat_model = cb.CatBoostRegressor(**cat_params)

    def _sample_weights(self, df: pd.DataFrame, y: np.ndarray) -> np.ndarray | None:
        return None

    def _build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        emb = self.embedder.transform(df)
        X_tab = build_feature_matrix(df, FEATURE_COLUMNS)
        X = np.hstack([X_tab, emb])
        cols = list(FEATURE_COLUMNS) + [f"emb_{i}" for i in range(emb.shape[1])]
        return pd.DataFrame(X, columns=cols)

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "BaseNeuralGBDTExpert":
        self.embedder.fit(df, y)
        X = self._build_features(df)
        weights = self._sample_weights(df, y)
        if weights is not None:
            self.lgb_model.fit(X, y, sample_weight=weights)
            self.cat_model.fit(X, y, sample_weight=weights)
        else:
            self.lgb_model.fit(X, y)
            self.cat_model.fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = self._build_features(df)
        preds = 0.5 * (self.lgb_model.predict(X) + self.cat_model.predict(X))
        return np.clip(preds, MIN_DEMAND, MAX_DEMAND)
