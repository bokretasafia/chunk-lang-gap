"""Exact inner-product index over normalised embeddings (FAISS when available)."""
from __future__ import annotations

import numpy as np


class FlatIndex:
    def __init__(self, dim: int, use_faiss: bool | None = None):
        self.dim = dim
        self.mat: np.ndarray | None = None
        self._faiss = None
        if use_faiss is None:
            use_faiss = True
        if use_faiss:
            try:
                import faiss
                self._faiss = faiss.IndexFlatIP(dim)
            except Exception:
                self._faiss = None

    def build(self, mat: np.ndarray) -> None:
        assert mat.ndim == 2 and mat.shape[1] == self.dim, mat.shape
        self.mat = np.ascontiguousarray(mat, dtype=np.float32)
        if self._faiss is not None:
            self._faiss.add(self.mat)

    def search(self, q: np.ndarray, k: int):
        assert self.mat is not None
        q = np.ascontiguousarray(q, dtype=np.float32)
        k = min(k, self.mat.shape[0])
        if self._faiss is not None:
            scores, idx = self._faiss.search(q, k)
            return scores, idx
        scores = q @ self.mat.T
        if k < scores.shape[1]:
            idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        else:
            idx = np.tile(np.arange(scores.shape[1]), (len(q), 1))
        rows = np.arange(len(q))[:, None]
        picked = scores[rows, idx]
        order = np.argsort(-picked, axis=1)
        return np.take_along_axis(picked, order, 1), np.take_along_axis(idx, order, 1)
