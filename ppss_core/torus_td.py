"""
Coupled d-Torus Extension of Polar-Prism Semantic Space (PPSS T^d).

Relieves the 1D circle (S^1) topological bottleneck when K >= 5 topics compete
for perimeter space by lifting the base manifold to a coupled d-torus
T^d = (S^1)^d (default d = 2, i.e., T^2).

Key mechanism — cross-axis proximity modulation on C9 repulsion:
    w_other(m; A, B) = prod_{k != m} 0.5 * (1 + cos(theta_k(B) - theta_k(A)))

Without this coupling, independent C9 axes collapse to the same dominant 1D
spectral mode. With cross-axis proximity modulation, two negatively correlated
words only repel strongly along axis m when they are still close along the
other axes k != m, forcing orthogonal topical separation across the torus.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .prism_3d import kmeans_nd, wrap_angle


class PolarPrismTorus:
    """Unsupervised coupled d-torus (T^d) PPSS geometry with C9 repulsion."""

    def __init__(self, vocab: List[str], dim: int = 2, seed: int = 0) -> None:
        if dim < 1:
            raise ValueError("dim must be >= 1")
        self.vocab = list(vocab)
        self.w2i: Dict[str, int] = {w: i for i, w in enumerate(self.vocab)}
        self.N = len(self.vocab)
        self.dim = int(dim)
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        self.thetas = rng.uniform(-np.pi, np.pi, size=(self.dim, self.N)).astype(
            np.float64
        )

    def train_c9_torus(
        self,
        ppmi: np.ndarray,
        z_cooc: np.ndarray,
        eta: float = 1.0,
        beta: float = 2.5,
        epochs: int = 50,
    ) -> np.ndarray:
        """Run coupled C9 attraction-repulsion dynamics on T^d."""
        N = self.N
        z_neg = np.where(z_cooc < 0.0, np.clip(z_cooc, -5.0, 0.0), 0.0)
        np.fill_diagonal(z_neg, 0.0)

        pos_scale = max(1.0, float(np.mean(np.sum(ppmi > 0, axis=1))))
        neg_scale = max(1.0, float(np.mean(np.sum(z_neg < 0, axis=1))))

        M_att = (0.5 * eta / pos_scale) * ppmi
        M_rep = (beta / neg_scale) * z_neg
        np.fill_diagonal(M_att, 0.0)
        np.fill_diagonal(M_rep, 0.0)

        for _ in range(epochs):
            sin_d = []
            prox_d = []
            for m in range(self.dim):
                dm = self.thetas[m][None, :] - self.thetas[m][:, None]
                sin_d.append(np.sin(dm))
                prox_d.append(0.5 * (1.0 + np.cos(dm)))

            for m in range(self.dim):
                other_prox = np.ones((N, N), dtype=np.float64)
                for k in range(self.dim):
                    if k != m:
                        other_prox *= prox_d[k]
                gm = np.sum(M_att * sin_d[m] + M_rep * other_prox * sin_d[m], axis=1)
                self.thetas[m] = wrap_angle(self.thetas[m] + gm)

        return self.thetas

    def embed_document(self, tokens: List[str]) -> Optional[np.ndarray]:
        """Project a tokenized document onto (cos, sin) per torus axis."""
        idxs = [self.w2i[w] for w in tokens if w in self.w2i]
        if not idxs:
            return None
        vec: List[float] = []
        for m in range(self.dim):
            am = math.atan2(
                float(np.mean(np.sin(self.thetas[m, idxs]))),
                float(np.mean(np.cos(self.thetas[m, idxs]))),
            )
            vec.extend([math.cos(am), math.sin(am)])
        return np.asarray(vec, dtype=np.float64)

    def cluster_documents(
        self,
        docs_tokens: List[List[str]],
        K: int,
        seed: int = 0,
    ) -> Tuple[np.ndarray, List[int]]:
        """Return K-means cluster assignments and valid document indices."""
        vecs: List[np.ndarray] = []
        valid_indices: List[int] = []
        for idx, toks in enumerate(docs_tokens):
            v = self.embed_document(toks)
            if v is not None:
                vecs.append(v)
                valid_indices.append(idx)
        pred = kmeans_nd(np.asarray(vecs, dtype=np.float64), K=K, seed=seed)
        return pred, valid_indices
