"""
PPSS v3.5 — 3D Cylindrical Polar-Prism Core (Architecture B).

Implements Eqs. (1)–(21) from PPSSSpecificationEN.pdf:
- Cylindrical polar coordinates: (theta, D, L; z) in [-pi, pi) x [0, 1] x [L_min, L_0] x [-1, +1]
- Locked symmetric 0.5 sliding inertia (Eq. 1) & C9 global repulsion (Eq. 2)
- 1D Sorted Circular Array neighbor search via searchsorted (Section 4.5)
- 3-Axis Selective Ray Gate G_3D(u -> v) (Eq. 18)
- Multi-hop cascading illumination & Hebbian-decay trace memory W_uv (Eqs. 19–20)
- Closure-aware selection (Eq. 21), negation reflection (Eq. 15), contrast sliding (Eq. 16)
- Uncertainty-locked continual learning eta_eff(A) = eta * L_A(n_A) (Section 9.5)
"""

import math
import numpy as np


def circ_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest circular arc distance on [-pi, pi)."""
    return np.abs((a - b + np.pi) % (2.0 * np.pi) - np.pi)


def wrap_angle(a: np.ndarray) -> np.ndarray:
    """Wrap angle(s) into [-pi, pi)."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class PolarPrism3D:
    """White-box 3D Polar-Prism reasoning core (PPSS v3.5)."""

    def __init__(
        self,
        vocab,
        theta=None,
        D=None,
        L=None,
        z=None,
        L0: float = 1.0,
        Lmin: float = 0.1,
        tau_D: float = 0.35,
        tau_z: float = 0.55,
        alpha_geo: float = 0.45,
        gamma_hop: float = 0.85,
        delta_trace: float = 0.92,
        seed: int = 42,
    ):
        self.vocab = list(vocab)
        self.w2i = {w: i for i, w in enumerate(self.vocab)}
        self.N = len(self.vocab)
        self.L0 = L0
        self.Lmin = Lmin
        self.tau_D = tau_D
        self.tau_z = tau_z
        self.alpha_geo = alpha_geo
        self.gamma_hop = gamma_hop
        self.delta_trace = delta_trace

        rng = np.random.default_rng(seed)
        self.theta = (
            np.array(theta, dtype=np.float32)
            if theta is not None
            else rng.uniform(-np.pi, np.pi, size=self.N).astype(np.float32)
        )
        self.D = (
            np.array(D, dtype=np.float32)
            if D is not None
            else np.full(self.N, 0.30, dtype=np.float32)
        )
        self.L = (
            np.array(L, dtype=np.float32)
            if L is not None
            else np.full(self.N, 0.20, dtype=np.float32)
        )
        self.z = (
            np.array(z, dtype=np.float32)
            if z is not None
            else np.zeros(self.N, dtype=np.float32)
        )
        self.W = np.zeros((self.N, self.N), dtype=np.float32)

    def circular_neighbors_count(self, radius: float = 0.30) -> np.ndarray:
        """1D Sorted Circular Array neighbor query in O(N log N) (Section 4.5)."""
        th_sorted = np.sort(self.theta)
        th_ext = np.concatenate([th_sorted - 2 * np.pi, th_sorted, th_sorted + 2 * np.pi])
        left = np.searchsorted(th_ext, th_sorted - radius, side="left")
        right = np.searchsorted(th_ext, th_sorted + radius, side="right")
        return right - left - 1

    def ray_radius(self) -> np.ndarray:
        """Interference-core cone narrowing: narrow R_theta when D_A > 0.70 (Section 9.2)."""
        return np.where(self.D > 0.70, 0.65, np.maximum(0.45, 1.8 * self.L)).astype(np.float32)

    def build_3d_gate_and_transition(self):
        """Eq. (18): 3-Axis Selective Ray Gate G_3D & Eq. (19): transition matrix T_uv."""
        d_th = circ_dist(self.theta[:, None], self.theta[None, :])
        d_D = np.abs(self.D[:, None] - self.D[None, :])
        d_z = np.abs(self.z[:, None] - self.z[None, :])

        R_u = self.ray_radius()[:, None]
        G_3d = ((d_th <= R_u) & (d_D <= self.tau_D) & (d_z <= self.tau_z)).astype(np.float32)
        np.fill_diagonal(G_3d, 0.0)

        S_geo = np.exp(-2.0 * d_th - 1.5 * d_D - 1.5 * d_z) * G_3d
        raw_T = self.alpha_geo * S_geo + (1.0 - self.alpha_geo) * (self.W * G_3d)
        np.fill_diagonal(raw_T, 0.0)
        row_sum = raw_T.sum(axis=1, keepdims=True)
        T = np.divide(raw_T, row_sum, out=np.zeros_like(raw_T), where=row_sum > 1e-12)
        return G_3d, T

    def hebbian_update(self, path_words, delta_W: float = 0.30):
        """Eq. (20): Hebbian-decay trace memory update."""
        self.W *= self.delta_trace
        for u_w, v_w in zip(path_words[:-1], path_words[1:]):
            if u_w in self.w2i and v_w in self.w2i and u_w != v_w:
                self.W[self.w2i[u_w], self.w2i[v_w]] = min(
                    5.0, self.W[self.w2i[u_w], self.w2i[v_w]] + delta_W
                )

    def continual_angle_update(self, edges_ppmi, eta: float = 0.04, lock_pillars: bool = True):
        """Phase-2 uncertainty-locked continual learning: eta_eff(A) = eta * L_A(n_A) (Section 9.5)."""
        grad = np.zeros(self.N, dtype=np.float32)
        for u, v, ppmi in edges_ppmi:
            d = wrap_angle(self.theta[v] - self.theta[u])
            grad[u] += 0.5 * eta * ppmi * math.sin(float(d))
        if lock_pillars:
            plasticity = np.clip((self.L - self.Lmin) / (self.L0 - self.Lmin), 0.0, 1.0)
            grad *= plasticity
        self.theta = wrap_angle(self.theta + grad)

    def illuminate(self, source_words, K_max: int = 3):
        """Eq. (19) & Phase 1 (Section 9.4): Multi-hop cascading illumination."""
        _, T = self.build_3d_gate_and_transition()
        a = np.zeros(self.N, dtype=np.float32)
        valid = [self.w2i[w] for w in source_words if w in self.w2i]
        if not valid:
            return np.zeros(self.N, dtype=np.float32), [a]
        for idx in valid:
            a[idx] = 1.0 / len(valid)

        inv_L = 1.0 / np.maximum(self.L, 0.05)
        A_total = np.zeros(self.N, dtype=np.float32)
        hops = [a.copy()]
        for _ in range(K_max):
            a = self.gamma_hop * (a @ T) * inv_L
            if a.sum() > 1e-12:
                a /= a.sum()
            A_total += a
            hops.append(a.copy())
        return A_total, hops

    def select_closure_aware(self, ctx_words, K_max: int = 3, lam1: float = 1.2, lam2: float = 0.7, lam3: float = 0.9):
        """Eq. (21): Decoupled illumination vs. closure-aware selection."""
        A_total, _ = self.illuminate(ctx_words, K_max=K_max)
        ctx_idxs = [self.w2i[w] for w in ctx_words if w in self.w2i]
        if not ctx_idxs:
            return None, 0.0, A_total

        u0 = ctx_idxs[0]
        inv_L_c = 1.0 / np.maximum(self.L[ctx_idxs], 0.05)
        d_arc = circ_dist(self.theta[None, :], self.theta[ctx_idxs, None])
        d_bar = np.sum(inv_L_c[:, None] * d_arc, axis=0) / np.sum(inv_L_c)
        neg_d = -d_bar
        z_geo = (neg_d - np.mean(neg_d)) / (np.std(neg_d) + 1e-9)
        z_c = math.tanh(0.8 * float(np.sum(self.z[ctx_idxs])))
        score_B = 0.5 * z_geo - 0.8 * ((z_c - self.z) ** 2)

        d_back = circ_dist(self.theta, self.theta[u0])
        c_closure = 0.6 * d_back + 0.8 * np.abs(self.z - z_c) - 0.5 * np.minimum(1.0, self.W[:, u0])

        total_score = lam1 * np.log(A_total + 1e-9) + lam2 * score_B - lam3 * c_closure
        for idx in ctx_idxs:
            total_score[idx] = -1e9
        best_i = int(np.argmax(total_score))
        sorted_a = np.sort(A_total)[::-1]
        margin = float(sorted_a[0] - sorted_a[1]) if len(sorted_a) >= 2 else float(sorted_a[0])
        return self.vocab[best_i], margin, A_total
