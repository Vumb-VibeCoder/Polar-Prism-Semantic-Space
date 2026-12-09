"""
PPSS 3D Cylindrical Polar-Prism Core (Complete Theoretical Implementation).

Implements:
- C7 function-word filtering (df <= 5% of documents)
- Eq. (1): Locked symmetric 0.5 PPMI sliding attraction
- Eq. (2): C9 global co-occurrence z-score repulsion clipped to [-5, 0]
- Eq. (3): Intrinsic knowledge length L_A(n_A) & uniform density cap L_occ
- Eq. (4): Topic-entropy radial depth D_A = 1 - 1 / (1 + 3 H(A))
- Eq. (9): Zero-label polarity height z_A = Pi(A) via P90-clipped PPMI
- Eqs. (15)-(16): Local negation reflection (w=2) & contrast-clause sliding
- Section 4.5: 1D Sorted Circular Array neighbor search via searchsorted
- Section 9.5: Uncertainty-locked continual learning eta_eff = eta * L_A
- Eqs. (18)-(21): 3-Axis Selective Ray Gate, Hebbian trace, illumination & closure
"""

import math
from collections import Counter
import numpy as np


def circ_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest circular arc distance on [-pi, pi)."""
    return np.abs((a - b + np.pi) % (2.0 * np.pi) - np.pi)


def wrap_angle(a: np.ndarray) -> np.ndarray:
    """Wrap angle(s) into [-pi, pi)."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def kmeans_nd(X: np.ndarray, K: int = 4, n_init: int = 8, max_iter: int = 40, seed: int = 0) -> np.ndarray:
    """Pure-NumPy K-means clustering."""
    rng = np.random.default_rng(seed)
    N = X.shape[0]
    best_labels, best_inertia = None, float("inf")
    for _ in range(n_init):
        C = X[rng.choice(N, size=K, replace=False)].copy()
        for _ in range(max_iter):
            d2 = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
            labels = np.argmin(d2, axis=1)
            new_C = C.copy()
            for k in range(K):
                m = labels == k
                if m.any():
                    new_C[k] = X[m].mean(axis=0)
            if np.allclose(new_C, C, atol=1e-6):
                break
            C = new_C
        inertia = float(np.sum((X - C[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
    return best_labels


def circular_kmeans(theta: np.ndarray, K: int = 4, seed: int = 0) -> np.ndarray:
    """K-means on the unit circle (cos theta, sin theta)."""
    X = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    return kmeans_nd(X, K=K, seed=seed)


def build_ppmi_zcooc(docs_tokens, min_df: int = 5, max_df_frac: float = 0.05, max_vocab: int = 500):
    """
    Build document-level co-occurrence, PPMI, and C9 global co-occurrence z-score matrix
    after C7 function-word filtering (removing words with df > max_df_frac * N_docs).
    """
    N_docs = len(docs_tokens)
    df = Counter()
    for toks in docs_tokens:
        for w in set(toks):
            df[w] += 1
    max_df = int(max_df_frac * N_docs)
    cand = [(w, c) for w, c in df.items() if min_df <= c <= max_df]
    cand.sort(key=lambda x: -x[1])
    vocab = [w for w, _ in cand[:max_vocab]]
    w2i = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)

    cooc = np.zeros((V, V), dtype=np.float64)
    df_vec = np.zeros(V, dtype=np.float64)
    for toks in docs_tokens:
        idxs = [w2i[w] for w in set(toks) if w in w2i]
        for i in idxs:
            df_vec[i] += 1.0
        for i in range(len(idxs)):
            u = idxs[i]
            for j in range(i + 1, len(idxs)):
                v = idxs[j]
                cooc[u, v] += 1.0
                cooc[v, u] += 1.0

    E = np.outer(df_vec, df_vec) / max(float(N_docs), 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(np.where(cooc > 0, cooc / np.maximum(E, 1e-12), 1.0))
    ppmi = np.maximum(0.0, pmi)
    np.fill_diagonal(ppmi, 0.0)

    z_cooc = (cooc - E) / np.sqrt(np.maximum(E, 1e-9))
    np.fill_diagonal(z_cooc, 0.0)
    return vocab, w2i, df_vec, ppmi, z_cooc


class PolarPrism3D:
    """White-box 3D Polar-Prism distributional geometry core."""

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
            np.array(theta, dtype=np.float64)
            if theta is not None
            else rng.uniform(-np.pi, np.pi, size=self.N).astype(np.float64)
        )
        self.D = (
            np.array(D, dtype=np.float64)
            if D is not None
            else np.full(self.N, 0.30, dtype=np.float64)
        )
        self.L = (
            np.array(L, dtype=np.float64)
            if L is not None
            else np.full(self.N, 0.20, dtype=np.float64)
        )
        self.z = (
            np.array(z, dtype=np.float64)
            if z is not None
            else np.zeros(self.N, dtype=np.float64)
        )
        self.L_occ = self.L.copy()
        self.W = np.zeros((self.N, self.N), dtype=np.float64)

    def train_c9_angles(
        self,
        ppmi: np.ndarray,
        z_cooc: np.ndarray,
        eta: float = 1.0,
        beta: float = 2.0,
        epochs: int = 40,
        inertia_mode: str = "fixed_0.5",
    ) -> np.ndarray:
        """
        Eq. (1) Locked symmetric 0.5 PPMI attraction + Eq. (2) C9 global z-score repulsion.

        Note on Eq. (2) sign: for z_cooc < 0, clip(z_cooc, -5, 0) <= 0, so adding
        +beta * clip(z_cooc, -5, 0) * sin(theta_B - theta_A) pushes theta_A AWAY from theta_B.
        """
        z_neg = np.where(z_cooc < 0.0, np.clip(z_cooc, -5.0, 0.0), 0.0)
        np.fill_diagonal(z_neg, 0.0)

        pos_scale = max(1.0, float(np.mean(np.sum(ppmi > 0, axis=1))))
        neg_scale = max(1.0, float(np.mean(np.sum(z_neg < 0, axis=1))))

        if inertia_mode == "fixed_0.5":
            inert = 0.5
        else:
            inert = self.L[:, None] / (self.L[:, None] + self.L[None, :] + 1e-9)

        M = (inert * eta / pos_scale) * ppmi + (beta / neg_scale) * z_neg
        np.fill_diagonal(M, 0.0)

        th = self.theta.copy()
        for _ in range(epochs):
            s = np.sin(th)
            c = np.cos(th)
            grad = (M @ s) * c - (M @ c) * s
            th = wrap_angle(th + grad)
        self.theta = th
        return self.theta

    def compute_radial_depth(self, ppmi: np.ndarray, K: int = 4, seed: int = 0):
        """Eq. (4): Topic entropy H(A) across K learned circular sectors -> D_A = 1 - 1/(1 + 3 H(A))."""
        sectors = circular_kmeans(self.theta, K=K, seed=seed)
        D = np.zeros(self.N, dtype=np.float64)
        for i in range(self.N):
            mass = np.array([ppmi[i, sectors == t].sum() for t in range(K)], dtype=np.float64)
            tot = mass.sum()
            if tot > 1e-12:
                p = mass / tot
                p = p[p > 0]
                H = -float(np.sum(p * np.log(p)))
                D[i] = 1.0 - 1.0 / (1.0 + 3.0 * H)
        self.D = D
        return self.D, sectors

    def compute_length_and_span(self, df_vec: np.ndarray, K: int = 4, lam: float = 0.05, kappa: float = 0.05):
        """Eq. (3): Intrinsic length decay L_A(n_A) & uniform whole-circle density cap L_occ."""
        self.L = self.Lmin + (self.L0 - self.Lmin) * np.exp(-lam * df_vec)
        sec_width = 2.0 * np.pi / K
        secs = np.floor((self.theta + np.pi) / sec_width).astype(int) % K
        N_t = np.bincount(secs, minlength=K)
        L_occ = np.zeros(self.N, dtype=np.float64)
        overflow = 0
        for i in range(self.N):
            t = secs[i]
            lo = -np.pi + t * sec_width
            hi = lo + sec_width
            dist_b = min(abs(self.theta[i] - lo), abs(hi - self.theta[i]))
            L_max = (2.0 * np.pi) / (K * (1.0 + kappa * N_t[t]))
            L_occ[i] = min(self.L[i], L_max, 2.0 * dist_b)
            if L_occ[i] > 2.0 * dist_b + 1e-9:
                overflow += 1
        self.L_occ = L_occ
        return self.L, self.L_occ, 100.0 * overflow / max(1, self.N)

    def compute_unsupervised_polarity(self, ppmi: np.ndarray, pos_anchors, neg_anchors, gamma: float = 3.0):
        """Eq. (9): Zero-label polarity height z_A = Pi(A) using P90-clipped PPMI."""
        nz = ppmi[ppmi > 0]
        p90 = float(np.percentile(nz, 90)) if len(nz) > 0 else 1.0
        ppmi_n = np.minimum(1.0, ppmi / max(p90, 1e-9))

        p_idx = [self.w2i[w] for w in pos_anchors if w in self.w2i]
        n_idx = [self.w2i[w] for w in neg_anchors if w in self.w2i]
        p_pos = ppmi_n[:, p_idx].mean(axis=1) if p_idx else np.zeros(self.N)
        p_neg = ppmi_n[:, n_idx].mean(axis=1) if n_idx else np.zeros(self.N)
        z = np.tanh(gamma * (p_pos - p_neg))
        for i in p_idx:
            z[i] = max(z[i], 0.8)
        for i in n_idx:
            z[i] = min(z[i], -0.8)
        self.z = z
        return self.z

    def score_clause_polarity(
        self,
        tokens,
        neg_cues=("not", "never", "no", "neither", "không", "chưa", "chẳng", "chả"),
        contrast_cues=("but", "however", "nhưng", "tuy"),
        use_neg: bool = True,
        use_contrast: bool = True,
        neg_scope: int = 2,
        eta_neg: float = 1.0,
    ) -> float:
        """Eqs. (15)-(16): Local negation reflection and contrast-clause height sliding."""
        neg_set = set(neg_cues)
        con_set = set(contrast_cues)
        clauses = [[]]
        for w in tokens:
            if use_contrast and w in con_set and clauses[-1]:
                clauses.append([])
            else:
                clauses[-1].append(w)

        clause_z = []
        for cl in clauses:
            s_val = 0.0
            neg_timer = 0
            for w in cl:
                if use_neg and w in neg_set:
                    neg_timer = neg_scope
                    continue
                if w in self.w2i:
                    zv = float(self.z[self.w2i[w]])
                    if neg_timer > 0:
                        zv = -eta_neg * zv
                        neg_timer -= 1
                    s_val += zv
                elif neg_timer > 0:
                    neg_timer -= 1
            clause_z.append(math.tanh(0.8 * s_val))

        if use_contrast and len(clause_z) >= 2:
            return clause_z[-1] if abs(clause_z[-1]) > 0.05 else -clause_z[0]
        return clause_z[-1] if clause_z else 0.0

    def circular_neighbors_count(self, radius: float = 0.30) -> np.ndarray:
        """1D Sorted Circular Array neighbor query in O(N log N) (Section 4.5)."""
        th_sorted = np.sort(self.theta)
        th_ext = np.concatenate([th_sorted - 2 * np.pi, th_sorted, th_sorted + 2 * np.pi])
        left = np.searchsorted(th_ext, th_sorted - radius, side="left")
        right = np.searchsorted(th_ext, th_sorted + radius, side="right")
        return right - left - 1

    def ray_radius(self) -> np.ndarray:
        """Interference-core cone narrowing: narrow R_theta when D_A > 0.70 (Section 9.2)."""
        return np.where(self.D > 0.70, 0.65, np.maximum(0.45, 1.8 * self.L))

    def build_3d_gate_and_transition(self):
        """Eq. (18): 3-Axis Selective Ray Gate G_3D & Eq. (19): transition matrix T_uv."""
        d_th = circ_dist(self.theta[:, None], self.theta[None, :])
        d_D = np.abs(self.D[:, None] - self.D[None, :])
        d_z = np.abs(self.z[:, None] - self.z[None, :])

        R_u = self.ray_radius()[:, None]
        G_3d = ((d_th <= R_u) & (d_D <= self.tau_D) & (d_z <= self.tau_z)).astype(np.float64)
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
        grad = np.zeros(self.N, dtype=np.float64)
        for u, v, ppmi in edges_ppmi:
            d = wrap_angle(self.theta[v] - self.theta[u])
            grad[u] += 0.5 * eta * ppmi * math.sin(float(d))
        if lock_pillars:
            plasticity = np.clip((self.L - self.Lmin) / (self.L0 - self.Lmin), 0.0, 1.0)
            grad *= plasticity
        self.theta = wrap_angle(self.theta + grad)

    def illuminate(self, source_words, K_max: int = 3):
        """Eq. (19): Multi-hop cascading illumination."""
        _, T = self.build_3d_gate_and_transition()
        a = np.zeros(self.N, dtype=np.float64)
        valid = [self.w2i[w] for w in source_words if w in self.w2i]
        if not valid:
            return np.zeros(self.N, dtype=np.float64), [a]
        for idx in valid:
            a[idx] = 1.0 / len(valid)

        inv_L = 1.0 / np.maximum(self.L, 0.05)
        A_total = np.zeros(self.N, dtype=np.float64)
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
