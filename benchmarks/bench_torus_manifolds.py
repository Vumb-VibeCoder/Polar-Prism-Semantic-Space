"""
Reproducible Low-Dimensional Manifold Comparison (Same Budget: 1D, 2D, 3D):
- PPSS S^1 (1D circle, C9)
- PPSS T^2 (2D coupled torus, C9)
- PPSS T^3 (3D coupled torus, C9)
- 2D Flat PPMI-SVD (linear 2D)
- 2D Normalized Laplacian Eigenmaps (nonlinear spectral manifold 2D)
- 2D t-SNE (van der Maaten & Hinton 2008, perplexity=30, nonlinear 2D)
- 3D Flat PPMI-SVD (linear 3D)
- K-D Flat PPMI-SVD (full K-dim linear ceiling)

External datasets: AG News (K=4), BBC News (K=5), DBpedia-14 (K=8).
"""

import math
import os
import re
import sys
import time

import numpy as np
import requests
import urllib3
from scipy.linalg import eigh

urllib3.disable_warnings()
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from benchmarks.eval_utils import (
    adjusted_rand_index,
    fetch_hf_rows,
    normalized_mutual_info,
)
from ppss_core import PolarPrism3D, PolarPrismTorus, build_ppmi_zcooc
from ppss_core.prism_3d import kmeans_nd


def laplacian_eigenmaps_2d(ppmi: np.ndarray) -> np.ndarray:
    W = 0.5 * (ppmi + ppmi.T)
    deg = W.sum(axis=1)
    inv_sqrt_d = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L_sym = np.eye(len(deg)) - (inv_sqrt_d[:, None] * W * inv_sqrt_d[None, :])
    _, vecs = eigh(L_sym, subset_by_index=[0, 3])
    Y = vecs[:, 1:3]
    return Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-9)


def tsne_2d_exact(
    ppmi: np.ndarray,
    perplexity: float = 30.0,
    n_iter: int = 250,
    lr: float = 150.0,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N = ppmi.shape[0]
    X = ppmi / (np.linalg.norm(ppmi, axis=1, keepdims=True) + 1e-9)
    D2 = np.maximum(0.0, 2.0 - 2.0 * (X @ X.T))
    np.fill_diagonal(D2, 0.0)

    P = np.zeros((N, N), dtype=np.float64)
    target_H = math.log(perplexity)
    for i in range(N):
        lo, hi, beta = -np.inf, np.inf, 1.0
        di = np.delete(D2[i], i)
        for _ in range(30):
            p = np.exp(-di * beta)
            s = p.sum()
            if s < 1e-12:
                p = np.ones_like(di) / len(di)
                H = math.log(len(di))
            else:
                p /= s
                H = -float(np.sum(p * np.log(np.maximum(p, 1e-12))))
            diff = H - target_H
            if abs(diff) < 1e-4:
                break
            if diff > 0:
                lo = beta
                beta = beta * 2.0 if hi == np.inf else 0.5 * (beta + hi)
            else:
                hi = beta
                beta = beta * 0.5 if lo == -np.inf else 0.5 * (beta + lo)
        P[i] = np.insert(p, i, 0.0)

    P = np.maximum((P + P.T) / (2.0 * N), 1e-12)
    P_exag = P * 4.0

    Y = rng.normal(0.0, 1e-4, size=(N, 2))
    vel = np.zeros_like(Y)
    for it in range(n_iter):
        P_cur = P_exag if it < 50 else P
        sum_Y = np.sum(Y ** 2, axis=1)
        dist2 = np.maximum(0.0, sum_Y[:, None] + sum_Y[None, :] - 2.0 * (Y @ Y.T))
        num = 1.0 / (1.0 + dist2)
        np.fill_diagonal(num, 0.0)
        Q = np.maximum(num / np.maximum(num.sum(), 1e-12), 1e-12)
        PQ = (P_cur - Q) * num
        grad = 4.0 * (np.diag(PQ.sum(axis=1)) - PQ) @ Y
        vel = (0.5 if it < 50 else 0.8) * vel - lr * grad
        Y = Y + vel
        Y -= Y.mean(axis=0, keepdims=True)
    return Y


def eval_docs_euclidean(Y, w2i, docs_tokens, doc_labels, K, seed=0):
    dvecs, dlbls = [], []
    for toks, lbl in zip(docs_tokens, doc_labels):
        idxs = [w2i[w] for w in toks if w in w2i]
        if idxs:
            dvecs.append(Y[idxs].mean(axis=0))
            dlbls.append(lbl)
    pred = kmeans_nd(np.asarray(dvecs, dtype=np.float64), K=K, seed=seed)
    return adjusted_rand_index(dlbls, pred), normalized_mutual_info(dlbls, pred)


def eval_torus_model(model: PolarPrismTorus, docs_tokens, doc_labels, K, seed=0):
    pred, valid_idx = model.cluster_documents(docs_tokens, K=K, seed=seed)
    dlbls = [doc_labels[i] for i in valid_idx]
    return adjusted_rand_index(dlbls, pred), normalized_mutual_info(dlbls, pred)


def run_dataset(
    name,
    docs_tokens,
    doc_labels,
    K,
    min_df=6,
    max_df_frac=0.05,
    max_vocab=450,
    n_seeds=3,
):
    vocab, w2i, _, ppmi, z_cooc = build_ppmi_zcooc(
        docs_tokens, min_df=min_df, max_df_frac=max_df_frac, max_vocab=max_vocab
    )
    V = len(vocab)

    res_s1, res_t2, res_t3, res_tsne = [], [], [], []
    t_t2_ms, t_tsne_ms = [], []
    for sd in range(n_seeds):
        p1 = PolarPrism3D(vocab=vocab, seed=sd)
        p1.train_c9_angles(ppmi, z_cooc, eta=1.0, beta=2.0, epochs=50)
        m1 = PolarPrismTorus(vocab=vocab, dim=1, seed=sd)
        m1.thetas = p1.theta[None, :]
        res_s1.append(eval_torus_model(m1, docs_tokens, doc_labels, K, seed=sd))

        t0 = time.perf_counter()
        m2 = PolarPrismTorus(vocab=vocab, dim=2, seed=sd)
        m2.train_c9_torus(ppmi, z_cooc, eta=1.0, beta=2.5, epochs=50)
        t_t2_ms.append((time.perf_counter() - t0) * 1000.0)
        res_t2.append(eval_torus_model(m2, docs_tokens, doc_labels, K, seed=sd))

        m3 = PolarPrismTorus(vocab=vocab, dim=3, seed=sd)
        m3.train_c9_torus(ppmi, z_cooc, eta=1.0, beta=3.0, epochs=50)
        res_t3.append(eval_torus_model(m3, docs_tokens, doc_labels, K, seed=sd))

        t0 = time.perf_counter()
        Y_tsne = tsne_2d_exact(ppmi, perplexity=30.0, n_iter=250, seed=sd)
        t_tsne_ms.append((time.perf_counter() - t0) * 1000.0)
        res_tsne.append(eval_docs_euclidean(Y_tsne, w2i, docs_tokens, doc_labels, K, seed=sd))

    U, S, _ = np.linalg.svd(ppmi, full_matrices=False)

    def svd_eval(dim):
        Xd = U[:, :dim] * np.sqrt(np.maximum(S[:dim], 0.0))[None, :]
        Xd = Xd / (np.linalg.norm(Xd, axis=1, keepdims=True) + 1e-9)
        return eval_docs_euclidean(Xd, w2i, docs_tokens, doc_labels, K, seed=0)

    svd2 = svd_eval(2)
    svd3 = svd_eval(3)
    svdK = svd_eval(K)
    lap2 = eval_docs_euclidean(laplacian_eigenmaps_2d(ppmi), w2i, docs_tokens, doc_labels, K, seed=0)

    print(f"\n=== {name} (n={len(docs_tokens)}, K={K}, V={V}, {n_seeds} seeds) ===")
    print(f"{'Method (Degrees of Freedom)':34s} | {'Doc ARI':14s} | {'Doc NMI':8s}")
    print("-" * 64)
    print(f"{'PPSS S^1 (1D circle)':34s} | {np.mean([x[0] for x in res_s1]):+.4f}±{np.std([x[0] for x in res_s1]):.4f} | {np.mean([x[1] for x in res_s1]):.4f}")
    print(f"{'2D Flat PPMI-SVD (2D linear)':34s} | {svd2[0]:+.4f}         | {svd2[1]:.4f}")
    print(f"{'2D Laplacian Eigenmaps (2D nl)':34s} | {lap2[0]:+.4f}         | {lap2[1]:.4f}")
    print(f"{'2D t-SNE (2D nonlinear, perp=30)':34s} | {np.mean([x[0] for x in res_tsne]):+.4f}±{np.std([x[0] for x in res_tsne]):.4f} | {np.mean([x[1] for x in res_tsne]):.4f}")
    print(f"{'PPSS T^2 (2D torus, C9)':34s} | {np.mean([x[0] for x in res_t2]):+.4f}±{np.std([x[0] for x in res_t2]):.4f} | {np.mean([x[1] for x in res_t2]):.4f}")
    print(f"{'3D Flat PPMI-SVD (3D linear)':34s} | {svd3[0]:+.4f}         | {svd3[1]:.4f}")
    print(f"{'PPSS T^3 (3D torus, C9)':34s} | {np.mean([x[0] for x in res_t3]):+.4f}±{np.std([x[0] for x in res_t3]):.4f} | {np.mean([x[1] for x in res_t3]):.4f}")
    print(f"{f'{K}D Flat PPMI-SVD ({K}D ceiling)':34s} | {svdK[0]:+.4f}         | {svdK[1]:.4f}")
    print(f"Runtime -> PPSS T^2: {np.mean(t_t2_ms):.0f} ms | 2D t-SNE: {np.mean(t_tsne_ms):.0f} ms")


def main():
    ag = fetch_hf_rows("fancyzhx/ag_news", split="test", total=1500)
    run_dataset(
        "AG News (K=4)",
        [re.findall(r"[a-z]{3,}", r["text"].lower()) for r in ag],
        [int(r["label"]) for r in ag],
        K=4,
        min_df=7,
        max_df_frac=0.05,
    )

    bbc = fetch_hf_rows("SetFit/bbc-news", split="train", total=1200)
    run_dataset(
        "BBC News (K=5)",
        [re.findall(r"[a-z]{3,}", r["text"].lower()) for r in bbc],
        [int(r["label"]) for r in bbc],
        K=5,
        min_df=6,
        max_df_frac=0.05,
    )

    ua = {"User-Agent": "Polar-Prism-Semantic-Space/3.7"}
    db8 = []
    for cls_id in range(8):
        url = f"https://datasets-server.huggingface.co/rows?dataset=fancyzhx/dbpedia_14&config=dbpedia_14&split=test&offset={cls_id * 5000}&length=100"
        r = requests.get(url, headers=ua, timeout=20, verify=False)
        r.raise_for_status()
        db8.extend([x["row"] for x in r.json().get("rows", [])])
    run_dataset(
        "DBpedia-14 (K=8)",
        [re.findall(r"[a-z]{3,}", (r.get("content") or r.get("text") or "").lower()) for r in db8],
        [int(r["label"]) for r in db8],
        K=8,
        min_df=4,
        max_df_frac=0.08,
    )


if __name__ == "__main__":
    main()
