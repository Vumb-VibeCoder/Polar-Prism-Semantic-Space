"""
Reproducible 8-Seed Benchmark on External Real Dataset: `fancyzhx/ag_news` (2,000 docs).

Evaluates:
1. Base-plane 4-topic clustering (Word ARI, Doc ARI, Doc NMI):
   - Full PPSS C9 (C7 filter + Eq. 1 locked 0.5 attraction + Eq. 2 C9 z-score repulsion)
   - Ablation: Attraction-only (beta=0)
   - Negative Control: Shuffled theta angles
   - Baseline 1: 1D Circular PPMI-SVD (arctan2 of top-2 SVD dims)
   - Baseline 2: 4D Flat PPMI-SVD + K-Means (Euclidean ceiling)
2. Radial Depth D_A (Eq. 4) vs. held-out true topic entropy H_true (Pearson r & Partial r | log df)
3. Honest 3-Axis Gate G_3D cross-topic transition leakage on real text.

Run:
    python benchmarks/bench_ag_news.py
"""

import math
import os
import re
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import pearsonr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ppss_core import PolarPrism3D, build_ppmi_zcooc, circular_kmeans
from ppss_core.prism_3d import kmeans_nd
from benchmarks.eval_utils import adjusted_rand_index, fetch_hf_rows, normalized_mutual_info, partial_corr


def main():
    print("Fetching 2,000 real AG News test articles (fancyzhx/ag_news)...")
    rows = fetch_hf_rows("fancyzhx/ag_news", split="test", total=2000)

    docs_tokens = []
    doc_labels = []
    word_topic_counts = defaultdict(lambda: np.zeros(4, dtype=np.float64))
    for r in rows:
        toks = re.findall(r"[a-z]{3,}", r["text"].lower())
        uniq = list(dict.fromkeys(toks))
        docs_tokens.append(uniq)
        lbl = int(r["label"])
        doc_labels.append(lbl)
        for w in uniq:
            word_topic_counts[w][lbl] += 1.0

    vocab, w2i, df_vec, ppmi, z_cooc = build_ppmi_zcooc(docs_tokens, min_df=8, max_df_frac=0.05, max_vocab=500)
    V = len(vocab)
    log_df = np.log(df_vec + 1.0)

    word_true_topic = np.array([int(np.argmax(word_topic_counts[w])) for w in vocab])
    H_true = np.zeros(V, dtype=np.float64)
    for i, w in enumerate(vocab):
        p = word_topic_counts[w] / np.sum(word_topic_counts[w])
        p = p[p > 0]
        H_true[i] = -float(np.sum(p * np.log(p)))

    def eval_doc_ari(theta, seed=0):
        angs, lbls = [], []
        for toks, lbl in zip(docs_tokens, doc_labels):
            idxs = [w2i[w] for w in toks if w in w2i]
            if not idxs:
                continue
            angs.append(math.atan2(float(np.mean(np.sin(theta[idxs]))), float(np.mean(np.cos(theta[idxs])))))
            lbls.append(lbl)
        pred = circular_kmeans(np.array(angs), K=4, seed=seed)
        return adjusted_rand_index(lbls, pred), normalized_mutual_info(lbls, pred)

    c9_w, c9_d, c9_nmi, c9_rD, c9_prD, c9_leak = [], [], [], [], [], []
    att_w, att_d = [], []
    shuf_w, shuf_d, shuf_rD, shuf_prD = [], [], [], []

    for seed in range(8):
        prism = PolarPrism3D(vocab=vocab, seed=seed)
        prism.train_c9_angles(ppmi, z_cooc, eta=1.0, beta=2.0, epochs=50)
        D_A, secs = prism.compute_radial_depth(ppmi, K=4, seed=seed)
        c9_w.append(adjusted_rand_index(word_true_topic, secs))
        da, dn = eval_doc_ari(prism.theta, seed=seed)
        c9_d.append(da); c9_nmi.append(dn)
        c9_rD.append(float(pearsonr(D_A, H_true)[0]))
        c9_prD.append(partial_corr(D_A, H_true, log_df))

        prism.W = ppmi / (ppmi.max() + 1e-9)
        _, T = prism.build_3d_gate_and_transition()
        same_t = word_true_topic[:, None] == word_true_topic[None, :]
        np.fill_diagonal(same_t, False)
        c9_leak.append(float(T[~same_t].sum() / max(T.sum(), 1e-9)))

        prism_att = PolarPrism3D(vocab=vocab, seed=seed)
        prism_att.train_c9_angles(ppmi, z_cooc, eta=1.0, beta=0.0, epochs=50)
        att_w.append(adjusted_rand_index(word_true_topic, circular_kmeans(prism_att.theta, K=4, seed=seed)))
        att_d.append(eval_doc_ari(prism_att.theta, seed=seed)[0])

        rng = np.random.default_rng(seed + 100)
        prism_s = PolarPrism3D(vocab=vocab, theta=rng.permutation(prism.theta), seed=seed)
        D_s, sec_s = prism_s.compute_radial_depth(ppmi, K=4, seed=seed)
        shuf_w.append(adjusted_rand_index(word_true_topic, sec_s))
        shuf_d.append(eval_doc_ari(prism_s.theta, seed=seed)[0])
        shuf_rD.append(float(pearsonr(D_s, H_true)[0]))
        shuf_prD.append(partial_corr(D_s, H_true, log_df))

    # Standard PPMI-SVD Baselines
    U, S, _ = np.linalg.svd(ppmi, full_matrices=False)
    th_svd = np.arctan2(U[:, 1], U[:, 0])
    svd1d_w = adjusted_rand_index(word_true_topic, circular_kmeans(th_svd, K=4, seed=0))
    svd1d_d, svd1d_nmi = eval_doc_ari(th_svd, seed=0)
    p_svd = PolarPrism3D(vocab=vocab, theta=th_svd)
    D_svd, _ = p_svd.compute_radial_depth(ppmi, K=4, seed=0)
    svd1d_rD = float(pearsonr(D_svd, H_true)[0])
    svd1d_prD = partial_corr(D_svd, H_true, log_df)

    X4 = U[:, :4] * np.sqrt(S[:4])[None, :]
    X4_n = X4 / (np.linalg.norm(X4, axis=1, keepdims=True) + 1e-9)
    svd4d_w = adjusted_rand_index(word_true_topic, kmeans_nd(X4_n, K=4, seed=0))
    dvecs, dlbls = [], []
    for toks, lbl in zip(docs_tokens, doc_labels):
        idxs = [w2i[w] for w in toks if w in w2i]
        if not idxs:
            continue
        v = X4_n[idxs].mean(axis=0)
        dvecs.append(v / (np.linalg.norm(v) + 1e-9))
        dlbls.append(lbl)
    pred4 = kmeans_nd(np.array(dvecs), K=4, seed=0)
    svd4d_d = adjusted_rand_index(dlbls, pred4)
    svd4d_nmi = normalized_mutual_info(dlbls, pred4)

    print(f"\n=== AG News 8-Seed Benchmark (2,000 real docs, C7 vocab V={V}) ===")
    print(f"{'Method':40s} | {'Word ARI':14s} | {'Doc ARI':14s} | {'Doc NMI':8s}")
    print("-" * 86)
    print(f"{'Full PPSS C9 (Eq.1 + Eq.2, 8 seeds)':40s} | {np.mean(c9_w):+.4f}±{np.std(c9_w):.4f} | {np.mean(c9_d):+.4f}±{np.std(c9_d):.4f} | {np.mean(c9_nmi):.4f}")
    print(f"{'Ablation: Attraction-only (beta=0)':40s} | {np.mean(att_w):+.4f}±{np.std(att_w):.4f} | {np.mean(att_d):+.4f}±{np.std(att_d):.4f} |   —")
    print(f"{'Negative Control: Shuffled theta':40s} | {np.mean(shuf_w):+.4f}±{np.std(shuf_w):.4f} | {np.mean(shuf_d):+.4f}±{np.std(shuf_d):.4f} |   —")
    print(f"{'Baseline 1: 1D Circular PPMI-SVD':40s} | {svd1d_w:+.4f}         | {svd1d_d:+.4f}         | {svd1d_nmi:.4f}")
    print(f"{'Baseline 2: 4D Flat PPMI-SVD + KMeans':40s} | {svd4d_w:+.4f}         | {svd4d_d:+.4f}         | {svd4d_nmi:.4f}")
    print(f"\nRadial Depth D_A (Eq. 4) vs H_true:")
    print(f"  Full PPSS C9   : Pearson r = {np.mean(c9_rD):+.4f}±{np.std(c9_rD):.4f} | Partial r (| log df) = {np.mean(c9_prD):+.4f}±{np.std(c9_prD):.4f}")
    print(f"  Shuffled Ctrl  : Pearson r = {np.mean(shuf_rD):+.4f}±{np.std(shuf_rD):.4f} | Partial r (| log df) = {np.mean(shuf_prD):+.4f}±{np.std(shuf_prD):.4f}")
    print(f"  1D Circular SVD: Pearson r = {svd1d_rD:+.4f}         | Partial r (| log df) = {svd1d_prD:+.4f}")
    print(f"\nHonest 3-Axis Gate G_3D Cross-Topic Leakage: {100.0*np.mean(c9_leak):.1f}% ± {100.0*np.std(c9_leak):.1f}%")


if __name__ == "__main__":
    main()
