"""
Reproducible 5-Seed Benchmark on External Real Dataset: `SetFit/20_newsgroups`.

Evaluates:
1. Base-plane 4-topic clustering: Fixed 0.5 inertia vs. Dynamic L_A/(L_A+L_B) vs. Shuffled vs. 1D SVD.
2. Eq. (3) Uniform density cap L_occ monotonic contraction r(log df, L_occ) & boundary overflow.
3. Uncertainty-locked continual learning pillar drift (lock_pillars=True vs. False).

Run:
    python benchmarks/bench_20ng.py
"""

import math
import os
import re
import sys
from collections import Counter

import numpy as np
from scipy.stats import pearsonr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ppss_core import PolarPrism3D, build_ppmi_zcooc, circular_kmeans, wrap_angle
from benchmarks.eval_utils import adjusted_rand_index, fetch_hf_rows


def main():
    print("Fetching real 20 Newsgroups articles (SetFit/20_newsgroups)...")
    rows = fetch_hf_rows("SetFit/20_newsgroups", split="train", total=2000)

    target_labels = sorted(list(Counter(r["label"] for r in rows).keys()))[:4]
    sub = [r for r in rows if r["label"] in target_labels]
    lbl_map = {l: i for i, l in enumerate(target_labels)}
    docs_toks = [re.findall(r"[a-z]{3,}", r["text"].lower()) for r in sub]
    doc_labels = [lbl_map[r["label"]] for r in sub]

    vocab, w2i, df_vec, ppmi, z_cooc = build_ppmi_zcooc(docs_toks, min_df=5, max_df_frac=0.05, max_vocab=350)
    V = len(vocab)
    L_init = 0.1 + 0.9 * np.exp(-0.05 * df_vec)

    def eval_doc_ari(theta, seed=0):
        angs, lbls = [], []
        for toks, l in zip(docs_toks, doc_labels):
            idxs = [w2i[w] for w in toks if w in w2i]
            if not idxs:
                continue
            angs.append(math.atan2(float(np.mean(np.sin(theta[idxs]))), float(np.mean(np.cos(theta[idxs])))))
            lbls.append(l)
        return adjusted_rand_index(lbls, circular_kmeans(np.array(angs), K=4, seed=seed))

    ari_f, ari_d, ari_s = [], [], []
    r_locc, ovf_list = [], []
    drift_lock, drift_free = [], []

    edges_new = [(u, v, float(ppmi[u, v])) for u in range(V) for v in range(V) if ppmi[u, v] > 1.5][:1500]
    pillars = df_vec >= np.percentile(df_vec, 80)

    for sd in range(5):
        pf = PolarPrism3D(vocab=vocab, L=L_init, seed=sd)
        pf.train_c9_angles(ppmi, z_cooc, eta=1.0, beta=2.0, epochs=40, inertia_mode="fixed_0.5")
        ari_f.append(eval_doc_ari(pf.theta, seed=sd))

        pd = PolarPrism3D(vocab=vocab, L=L_init, seed=sd)
        pd.train_c9_angles(ppmi, z_cooc, eta=1.0, beta=2.0, epochs=40, inertia_mode="dynamic_L")
        ari_d.append(eval_doc_ari(pd.theta, seed=sd))

        rng = np.random.default_rng(sd + 50)
        ari_s.append(eval_doc_ari(rng.permutation(pf.theta), seed=sd))

        _, L_occ, ovf = pf.compute_length_and_span(df_vec, K=4)
        r_locc.append(float(pearsonr(np.log(df_vec + 1.0), L_occ)[0]))
        ovf_list.append(ovf)

        th0 = pf.theta.copy()
        p_l = PolarPrism3D(vocab=vocab, theta=th0, L=L_init)
        p_u = PolarPrism3D(vocab=vocab, theta=th0, L=L_init)
        for _ in range(5):
            p_l.continual_angle_update(edges_new, eta=0.04, lock_pillars=True)
            p_u.continual_angle_update(edges_new, eta=0.04, lock_pillars=False)
        drift_lock.append(float(np.mean(np.abs(wrap_angle(p_l.theta[pillars] - th0[pillars])))))
        drift_free.append(float(np.mean(np.abs(wrap_angle(p_u.theta[pillars] - th0[pillars])))))

    U, _, _ = np.linalg.svd(ppmi, full_matrices=False)
    ari_svd = eval_doc_ari(np.arctan2(U[:, 1], U[:, 0]), seed=0)

    print(f"\n=== 20 Newsgroups 4-Topic Benchmark (n={len(sub)} docs, V={V}, 5 seeds) ===")
    print(f"Full PPSS C9 (Fixed 0.5 inertia)  : Doc ARI = {np.mean(ari_f):+.4f} ± {np.std(ari_f):.4f}")
    print(f"Ablation (Dynamic L_A/(L_A+L_B))  : Doc ARI = {np.mean(ari_d):+.4f} ± {np.std(ari_d):.4f}")
    print(f"Negative Control (Shuffled theta) : Doc ARI = {np.mean(ari_s):+.4f} ± {np.std(ari_s):.4f}")
    print(f"Baseline (1D Circular PPMI-SVD)   : Doc ARI = {ari_svd:+.4f}")
    print(f"Eq. (3) L_occ vs log(df) r        : {np.mean(r_locc):+.4f} | Boundary overflow: {np.mean(ovf_list):.2f}%")
    print(f"Continual Pillar Drift            : Locked = {np.mean(drift_lock):.4f} rad | Unlocked = {np.mean(drift_free):.4f} rad")


if __name__ == "__main__":
    main()
