"""
Reproducible Benchmark on External Real Vietnamese Dataset: `tridm/UIT-VSFC`.

Evaluates:
1. Unsupervised Height Axis z_A = Pi(A) (Eq. 9) Stance AUC (zero training labels!)
   with Eq. (15) local negation & Eq. (16) contrast sliding vs. Shuffled-anchor control.
2. Hybrid B_sq Language Prediction Delta-NLL (Eq. 17) vs. pure interpolated n-gram,
   Base-Shuffle control, and proper Per-Word Random Sign-Flip control.

Run:
    python benchmarks/bench_uit_vsfc.py
"""

import math
import os
import re
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ppss_core import PolarPrism3D, build_ppmi_zcooc
from benchmarks.eval_utils import fetch_hf_rows, roc_auc


def vi_tok(s: str):
    return re.findall(r"[a-zA-ZÀ-ỹ]+", s.lower())


def main():
    print("Fetching real UIT-VSFC Vietnamese student feedback (tridm/UIT-VSFC)...")
    train_rows = fetch_hf_rows("tridm/UIT-VSFC", split="train", total=1500)
    test_rows = fetch_hf_rows("tridm/UIT-VSFC", split="test", total=600)

    train_toks = [vi_tok(r["Sentence"]) for r in train_rows]
    vocab, w2i, df_vec, ppmi, z_cooc = build_ppmi_zcooc(train_toks, min_df=3, max_df_frac=0.60, max_vocab=600)
    V = len(vocab)

    pos_anchors = ["tốt", "hay", "nhiệt", "vui", "dễ", "rõ", "đầy", "tận", "thân", "giỏi", "thích", "ổn"]
    neg_anchors = ["kém", "chán", "khó", "nhàm", "tệ", "thiếu", "chậm", "buồn", "sai", "lỗi", "dở", "cũ"]

    prism = PolarPrism3D(vocab=vocab, seed=42)
    prism.train_c9_angles(ppmi, z_cooc, eta=0.5, beta=1.0, epochs=30)
    prism.compute_unsupervised_polarity(ppmi, pos_anchors, neg_anchors, gamma=3.0)

    y_true, sc_full, sc_plain = [], [], []
    eval_toks = []
    for r in test_rows:
        lbl = str(r["Sentiment"]).lower()
        if lbl not in ("positive", "negative"):
            continue
        toks = vi_tok(r["Sentence"])
        eval_toks.append(toks)
        y_true.append(1 if lbl == "positive" else 0)
        sc_full.append(prism.score_clause_polarity(toks, use_neg=True, use_contrast=True))
        sc_plain.append(prism.score_clause_polarity(toks, use_neg=False, use_contrast=False))

    auc_full = roc_auc(y_true, sc_full)
    auc_plain = roc_auc(y_true, sc_plain)

    # Shuffled-anchor negative control (5 seeds)
    shuf_aucs = []
    n_pos = sum(1 for w in pos_anchors if w in w2i)
    n_neg = sum(1 for w in neg_anchors if w in w2i)
    for sd in range(5):
        rng = np.random.default_rng(sd)
        perm = rng.permutation(vocab)
        p_ctrl = PolarPrism3D(vocab=vocab, seed=sd)
        p_ctrl.compute_unsupervised_polarity(ppmi, perm[:n_pos].tolist(), perm[n_pos:n_pos + n_neg].tolist(), gamma=3.0)
        sc_c = [p_ctrl.score_clause_polarity(t, use_neg=True, use_contrast=True) for t in eval_toks]
        shuf_aucs.append(roc_auc(y_true, sc_c))

    # Eq. (17) Hybrid B_sq NLL vs pure interpolated n-gram
    uni, bi, tri = Counter(), Counter(), Counter()
    tot_toks = 0
    for toks in train_toks:
        for i, w in enumerate(toks):
            if w in w2i:
                uni[w] += 1; tot_toks += 1
            if i >= 1 and toks[i - 1] in w2i and w in w2i:
                bi[(toks[i - 1], w)] += 1
            if i >= 2 and toks[i - 2] in w2i and toks[i - 1] in w2i and w in w2i:
                tri[(toks[i - 2], toks[i - 1], w)] += 1

    p_uni = np.array([(uni[w] + 0.5) / (tot_toks + 0.5 * V) for w in vocab], dtype=np.float64)

    def eval_bsq(theta_vec, z_vec, a=0.05, b=0.15):
        nlls_ng, nlls_bsq = [], []
        for r in test_rows[:250]:
            toks = [w for w in vi_tok(r["Sentence"]) if w in w2i]
            for i in range(2, len(toks)):
                tgt = w2i[toks[i]]
                w1, w2 = toks[i - 1], toks[i - 2]
                ctx_i = [w2i[t] for t in toks[:i]]
                c1 = uni[w1] + 1.0
                c2 = bi[(w2, w1)] + 1.0
                p_bi = np.array([(bi[(w1, w)] + 0.01) / (c1 + 0.01 * V) for w in vocab])
                p_tri = np.array([(tri[(w2, w1, w)] + 0.005) / (c2 + 0.005 * V) for w in vocab])
                log_ng = np.log(np.maximum(0.1 * p_uni + 0.3 * p_bi + 0.6 * p_tri, 1e-12))
                log_ng -= np.logaddexp.reduce(log_ng)
                nlls_ng.append(-log_ng[tgt])

                d_arc = np.abs((theta_vec[None, :] - theta_vec[ctx_i, None] + np.pi) % (2 * np.pi) - np.pi).mean(axis=0)
                neg_d = -d_arc
                z_geo = (neg_d - neg_d.mean()) / (neg_d.std() + 1e-9)
                z_c = math.tanh(0.8 * float(np.sum(z_vec[ctx_i])))
                sc = log_ng + a * z_geo - b * ((z_c - z_vec) ** 2)
                sc -= np.logaddexp.reduce(sc)
                nlls_bsq.append(-sc[tgt])
        return float(np.mean(nlls_ng)), float(np.mean(nlls_bsq))

    rng = np.random.default_rng(42)
    nll_ng, nll_bsq = eval_bsq(prism.theta, prism.z)
    _, nll_shuf = eval_bsq(rng.permutation(prism.theta), prism.z)
    # Proper per-word random sign-flip control (global -z is invariant under (z(c) - z_w)^2)
    rand_signs = rng.choice([-1.0, 1.0], size=V)
    _, nll_flip = eval_bsq(prism.theta, prism.z * rand_signs)

    print(f"\n=== UIT-VSFC Benchmark (n={len(y_true)} pos/neg test sentences, V={V}, zero labels) ===")
    print(f"Height Axis z Stance AUC (with Eq.15 neg + Eq.16 contrast) : {auc_full:.4f}")
    print(f"Height Axis z Stance AUC (without neg/contrast)            : {auc_plain:.4f}")
    print(f"Negative Control (Shuffled random anchors, 5 seeds)        : {np.mean(shuf_aucs):.4f} ± {np.std(shuf_aucs):.4f}")
    print(f"\nHybrid B_sq Language Modeling (Eq. 17):")
    print(f"  Pure n-gram NLL                : {nll_ng:.5f}")
    print(f"  PPSS B_sq Delta-NLL            : {nll_bsq - nll_ng:+.5f}")
    print(f"  Base-Shuffle Control Delta-NLL : {nll_shuf - nll_ng:+.5f}")
    print(f"  Per-Word Sign-Flip Delta-NLL   : {nll_flip - nll_ng:+.5f}")


if __name__ == "__main__":
    main()
