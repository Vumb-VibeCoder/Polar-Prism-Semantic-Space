"""
Quickstart Sanity Check for Polar-Prism Semantic Space (PPSS 3D Core).

Note: This is a minimal synthetic sanity check (2-topic toy corpus) to verify
that C9 angle separation, zero-label polarity height z, and pillar locking run
without external downloads. For real empirical numbers, run the scripts under
`benchmarks/` (AG News, UIT-VSFC, and 20 Newsgroups).

Run:
    python quickstart.py
"""

import numpy as np
from ppss_core import PolarPrism3D, build_ppmi_zcooc, circ_dist


def main():
    # Minimal 2-topic toy corpus (finance vs sports) for a 1-second sanity check
    docs = [
        ["bank", "market", "profit", "stock", "growth", "good"],
        ["bank", "credit", "profit", "bond", "growth", "strong"],
        ["market", "stock", "loss", "debt", "crash", "bad"],
        ["bank", "debt", "default", "loss", "crash", "weak"],
        ["team", "goal", "match", "win", "coach", "good"],
        ["team", "player", "match", "win", "stadium", "strong"],
        ["team", "player", "match", "lose", "injury", "bad"],
        ["coach", "goal", "stadium", "lose", "injury", "weak"],
    ] * 10

    vocab, _, df_vec, ppmi, z_cooc = build_ppmi_zcooc(docs, min_df=5, max_df_frac=0.95, max_vocab=50)
    prism = PolarPrism3D(vocab=vocab, seed=42)
    prism.train_c9_angles(ppmi, z_cooc, eta=0.8, beta=1.5, epochs=40)
    prism.compute_length_and_span(df_vec, K=2)
    prism.compute_unsupervised_polarity(ppmi, pos_anchors=["good", "strong"], neg_anchors=["bad", "weak"])

    d_within = float(circ_dist(prism.theta[prism.w2i["bank"]], prism.theta[prism.w2i["market"]]))
    d_across = float(circ_dist(prism.theta[prism.w2i["bank"]], prism.theta[prism.w2i["stadium"]]))

    print("=== PPSS 3D Polar-Prism Sanity Check (Toy Corpus) ===")
    print(f"C9 angular distance: within-topic ('bank' vs 'market') = {d_within:.3f} rad")
    print(f"C9 angular distance: cross-topic  ('bank' vs 'stadium') = {d_across:.3f} rad")
    print(f"Zero-label polarity z: 'profit'={prism.z[prism.w2i['profit']]:+.3f}, "
          f"'crash'={prism.z[prism.w2i['crash']]:+.3f}, "
          f"'win'={prism.z[prism.w2i['win']]:+.3f}, "
          f"'injury'={prism.z[prism.w2i['injury']]:+.3f}")
    print("\nFor real benchmarks with baselines & negative controls, run:")
    print("  python benchmarks/bench_ag_news.py")
    print("  python benchmarks/bench_uit_vsfc.py")
    print("  python benchmarks/bench_20ng.py")


if __name__ == "__main__":
    main()
