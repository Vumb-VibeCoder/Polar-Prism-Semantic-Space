"""
Reproduces Table 6 (PPSSResearchPaper.pdf) & Tables 14–15 (PPSSSpecificationEN.pdf):
External Natural-Language Benchmark on HuggingFace `tasksource/ruletaker`:
- 200-sample Depth 0-1 comparison: 3D PPSS v3.5 vs. 8D PPSS v4.0 (Fibers rho + Omega, CWA)
- 100-sample balanced (50 True / 50 False) Brain-Mouth Hybrid benchmark with Qwen2.5-1.5B-Instruct

Usage:
    python benchmarks/bench_ruletaker.py
    python benchmarks/bench_ruletaker.py --with-slm
"""

import argparse
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ppss_core import solve_ruletaker_3d_or_8d


def decode_label(raw_val, label_names):
    name = str(label_names[raw_val]).strip().lower() if (label_names is not None and isinstance(raw_val, int)) else str(raw_val).strip().lower()
    if name in ("entailment", "true", "yes", "proved"):
        return True
    if name in ("not_entailment", "not entailment", "false", "no", "disproved", "contradiction"):
        return False
    return raw_val if isinstance(raw_val, bool) else None


def parse_bool_reply(ans: str) -> bool:
    return ("true" in ans) and ("false" not in ans)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-slm", action="store_true", help="Also run Qwen2.5-1.5B-Instruct Standalone / Loose / Tight")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    args = parser.parse_args()

    from datasets import load_dataset

    ds = load_dataset("tasksource/ruletaker", split="test")
    lbl_col = "label" if "label" in ds.column_names else "answer"
    label_names = getattr(ds.features.get(lbl_col), "names", None)

    # 1) 200-sample Depth 0-1 suite (3D v3.5 vs. 8D v4.0)
    samples_200 = []
    pos_50, neg_50 = [], []
    for row in ds:
        ctx = row.get("context") or row.get("theory") or ""
        q = row.get("question") or ""
        lbl = decode_label(row[lbl_col], label_names)
        if lbl is None:
            continue
        if len(samples_200) < 200:
            samples_200.append((ctx, q, lbl))
        if lbl and len(pos_50) < 50:
            pos_50.append((ctx, q, True))
        elif (not lbl) and len(neg_50) < 50:
            neg_50.append((ctx, q, False))
        if len(samples_200) == 200 and len(pos_50) == 50 and len(neg_50) == 50:
            break

    ok3 = ok8 = b2 = 0
    l3, l8, m8 = [], [], []
    for ctx, q, lbl in samples_200:
        p3, _, _, ms3, _ = solve_ruletaker_3d_or_8d(ctx, q, use_8d=False)
        p8, _, g8, ms8, kb8 = solve_ruletaker_3d_or_8d(ctx, q, use_8d=True)
        ok3 += int(p3 == lbl)
        ok8 += int(p8 == lbl)
        b2 += int(any(g8))
        l3.append(ms3)
        l8.append(ms8)
        m8.append(kb8)

    print("=== External Benchmark: tasksource/ruletaker (200-Sample Suite) ===")
    print(f"3D PPSS v3.5 (OR-only)        : {100.0*ok3/200:.1f}% | {np.mean(l3):.3f} ms/q | 0.00 KB")
    print(f"8D PPSS v4.0 (Fibers rho+Om)  : {100.0*ok8/200:.1f}% (+{100.0*(ok8-ok3)/200:.1f}%) | {np.mean(l8):.3f} ms/q | Peak {max(m8):.2f} KB | Beat-2: {100.0*b2/200:.1f}%\n")

    # 2) 100-sample balanced suite (50 True / 50 False)
    eval_100 = pos_50 + neg_50
    v4_res = [solve_ruletaker_3d_or_8d(c, q, use_8d=True) for c, q, _ in eval_100]
    acc_v4 = sum(int(r[0] == lbl) for r, (_, _, lbl) in zip(v4_res, eval_100))
    ms_v4 = float(np.mean([r[3] for r in v4_res]))
    kb_v4 = max(r[4] for r in v4_res)
    print("=== External Benchmark: tasksource/ruletaker (100-Sample Balanced 50/50) ===")
    print(f"8D PPSS v4.0 (Prism Core Only): {acc_v4:.1f}% | {ms_v4:.3f} ms/q | Peak {kb_v4:.1f} KB")

    if args.with_slm:
        from ppss_core import HybridSLMInterface

        slm = HybridSLMInterface(args.model_id)

        t0 = time.perf_counter()
        ok_slm = sum(
            int(parse_bool_reply(slm.generate_raw("Reply ONLY 'true' or 'false'.", f"Context: {c}\nStatement: {q}\nAnswer:")) == lbl)
            for c, q, lbl in eval_100
        )
        ms_slm = (time.perf_counter() - t0) * 1000.0 / 100.0

        t0 = time.perf_counter()
        ok_loose = sum(
            int(parse_bool_reply(slm.generate_raw("Use the PPSS geometric reasoning scaffold to reply ONLY 'true' or 'false'.", f"Context: {c}\n{r[1]}\nStatement: {q}\nAnswer:")) == lbl)
            for (c, q, lbl), r in zip(eval_100, v4_res)
        )
        ms_loose = (time.perf_counter() - t0) * 1000.0 / 100.0 + ms_v4

        t0 = time.perf_counter()
        ok_tight = sum(
            int((slm.select_constrained_1pass(q, r[1], ["true", "false"]) == "true") == lbl)
            for (c, q, lbl), r in zip(eval_100, v4_res)
        )
        ms_tight = (time.perf_counter() - t0) * 1000.0 / 100.0 + ms_v4

        print(f"Qwen2.5-1.5B (Standalone)     : {ok_slm:.1f}% | {ms_slm:.2f} ms/q")
        print(f"8D PPSS v4.0 + Qwen (Loose)   : {ok_loose:.1f}% ({ok_loose-ok_slm:+.1f}%) | {ms_loose:.2f} ms/q")
        print(f"8D PPSS v4.0 + Qwen (Tight)   : {ok_tight:.1f}% ({ok_tight-ok_slm:+.1f}%) | {ms_tight:.2f} ms/q")


if __name__ == "__main__":
    main()
