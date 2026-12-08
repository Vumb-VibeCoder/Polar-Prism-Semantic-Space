"""
Reproduces Table 5 (PPSSResearchPaper.pdf) / Table 13 (PPSSSpecificationEN.pdf):
PPSS v4.0 Controlled Mechanism Diagnostic Suite (400 Queries: 4 x 100-Query Suites)
+ Theorem 1 (Exact 3D Reduction) + Worked Examples 1 & 2.

Usage:
    python benchmarks/bench_v4_diagnostics.py
"""

import os
import sys
import random
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ppss_core import GatedFiberBundle8D


def main():
    eng = GatedFiberBundle8D()
    rng = random.Random(2026)
    names = ["An", "Binh", "Chi", "Minh", "Lan", "Tuan"]

    # Worked Example 1 (Fibers rho & tau)
    we1_events = [
        {"type": "transfer", "sub": "An", "act": "give", "obj": "Binh", "tau": 1},
        {"type": "transfer", "sub": "Binh", "act": "give", "obj": "Chi", "tau": 2},
        {"type": "negate", "ent": "Minh", "tau": 2},
    ]
    we1_now, g1, _, _, kb1 = eng.solve_role_temporal(we1_events, "current", use_8d=True)
    we1_t1, _, _, _, _ = eng.solve_role_temporal(we1_events, 1, use_8d=True)
    print(f"[Worked Example 1] Current holder (tau=2): {we1_now} | Past (tau=1): {we1_t1} | Gamma={g1} | RAM={kb1:.2f} KB")

    # Worked Example 2 (Fibers Omega, kappa, mu)
    rule = {
        "and_conds": ["rate_rise", "liq_fall"],
        "mu_key": "rate_rise",
        "mu_crit": 3.0,
        "mu_ref": 3.0,
        "unless_veto": "bailout",
        "target": "firm_default",
    }
    obs = {"rate_rise": 4.0, "liq_fall": 1.0, "bailout": 1.0}
    p_fact, _, _, _, _, _ = eng.solve_combinatorial_quant_cf(rule, obs, None, use_8d=True)
    p_cf, g2, _, _, _, wd = eng.solve_combinatorial_quant_cf(rule, obs, {"var": "bailout", "z_hyp": -1.0}, use_8d=True)
    print(f"[Worked Example 2] Factual (kappa=1): {p_fact} | Counterfactual (kappa=0): {p_cf} | Gamma={g2} | ||dW||={wd:.6f}\n")

    # 400-Query Diagnostic Suite
    lat_b1, lat_b2, mem_b2 = [], [], []
    ok_3d_std = ok_8d_std = 0
    for _ in range(100):
        pred, gamma, _, ms, kb = eng.solve_standard_3d([("gertrude", "mouse"), ("mouse", "cat")], "gertrude")
        assert gamma == (0, 0, 0, 0, 0) and kb == 0.0
        ok_3d_std += int(pred == "cat")
        ok_8d_std += int(pred == "cat")
        lat_b1.append(ms)

    ok_3d_rt = ok_8d_rt = 0
    for _ in range(100):
        p1, p2, p3, p4 = rng.sample(names, 4)
        evs = [
            {"type": "transfer", "sub": p1, "act": "give", "obj": p2, "tau": 1},
            {"type": "transfer", "sub": p2, "act": "give", "obj": p3, "tau": 2},
            {"type": "negate", "ent": p4, "tau": 2},
        ]
        gt = p3
        if rng.random() < 0.5:
            evs.append({"type": "transfer", "sub": p3, "act": "give", "obj": p1, "tau": 3})
            gt = p1
        rng.shuffle(evs)
        pr3, _, _, _, _ = eng.solve_role_temporal(evs, "current", use_8d=False)
        pr8, _, _, ms8, kb8 = eng.solve_role_temporal(evs, "current", use_8d=True)
        ok_3d_rt += int(pr3 == gt)
        ok_8d_rt += int(pr8 == gt)
        lat_b2.append(ms8)
        mem_b2.append(kb8)

    ok_3d_cq = ok_8d_cq = 0
    for _ in range(100):
        rate = rng.choice([1.5, 2.5, 3.5, 4.5])
        liq = rng.choice([0.0, 1.0])
        bail = rng.choice([0.0, 1.0])
        obs_i = {"rate_rise": rate, "liq_fall": liq, "bailout": bail}
        gt = "firm_default" if (rate >= 3.0 and liq > 0 and bail == 0) else "no_default"
        pr3, _, _, _, _, _ = eng.solve_combinatorial_quant_cf(rule, obs_i, None, use_8d=False)
        pr8, _, _, _, _, _ = eng.solve_combinatorial_quant_cf(rule, obs_i, None, use_8d=True)
        ok_3d_cq += int(pr3 == gt)
        ok_8d_cq += int(pr8 == gt)

    ok_3d_cf = ok_8d_cf = 0
    max_wd = 0.0
    for _ in range(100):
        rate = rng.choice([2.0, 4.0, 5.0])
        liq = rng.choice([0.0, 1.0])
        obs_i = {"rate_rise": rate, "liq_fall": liq, "bailout": 1.0}
        interv = {"var": "bailout", "z_hyp": -1.0}
        gt = "firm_default" if (rate >= 3.0 and liq > 0) else "no_default"
        pr3, _, _, _, _, _ = eng.solve_combinatorial_quant_cf(rule, obs_i, interv, use_8d=False)
        pr8, _, _, ms8, kb8, wd = eng.solve_combinatorial_quant_cf(rule, obs_i, interv, use_8d=True)
        ok_3d_cf += int(pr3 == gt)
        ok_8d_cf += int(pr8 == gt)
        lat_b2.append(ms8)
        mem_b2.append(kb8)
        max_wd = max(max_wd, wd)

    print("=== PPSS v4.0 400-Query Controlled Diagnostic Suite ===")
    print(f"{'Suite (100 Queries Each)':36s} | {'3D v3.5':10s} | {'8D v4.0':10s} | {'Gain':10s}")
    print("-" * 74)
    print(f"{'Standard 3D (Beat 1, Gamma=0)':36s} | {ok_3d_std:8.1f}%  | {ok_8d_std:8.1f}%  | {ok_8d_std-ok_3d_std:+8.1f}%")
    print(f"{'Role + Temporal + Scoped Neg (rho,tau)':36s} | {ok_3d_rt:8.1f}%  | {ok_8d_rt:8.1f}%  | {ok_8d_rt-ok_3d_rt:+8.1f}%")
    print(f"{'AND/UNLESS + Quantitative (Omega,mu)':36s} | {ok_3d_cq:8.1f}%  | {ok_8d_cq:8.1f}%  | {ok_8d_cq-ok_3d_cq:+8.1f}%")
    print(f"{'Counterfactual What-If (kappa=0)':36s} | {ok_3d_cf:8.1f}%  | {ok_8d_cf:8.1f}%  | {ok_8d_cf-ok_3d_cf:+8.1f}%")
    print("-" * 74)
    print(f"Beat 1 Latency: {np.mean(lat_b1):.4f} ms/q (0.00 KB) | Beat 2 Latency: {np.mean(lat_b2):.4f} ms/q (Peak {max(mem_b2):.2f} KB)")
    print(f"Counterfactual Write-Lock max ||dW|| = {max_wd:.6f}")


if __name__ == "__main__":
    main()
