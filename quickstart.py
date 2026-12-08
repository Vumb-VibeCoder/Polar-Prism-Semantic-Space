"""
30-Second Quickstart Demo for PPSS v3.5 (3D) & PPSS v4.0 (8D Gated Local Fiber Bundle).

Run:
    python quickstart.py
"""

from ppss_core import PolarPrism3D, GatedFiberBundle8D, solve_ruletaker_3d_or_8d


def main():
    print("=== 1. PPSS v3.5 (3D Polar Prism) — 3-Hop Ray Propagation & Gate Isolation ===")
    vocab = ["rate_cut", "cheap_credit", "capex_boom", "profit_surge", "debt_default", "orbit_launch"]
    prism = PolarPrism3D(
        vocab=vocab,
        theta=[0.10, 0.28, 0.45, 0.20, 0.15, 2.50],
        D=[0.30, 0.32, 0.34, 0.32, 0.32, 0.28],
        L=[0.15, 0.18, 0.16, 0.14, 0.16, 0.15],
        z=[+0.78, +0.82, +0.85, +0.90, -0.88, +0.80],
    )
    for _ in range(4):
        prism.hebbian_update(["rate_cut", "cheap_credit", "capex_boom", "profit_surge", "rate_cut"])

    winner, margin, A_tot = prism.select_closure_aware(["rate_cut", "capex_boom"], K_max=3)
    leak_z = float(A_tot[prism.w2i["debt_default"]])
    leak_th = float(A_tot[prism.w2i["orbit_launch"]])
    print(f"  3-Hop conclusion for ['rate_cut', 'capex_boom'] -> '{winner}' (margin={margin:.3f})")
    print(f"  Leakage -> opposite-polarity ('debt_default'): {leak_z:.6f} | off-topic ('orbit_launch'): {leak_th:.6f}\n")

    print("=== 2. PPSS v4.0 (8D Gated Local Fiber Bundle — Algorithm 1) ===")
    eng8 = GatedFiberBundle8D()
    # Worked Example 1 (Role + Temporal + Scoped Negation)
    events = [
        {"type": "transfer", "sub": "An", "act": "give", "obj": "Binh", "tau": 1},
        {"type": "transfer", "sub": "Binh", "act": "give", "obj": "Chi", "tau": 2},
        {"type": "negate", "ent": "Minh", "tau": 2},
    ]
    holder_now, gamma1, mode1, ms1, kb1 = eng8.solve_role_temporal(events, "current", use_8d=True)
    holder_t1, _, _, _, _ = eng8.solve_role_temporal(events, 1, use_8d=True)
    print(f"  [Fibers rho+tau] Current holder: '{holder_now}' (past tau=1: '{holder_t1}') | Gamma={gamma1} | {ms1:.3f} ms | {kb1:.2f} KB")

    # Worked Example 2 (AND + UNLESS + Quantitative + Counterfactual Write-Lock)
    rule = {"and_conds": ["rate_rise", "liq_fall"], "mu_key": "rate_rise", "mu_crit": 3.0, "mu_ref": 3.0, "unless_veto": "bailout", "target": "firm_default"}
    obs = {"rate_rise": 4.0, "liq_fall": 1.0, "bailout": 1.0}
    p_fact, _, _, _, _, _ = eng8.solve_combinatorial_quant_cf(rule, obs, None, use_8d=True)
    p_cf, gamma2, _, ms2, kb2, wd = eng8.solve_combinatorial_quant_cf(rule, obs, {"var": "bailout", "z_hyp": -1.0}, use_8d=True)
    print(f"  [Fibers Omega+kappa+mu] Factual: '{p_fact}' | Counterfactual do(bailout=-1): '{p_cf}' | Write-lock ||dW||={wd:.6f}\n")

    print("=== 3. Natural-Language RuleTaker Demo (Automatic Parser + 8D CWA) ===")
    theory = "Anne is green. Anne is not cold. If someone is green and not cold, then they are round."
    question = "Anne is round."
    pred, scaffold, gamma3, ms3, kb3 = solve_ruletaker_3d_or_8d(theory, question, use_8d=True, mode="CWA")
    print(f"  Theory  : {theory}")
    print(f"  Question: {question} -> {pred} ({ms3:.3f} ms, {kb3:.2f} KB)")
    print(f"  Proof   : {scaffold}")


if __name__ == "__main__":
    main()
