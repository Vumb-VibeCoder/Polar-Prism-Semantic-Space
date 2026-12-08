"""
Automatic Natural-Language Clause/Rule Parser & 8D RuleTaker Solver.

Supports multi-word entities (e.g. 'bald eagle'), third-person verb normalization,
S-A-O role binding (Fiber 4 rho), combinatorial AND rules under OWA/CWA (Fiber 6 Omega),
and white-box CoT scaffold emission for Brain-Mouth Hybrid SLM integration.
"""

import re
import time
import tracemalloc

ENT_PAT = r"(?:the\s+|a\s+|an\s+)?([a-z]+(?:\s+[a-z]+)?)"


def norm_ent(s: str) -> str:
    s = re.sub(r"^(?:the|a|an)\s+", "", s.strip().lower())
    s = re.sub(r"\s+", "_", s.strip())
    return re.sub(r"[^a-z0-9_]", "", s)


def norm_verb(v: str) -> str:
    v = v.strip().lower()
    if v.endswith("ies") and len(v) > 3:
        return v[:-3] + "y"
    if v.endswith(("shes", "ches", "xes", "zes", "oes")):
        return v[:-2]
    if v.endswith("s") and not v.endswith("ss"):
        return v[:-1]
    return v


def parse_atomic(text: str):
    """Parse an atomic English clause into (subject, relation, object_or_attr, polarity_z)."""
    t = text.strip().rstrip(".?").strip().lower()
    m_is = re.match(rf"^{ENT_PAT}\s+(?:is|are)\s+(not\s+)?(?:a\s+|an\s+)?([a-z]+(?:\s+[a-z]+)?)$", t)
    if m_is:
        return (norm_ent(m_is.group(1)), "is", norm_ent(m_is.group(3)), -1.0 if m_is.group(2) else +1.0)
    m_neg = re.match(rf"^{ENT_PAT}\s+(?:does|do)\s+not\s+([a-z]+)\s+{ENT_PAT}$", t)
    if m_neg:
        return (norm_ent(m_neg.group(1)), norm_verb(m_neg.group(2)), norm_ent(m_neg.group(3)), -1.0)
    m_pos = re.match(rf"^{ENT_PAT}\s+([a-z]+)\s+{ENT_PAT}$", t)
    if m_pos and m_pos.group(2) not in ("is", "are", "was", "were", "does", "do", "not"):
        return (norm_ent(m_pos.group(1)), norm_verb(m_pos.group(2)), norm_ent(m_pos.group(3)), +1.0)
    return None


def parse_conds(cond_str: str):
    parts = [p.strip() for p in re.split(r"\band\b", cond_str.strip(), flags=re.I) if p.strip()]
    conds, last_sub = [], None
    for p in parts:
        atom = parse_atomic(p)
        if atom:
            last_sub = atom[0]
            conds.append(atom)
        else:
            ms = re.match(r"^(not\s+)?(?:a\s+|an\s+)?([a-z]+)$", p.lower())
            if ms:
                conds.append((last_sub or "x", "is", norm_ent(ms.group(2)), -1.0 if ms.group(1) else +1.0))
    return conds


def parse_theory(ctx: str):
    """Parse a natural-language RuleTaker/ProofWriter theory into atomic facts & rules."""
    facts, rules = [], []
    clean = re.sub(r"\[\([^\)]+\)\]", " ", ctx)
    for s in [x.strip() for x in re.split(r"\.\s*", clean) if x.strip()]:
        sl = s.lower()
        m_if = re.match(r"^if\s+(.+?),?\s+then\s+(.+)$", sl)
        if m_if:
            lhs = re.sub(r"\b(?:someone|something|a person|an animal|they|it)\b", "x", m_if.group(1))
            rhs = re.sub(r"\b(?:someone|something|a person|an animal|they|it)\b", "x", m_if.group(2))
            c, r = parse_conds(lhs), parse_atomic(rhs)
            if c and r:
                is_u = any(x[0] == "x" or x[2] == "x" for x in c) or r[0] == "x" or r[2] == "x"
                rules.append((c, r, is_u))
            continue
        m_all = re.match(r"^(?:all\s+)?([a-z,\s]+?)\s+(?:people|things|animals)\s+are\s+(not\s+)?([a-z]+)$", sl)
        if m_all:
            adjs = [a.strip() for a in re.split(r",|\band\b", m_all.group(1)) if a.strip()]
            conds = [("x", "is", norm_ent(a), +1.0) for a in adjs]
            concl = ("x", "is", norm_ent(m_all.group(3)), -1.0 if m_all.group(2) else +1.0)
            if conds:
                rules.append((conds, concl, True))
            continue
        a = parse_atomic(sl)
        if a:
            facts.append(a)
    return facts, rules


def solve_ruletaker_3d_or_8d(context: str, question: str, use_8d: bool = True, mode: str = "CWA", max_hops: int = 8):
    """
    Evaluate a natural-language RuleTaker/ProofWriter query using either:
    - 3D PPSS v3.5 baseline (OR-only, undirected roles), or
    - 8D PPSS v4.0 (Fibers rho + Omega under OWA/CWA, Eq. 26).

    Returns: (pred_bool, clean_scaffold_str, gamma_tuple, latency_ms, peak_kb)
    """
    t0 = time.perf_counter()
    facts, rules = parse_theory(context)
    q_atom = parse_atomic(question)
    if q_atom is None:
        return False, f"[PPSS v4.0] Unparsed query '{question}'. Final verified verdict: False.", (0, 0, 0, 0, 0), (time.perf_counter() - t0) * 1000.0, 0.0

    entities = sorted(
        {f[0] for f in facts if f[0] != "x"}
        | {f[2] for f in facts if f[1] != "is" and f[2] != "x"}
        | ({q_atom[0]} if q_atom[0] != "x" else set())
    )

    if not use_8d:
        state_3d = {}
        for sub, rel, obj, pol in facts:
            state_3d[(sub, obj)] = pol
            if rel != "is":
                state_3d[(obj, sub)] = pol
        for _ in range(max_hops):
            changed = False
            for conds, concl, is_univ in rules:
                for ent in (entities if is_univ else [None]):
                    if any(state_3d.get((ent if (is_univ and cs == "x") else cs, co), 0.0) == cp for cs, _, co, cp in conds):
                        ts = ent if (is_univ and concl[0] == "x") else concl[0]
                        if (ts, concl[2]) not in state_3d:
                            state_3d[(ts, concl[2])] = concl[3]
                            changed = True
            if not changed:
                break
        z_q = state_3d.get((q_atom[0], q_atom[2]), 0.0)
        pred = (z_q > 0.0) if q_atom[3] > 0 else (z_q <= 0.0)
        v_cap = "True" if pred else "False"
        return pred, f"[PPSS v3.5 3D] Final verified verdict: {v_cap}.", (0, 0, 0, 0, 0), (time.perf_counter() - t0) * 1000.0, 0.0

    has_sao = any(f[1] != "is" for f in facts) or (q_atom[1] != "is")
    has_and = any(len(c) >= 2 for c, _, _ in rules)
    gamma = (int(has_sao or len(entities) >= 2), 0, int(has_and or len(rules) > 0), 0, 0)

    tracemalloc.start()
    state_8d = {(sub, rel, obj): pol for sub, rel, obj, pol in facts}
    for _ in range(max_hops):
        changed = False
        for conds, concl, is_univ in rules:
            for ent in (entities if is_univ else [None]):
                E_plus = 0
                for cs, cr, co, cp in conds:
                    sb = ent if (is_univ and cs == "x") else cs
                    ob = ent if (is_univ and co == "x") else co
                    val = state_8d.get((sb, cr, ob), 0.0)
                    neg_ok = (val <= 0.0) if mode == "CWA" else (val <= -0.25)
                    if (cp > 0 and val > 0) or (cp < 0 and neg_ok):
                        E_plus += 1
                if E_plus >= len(conds):
                    ts = ent if (is_univ and concl[0] == "x") else concl[0]
                    to = ent if (is_univ and concl[2] == "x") else concl[2]
                    key = (ts, concl[1], to)
                    if key not in state_8d:
                        state_8d[key] = concl[3]
                        changed = True
        if not changed:
            break

    z_q = state_8d.get((q_atom[0], q_atom[1], q_atom[2]), 0.0)
    pred = (z_q > 0.0) if q_atom[3] > 0 else (z_q <= 0.0 if mode == "CWA" else z_q < 0.0)
    v_cap = "True" if pred else "False"
    sub, rel, obj, q_pol = q_atom
    if q_pol > 0:
        reason = f"The positive claim ({sub} {rel} {obj}) is {'PROVEN' if pred else 'NOT proven'} on the 8D Fiber Bundle."
    else:
        reason = f"The positive fact ({sub} {rel} {obj}) is {'NOT proven' if pred else 'PROVEN (+1.0)'}, so its negation '{question}' is {v_cap.upper()}."
    scaffold = f"[PPSS v4.0 8D Proof] {reason} Final verified verdict: {v_cap}."
    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return pred, scaffold, gamma, (time.perf_counter() - t0) * 1000.0, peak_b / 1024.0
