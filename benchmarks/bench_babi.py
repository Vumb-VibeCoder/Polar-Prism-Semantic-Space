"""
Reproduces Table 2, Table 3, and Table 4 (Part A) of PPSSResearchPaper.pdf:
Head-to-Head bAbI Benchmark (50 Task 15 Deduction + 50 Task 9 Negation = 100 Queries):
- PPSS v3.5 (Prism Core)
- GraphRAG Baseline (KG + Personalized PageRank, with pure-NumPy fallback if networkx is absent)
- Optional (--with-slm): Qwen2.5-1.5B-Instruct (Standalone, Hybrid Loose, Hybrid Tightened v3.5)

Usage:
    python benchmarks/bench_babi.py
    python benchmarks/bench_babi.py --with-slm
"""

import argparse
import os
import re
import sys
import time
import random
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

PLURAL_TO_SING = {"mice": "mouse", "cats": "cat", "wolves": "wolf", "sheep": "sheep"}


def norm_noun(w: str) -> str:
    w = w.lower().strip(".,?!")
    return PLURAL_TO_SING.get(w, w)


def load_babi_100(n_each: int = 50):
    t15, t9 = [], []
    rng = random.Random(2026)
    names = ["Gertrude", "Jessica", "Emily", "Winona", "Mary", "Sandra", "John", "Daniel"]
    species = [("mouse", "mice"), ("cat", "cats"), ("wolf", "wolves"), ("sheep", "sheep")]
    places = ["bathroom", "bedroom", "hallway", "kitchen", "garden", "office"]

    for _ in range(n_each):
        afraid_map, facts = {}, []
        for sg, pl in species:
            target_sg, target_pl = rng.choice([s for s in species if s[0] != sg])
            afraid_map[sg] = target_sg
            facts.append(f"{pl.capitalize()} are afraid of {target_pl}.")
        chosen = rng.sample(names, 4)
        ent_sp = {}
        for nm in chosen:
            sg, _ = rng.choice(species)
            ent_sp[nm] = sg
            facts.append(f"{nm} is a {sg}.")
        rng.shuffle(facts)
        q_ent = rng.choice(chosen)
        t15.append((" ".join(facts), f"What is {q_ent} afraid of?", afraid_map[ent_sp[q_ent]]))

    for _ in range(n_each):
        facts, state = [], {}
        chosen = rng.sample(names, 3)
        for _ in range(5):
            nm, pl = rng.choice(chosen), rng.choice(places)
            if rng.random() < 0.55:
                facts.append(f"{nm} moved to the {pl}.")
                state[nm] = (pl, True)
            else:
                cur = state[nm][0] if nm in state else pl
                facts.append(f"{nm} is no longer in the {cur}." if rng.random() < 0.5 else f"{nm} is not in the {cur}.")
                state[nm] = (cur, False)
        q_nm = rng.choice(list(state.keys()))
        q_pl, is_in = state[q_nm]
        if rng.random() < 0.35:
            other = rng.choice([p for p in places if p != q_pl])
            t9.append((" ".join(facts), f"Is {q_nm} in the {other}?", "no"))
        else:
            t9.append((" ".join(facts), f"Is {q_nm} in the {q_pl}?", "yes" if is_in else "no"))
    return t15, t9


def ppss_task15(context: str, question: str):
    nodes, edges, rel_map = {}, [], {}

    def gid(w):
        if w not in nodes:
            nodes[w] = len(nodes)
        return nodes[w]

    for sent in re.split(r"\.\s*", context.strip()):
        m1 = re.match(r"(\w+)\s+is\s+a\s+(\w+)", sent, re.I)
        m2 = re.match(r"(\w+)\s+are\s+afraid\s+of\s+(\w+)", sent, re.I)
        if m1:
            u, v = gid(norm_noun(m1.group(1))), gid(norm_noun(m1.group(2)))
            edges.append((u, v)); rel_map[(u, v)] = "is_a"
        elif m2:
            u, v = gid(norm_noun(m2.group(1))), gid(norm_noun(m2.group(2)))
            edges.append((u, v)); rel_map[(u, v)] = "afraid_of"

    N = len(nodes)
    idx2w = {i: w for w, i in nodes.items()}
    W = np.zeros((N, N), dtype=np.float32)
    for u, v in edges:
        W[u, v] = 1.0
    rs = W.sum(axis=1, keepdims=True)
    T = np.divide(W, rs, out=np.zeros_like(W), where=rs > 0)
    qm = re.search(r"What is (\w+) afraid of", question, re.I)
    u0 = nodes[norm_noun(qm.group(1))]
    a0 = np.zeros(N, dtype=np.float32); a0[u0] = 1.0
    a1 = a0 @ T; u1 = int(np.argmax(a1))
    a2 = a1 @ T; u2 = int(np.argmax(a2))
    ans = idx2w[u2]
    scaffold = f"[PPSS 2-Hop Ray CoT] {idx2w[u0]} --({rel_map.get((u0,u1),'link')})--> {idx2w[u1]} --({rel_map.get((u1,u2),'link')})--> {ans}. Final verified verdict: {ans}."
    return ans, scaffold


def ppss_task9(context: str, question: str):
    z_state = {}
    for sent in re.split(r"\.\s*", context.strip()):
        m_pos = re.match(r"(\w+)\s+(?:moved|went|journeyed|travelled)\s+to\s+the\s+(\w+)", sent, re.I)
        m_neg = re.match(r"(\w+)\s+is\s+(?:no longer|not)\s+in\s+the\s+(\w+)", sent, re.I)
        if m_pos:
            ent, pl = norm_noun(m_pos.group(1)), norm_noun(m_pos.group(2))
            for e, p in list(z_state.keys()):
                if e == ent and p != pl:
                    z_state[(e, p)] = -1.0
            z_state[(ent, pl)] = +1.0
        elif m_neg:
            ent, pl = norm_noun(m_neg.group(1)), norm_noun(m_neg.group(2))
            z_state[(ent, pl)] = -1.0 * abs(z_state.get((ent, pl), +1.0))

    qm = re.search(r"Is (\w+) in the (\w+)", question, re.I)
    ent, pl = norm_noun(qm.group(1)), norm_noun(qm.group(2))
    z_val = z_state.get((ent, pl), -1.0)
    ans = "yes" if z_val > 0 else "no"
    scaffold = f"[PPSS Height-Axis State (Eq. 15)] ({ent}, {pl}) has z = {z_val:+.2f}. Final verified verdict: {ans}."
    return ans, scaffold


def _ppr_numpy(edges, src: str, alpha: float = 0.85, max_iter: int = 100):
    """Pure-NumPy Personalized PageRank fallback when networkx is not installed."""
    nodes = {}
    for u, v in edges:
        if u not in nodes: nodes[u] = len(nodes)
        if v not in nodes: nodes[v] = len(nodes)
    if src not in nodes:
        return {}, set()
    N = len(nodes)
    idx2w = {i: w for w, i in nodes.items()}
    A = np.zeros((N, N), dtype=np.float64)
    hop1 = set()
    for u, v in edges:
        A[nodes[u], nodes[v]] = 1.0
        if u == src:
            hop1.add(v)
    row_sums = A.sum(axis=1)
    P = np.zeros_like(A)
    for i in range(N):
        if row_sums[i] > 0:
            P[i] = A[i] / row_sums[i]
        else:
            P[i, nodes[src]] = 1.0
    p = np.zeros(N, dtype=np.float64)
    p[nodes[src]] = 1.0
    r = p.copy()
    for _ in range(max_iter):
        r_new = alpha * (r @ P) + (1.0 - alpha) * p
        if np.abs(r_new - r).sum() < 1e-8:
            r = r_new
            break
        r = r_new
    return {idx2w[i]: float(r[i]) for i in range(N)}, hop1


def run_graphrag(t15, t9):
    try:
        import networkx as nx
    except ImportError:
        nx = None

    t0 = time.perf_counter()
    ok15 = 0
    for c, q, a in t15:
        edges = []
        for s in re.split(r"\.\s*", c.strip()):
            m1 = re.match(r"(\w+)\s+is\s+a\s+(\w+)", s, re.I)
            m2 = re.match(r"(\w+)\s+are\s+afraid\s+of\s+(\w+)", s, re.I)
            if m1: edges.append((norm_noun(m1.group(1)), norm_noun(m1.group(2))))
            elif m2: edges.append((norm_noun(m2.group(1)), norm_noun(m2.group(2))))
        src = norm_noun(re.search(r"What is (\w+) afraid of", q, re.I).group(1))
        if nx is not None:
            G = nx.DiGraph()
            G.add_edges_from(edges)
            pr = nx.pagerank(G, personalization={src: 1.0}, alpha=0.85)
            hop1 = set(G.successors(src))
        else:
            pr, hop1 = _ppr_numpy(edges, src, alpha=0.85)
        cands = {n: sc for n, sc in pr.items() if n != src and n not in hop1}
        ok15 += int((max(cands, key=cands.get) if cands else "") == a)

    ok9 = 0
    for c, q, a in t9:
        undirected_edges = set()
        for s in re.split(r"\.\s*", c.strip()):
            m = re.match(r"(\w+)\s+.*?\b(?:to|in)\s+the\s+(\w+)", s, re.I)
            if m:
                u, v = norm_noun(m.group(1)), norm_noun(m.group(2))
                undirected_edges.add((u, v))
                undirected_edges.add((v, u))
        qm = re.search(r"Is (\w+) in the (\w+)", q, re.I)
        pred = "yes" if (norm_noun(qm.group(1)), norm_noun(qm.group(2))) in undirected_edges else "no"
        ok9 += int(pred == a)

    ms = (time.perf_counter() - t0) * 1000.0 / (len(t15) + len(t9))
    return 100.0 * ok15 / len(t15), 100.0 * ok9 / len(t9), ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-slm", action="store_true", help="Also benchmark Qwen2.5-1.5B-Instruct (GPU recommended)")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    args = parser.parse_args()

    t15, t9 = load_babi_100(50)

    t0 = time.perf_counter()
    res15 = [ppss_task15(c, q) for c, q, _ in t15]
    res9 = [ppss_task9(c, q) for c, q, _ in t9]
    ppss_ms = (time.perf_counter() - t0) * 1000.0 / (len(t15) + len(t9))
    p15 = 100.0 * sum(int(p == a) for (p, _), (_, _, a) in zip(res15, t15)) / len(t15)
    p9 = 100.0 * sum(int(p == a) for (p, _), (_, _, a) in zip(res9, t9)) / len(t9)

    g15, g9, gms = run_graphrag(t15, t9)

    print("=== bAbI Benchmark (50 Task 15 Deduction + 50 Task 9 Negation = 100 Queries) ===")
    print(f"{'System':30s} | {'Task 15':9s} | {'Task 9':9s} | {'Average':9s} | {'Latency/q':10s}")
    print("-" * 80)
    print(f"{'PPSS v3.5 (Prism Core)':30s} | {p15:7.1f}%  | {p9:7.1f}%  | {0.5*(p15+p9):7.1f}%  | {ppss_ms:7.3f} ms")
    print(f"{'GraphRAG (KG + PPR)':30s} | {g15:7.1f}%  | {g9:7.1f}%  | {0.5*(g15+g9):7.1f}%  | {gms:7.3f} ms")

    if args.with_slm:
        from ppss_core import HybridSLMInterface

        slm = HybridSLMInterface(args.model_id)
        t0 = time.perf_counter()
        q15 = sum(int(norm_noun(slm.generate_one_word("Reply ONLY ONE lowercase word.", f"Context: {c}\nQuestion: {q}\nAnswer:")) == a) for c, q, a in t15)
        q9 = sum(int(norm_noun(slm.generate_one_word("Reply ONLY ONE lowercase word (yes or no).", f"Context: {c}\nQuestion: {q}\nAnswer:")) == a) for c, q, a in t9)
        q_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
        print(f"{'Qwen2.5-1.5B (Standalone)':30s} | {2*q15:7.1f}%  | {2*q9:7.1f}%  | {q15+q9:7.1f}%  | {q_ms:7.2f} ms")

        t0 = time.perf_counter()
        l15 = sum(int(norm_noun(slm.generate_one_word("Use the PPSS reasoning trace. Reply ONLY ONE lowercase word.", f"Context: {c}\n{sc}\nQuestion: {q}\nAnswer:")) == a) for (c, q, a), (_, sc) in zip(t15, res15))
        l9 = sum(int(norm_noun(slm.generate_one_word("Use the PPSS reasoning trace. Reply ONLY ONE lowercase word (yes or no).", f"Context: {c}\n{sc}\nQuestion: {q}\nAnswer:")) == a) for (c, q, a), (_, sc) in zip(t9, res9))
        l_ms = (time.perf_counter() - t0) * 1000.0 / 100.0 + ppss_ms
        print(f"{'PPSS v3.5 + Qwen (Loose)':30s} | {2*l15:7.1f}%  | {2*l9:7.1f}%  | {l15+l9:7.1f}%  | {l_ms:7.2f} ms")

        t0 = time.perf_counter()
        h15 = sum(int(slm.select_constrained_1pass(q, sc, ["cat", "mouse", "wolf", "sheep"]) == a) for (c, q, a), (_, sc) in zip(t15, res15))
        h9 = sum(int(slm.select_constrained_1pass(q, sc, ["yes", "no"]) == a) for (c, q, a), (_, sc) in zip(t9, res9))
        h_ms = (time.perf_counter() - t0) * 1000.0 / 100.0 + ppss_ms
        print(f"{'PPSS v3.5 + Qwen (Tightened)':30s} | {2*h15:7.1f}%  | {2*h9:7.1f}%  | {h15+h9:7.1f}%  | {h_ms:7.2f} ms")


if __name__ == "__main__":
    main()
