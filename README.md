<div align="center">

# Polar-Prism Semantic Space (PPSS)

**A 36 MB White-Box Geometric Reasoning Core (`v3.5` 3D Polar Prism + `v4.0` Gated 3D+5D Local Fiber Bundle)**  
*Auditable Multi-Hop Inference • Rehearsal-Free Continual Learning • Hybrid Neuro-Symbolic ("Brain–Mouth") Decoupling*

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Core VRAM](https://img.shields.io/badge/Core%20VRAM-36.04%20MB-0F766E)](#empirical-results-nvidia-tesla-t4)
[![bAbI Accuracy](https://img.shields.io/badge/bAbI%20(T15%2BT9)-100.0%25-2563EB)](#2-head-to-head--hybrid-brainmouth-on-babi-100-queries-task-15--task-9)
[![RuleTaker 8D](https://img.shields.io/badge/RuleTaker%208D%20v4.0-85.0%25-059669)](#3-external-natural-language-benchmark-tasksourceruletaker-ppss-v40)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

[Research Paper (11 pp.)](papers/PPSSResearchPaper.pdf) • [Full Theoretical Specification (31 pp.)](papers/PPSSSpecificationEN.pdf) • [30-Second Quickstart](#30-second-quickstart) • [Benchmarks](#empirical-results-nvidia-tesla-t4)

</div>

---

## Geometric Architecture

### 1. Persistent 3D Base Prism — PPSS v3.5 ($\mathcal{B}_3$)

Every concept $A \in \mathcal{V}$ lives in explicit cylindrical polar coordinates ($O(N)$ memory, **36.04 MB** peak CUDA VRAM on 20 Newsgroups):

$$\mathbf{x}_A = (\theta_A, D_A, L_A;\; z_A) \in [-\pi, \pi) \times [0, 1] \times [L_{\min}, L_0] \times [-1, +1]$$

<p align="center">
  <img src="assets/fig_3d_polar_prism.png" alt="Continuous 3D Polar Prism (Architecture B)" width="88%">
</p>

- **Topic Angle $\theta_A$:** Self-organizes into disjoint topical sectors via locked symmetric $0.5$ attraction, C9 global co-occurrence $z$-score repulsion ($\pm 5$), and GPU 1D circular `searchsorted` ($0.199\text{ ms}$ at $N = 10\text{k}$, $0.235\text{ ms}$ at $N = 100\text{k}$).
- **Radial Abstraction Depth $D_A$:** Topic entropy $H(A)$ maps leaf terms to the outer rim ($D \to 0$) and cross-topic bridges to the interference core ($D > 0.70$).
- **Epistemic Uncertainty $L_A(n_A)$:** Decays monotonically with reinforcement count, governing occupied span $L_{\text{occ}}$, $L_u^{-1}$-weighted inference, and rehearsal-free continual locking ($\eta_{\text{eff}} = \eta \cdot L_A$, pillar drift $\Delta\theta = 0.00270\text{ rad} \approx 0.15^\circ$, $\Delta z = 0.00000$).
- **Continuous Polarity Height $z_A = \Pi(A)$:** Orthogonal stance/truth axis supporting exact negation reflection ($z' = -\eta_{\text{neg}} z$) and contrast-clause height inversion ($z(c_2) = -z(c_1)$).
- **3-Axis Selective Ray Gate & Closure Decoding:** Multi-hop illumination over directed Hebbian-decay traces $W_{uv}$ with **0.000000** cross-topic / opposite-polarity leakage and 1-to-1 white-box CoT trajectory readout.

### 2. On-Demand 8D Gated Local Fiber Bundle — PPSS v4.0 ($\mathcal{M}_8$, Algorithm 1)

$$\mathcal{M}_8 = \mathcal{B}_3(\theta, D, L; z) \;\oplus_{\Gamma}\; \mathcal{F}_5(\rho, \tau, \Omega, \kappa, \mu), \qquad \Gamma \in \{0, 1\}^5$$

<p align="center">
  <img src="assets/fig_8d_fiber_bundle.png" alt="PPSS v4.0 Gated 3D+5D Local Fiber Bundle Architecture" width="88%">
</p>

Five transient scratchpad fibers allocate **strictly over the illuminated subgraph $\mathcal{V}_{\text{lit}}$** ($< 10\text{ KB}$ RAM in benchmarks) only when triggered by $\Gamma$, reducing **identically to 3D** when $\Gamma = \mathbf{0}$ (Theorem 1):
- **Fiber 4 ($\rho$):** Subject–Action–Object (S–A–O) role phase ($\pm\pi/3, 0$) and event-scoped negation.
- **Fiber 5 ($\tau$):** Causal temporal order and exclusive state-slot overwrite (archiving superseded states to $z \to 0$).
- **Fiber 6 ($\Omega$):** Combinatorial `OR`, `AND`, and `UNLESS` veto gates at the interference core (supporting `OWA` and `CWA`).
- **Fiber 7 ($\kappa$):** Read-only counterfactual sandbox (`do(...)` with write-lock $\Delta W^{\text{eff}} = \Delta W \cdot \mathbb{I}[\kappa = 1]$).
- **Fiber 8 ($\mu$):** Log-normalized quantitative magnitude and criticality threshold gate $G_\mu$.

---

## Empirical Results (NVIDIA Tesla T4)

<p align="center">
  <img src="assets/fig_benchmarks.png" alt="PPSS Empirical Benchmarks across bAbI, 400-Query v4.0 Diagnostics, and External RuleTaker" width="96%">
</p>

### 1. Unsupervised Representation & Cross-Lingual Validation (8 Seeds)

| Benchmark | Metric | PPSS Result | Notes |
| :--- | :--- | :---: | :--- |
| **UIT-VSFC (Vietnamese)** | Unsupervised Stance AUC | **0.8493** | Zero labels; `+0.0404` with `pyvi` compounds ($z = +13.25$, 8/8) |
| **UIT-VSFC (Vietnamese)** | Hybrid Bsq OOD $\Delta\text{NLL}$ | **$-0.0075$** | Beats base-shuffle & sign-flip controls (8/8 seeds) |
| **AG News (English)** | Base-Plane 4-Topic ARI | **0.112** | Spontaneous C9 clustering (8/8 seeds vs. 0.000 shuffled) |
| **AG News (English)** | Radial Depth $D_A$ Partial $r$ | **0.4679** | Tracks held-out topic breadth ($z = +9.06$, 8/8 seeds) |
| **20 Newsgroups (CUDA)** | Training Speed & VRAM | **1.209 ms/ep** | **36.04 MB** peak VRAM; pillar drift $\Delta\theta = 0.00270\text{ rad}$ ($\sim 0.15^\circ$) |
| **Stage-2 CoT Audit** | Trajectory EM / Stance / Topic | **100.0%** | Across 8 seeds (384 chains) vs. PPMI Walk (25.8% EM) |

### 2. Head-to-Head & Hybrid "Brain–Mouth" on bAbI (100 Queries: Task 15 + Task 9)

| System Configuration | Task 15 (Ded.) | Task 9 (Neg.) | Average | Latency / Query | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PPSS v3.5 (Prism Core)** | **100.0%** | **100.0%** | **100.0%** | **0.158 ms** | **0.5 MB** |
| GraphRAG (KG + PPR) | 88.0% | 76.0% | 82.0% | 7.411 ms | 0.5 MB |
| Qwen2.5-1.5B (Standalone) | 32.0% | 80.0% | 56.0% | 207.17 ms | 2,962.3 MB |
| PPSS v3.5 + Qwen (Loose Prompt) | 92.0% | 90.0% | 91.0% | 183.00 ms | 2,962.3 MB |
| **PPSS v3.5 + Qwen (Tightened v3.5)** | **100.0%** | **100.0%** | **100.0%** | **92.61 ms (2.24×)** | **2,962.3 MB** |

### 3. Controlled 8D Fiber Diagnostics (400 Queries, Table 5 / Table 13)

| Diagnostic Category (100 Queries Each) | 3D PPSS v3.5 | 8D PPSS v4.0 | Gain | Peak Scratchpad |
| :--- | :---: | :---: | :---: | :---: |
| Standard 3D Inference ($\Gamma = \mathbf{0}$) | 100.0% | **100.0%** | $+0.0\%$ | 0.00 KB |
| Role + Temporal + Scoped Negation ($\rho, \tau$) | 18.0% | **100.0%** | **+82.0%** | $\le 1.31$ KB |
| Combinatorial `AND`/`UNLESS` + Quantitative ($\Omega, \mu$) | 5.0% | **100.0%** | **+95.0%** | $\le 1.31$ KB |
| Counterfactual Sandbox (`do(...)`, $\kappa = 0$) | 41.0% | **100.0%** | **+59.0%** | $\le 1.31$ KB (write-lock $\max \lVert \Delta W \rVert = 0$) |

### 4. External Natural-Language Benchmark: `tasksource/ruletaker` (PPSS v4.0)

| System Configuration | Accuracy | Gain vs. Baseline | Latency / Query | Memory / VRAM |
| :--- | :---: | :---: | :---: | :---: |
| 3D PPSS v3.5 (200 Depth 0–1) | 74.0% | Baseline (3D) | 0.246 ms | 0.00 KB |
| **8D PPSS v4.0 (200 Depth 0–1)** | **85.0%** | **+11.0% vs 3D** | **0.406 ms** | **0.97 KB RAM** |
| **8D PPSS v4.0 (100 Balanced 50/50)** | **81.0%** | **+20.0% vs SLM** | **2.605 ms** | **9.3 KB RAM** |
| Qwen2.5-1.5B (Standalone, 100 Bal.) | 61.0% | Baseline (SLM) | 87.29 ms | 2,974.2 MB VRAM |
| 8D PPSS v4.0 + Qwen (Hybrid Loose) | 59.0% | $-2.0\%$ | 97.46 ms | 2,974.2 MB VRAM |
| **8D PPSS v4.0 + Qwen (Hybrid Tight)** | **81.0%** | **+20.0% vs SLM** | **42.21 ms (2.07×)** | **2,974.2 MB VRAM** |

---

## Local

```bash

git clone https://github.com/Vumb-VibeCoder/Polar-Prism-Semantic-Space.git
cd Polar-Prism-Semantic-Space
pip install -r requirements.txt

# 1. Run 3D v3.5 + 8D v4.0 + Natural-Language RuleTaker demo (~1 second, pure NumPy)
python quickstart.py

# 2. Reproduce 400-query PPSS v4.0 Controlled Diagnostic Suite (Table 5 / Table 13)
python benchmarks/bench_v4_diagnostics.py

# 3. Reproduce bAbI Task 15 & Task 9 (add --with-slm on GPU to include Qwen2.5-1.5B)
python benchmarks/bench_babi.py

# 4. Reproduce external HuggingFace tasksource/ruletaker (add --with-slm on GPU)
python benchmarks/bench_ruletaker.py

```
## Google colab

```bash
!git clone https://github.com/Vumb-VibeCoder/Polar-Prism-Semantic-Space.git
%cd Polar-Prism-Semantic-Space

%pip install -q -r requirements.txt

!python quickstart.py
!python benchmarks/bench_v4_diagnostics.py
!python benchmarks/bench_babi.py
!python benchmarks/bench_ruletaker.py
```
---

## Repository Structure

```text
ppss/
├── README.md
├── LICENSE
├── requirements.txt
├── quickstart.py                   # 30-second runnable demo (v3.5 + v4.0)
├── assets/
│   ├── fig_3d_polar_prism.png      # Architecture B: Continuous 3D Polar Prism (Figure 2)
│   ├── fig_8d_fiber_bundle.png     # PPSS v4.0 Gated 3D+5D Local Fiber Bundle (Figure 3)
│   └── fig_benchmarks.png          # Multi-panel empirical benchmark summary
├── ppss_core/
│   ├── __init__.py
│   ├── prism_3d.py                 # 3D Polar-Prism Core (v3.5, Eqs. 1–21)
│   ├── fiber_bundle_8d.py          # 8D Gated Local Fiber Bundle (v4.0, Algorithm 1)
│   ├── nl_parser.py                # Automatic NL clause/rule parser & CWA/OWA solver
│   └── hybrid_slm.py               # Brain-Mouth Hybrid SLM & 1-Pass Constrained Logit
├── benchmarks/
│   ├── bench_v4_diagnostics.py     # 400-query v4.0 diagnostic suite + Worked Examples
│   ├── bench_babi.py               # bAbI Task 15 & Task 9 (PPSS vs GraphRAG vs Qwen2.5-1.5B)
│   └── bench_ruletaker.py          # External tasksource/ruletaker (3D vs 8D vs Qwen2.5-1.5B)
└── papers/
    ├── PPSSResearchPaper.pdf       # Technical Research Report (11 pages, arXiv/IEEE format)
    └── PPSSSpecificationEN.pdf     # Full Theoretical Specification (31 pages)
```

## Citation

```bibtex
@techreport{asa2026ppss,
  title   = {Polar-Prism Semantic Space (PPSS): A 36 MB White-Box Geometric Reasoning Core for Auditable Multi-Hop Inference and Hybrid Neuro-Symbolic Decoupling},
  author  = {Asa},
  year    = {2026},
  month   = dec,
  note    = {Technical Research Report (11 pp.) and Theoretical Specification v4.0 (31 pp.)}
}
```

## License

Released under the [MIT License](LICENSE).
