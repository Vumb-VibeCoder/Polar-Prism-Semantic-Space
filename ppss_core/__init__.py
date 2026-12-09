"""
Polar-Prism Semantic Space (PPSS) — Honest 3D & Coupled Torus Core Package.

Implements the empirically verified PPSS distributional geometry:
- C7 function-word filtering (df <= 5% of documents)
- Eq. (1): Locked symmetric 0.5 PPMI sliding attraction
- Eq. (2): C9 global co-occurrence z-score repulsion clipped to [-5, 0]
- Coupled d-Torus Extension (T^2 / T^d): Cross-axis proximity-modulated C9 repulsion
- Eq. (3): Intrinsic knowledge length L_A(n_A) & uniform density cap L_occ
- Eq. (4): Topic-entropy radial depth D_A
- Eq. (9): Unsupervised polarity height z_A = Pi(A) via P90-normalized PPMI
- Eqs. (15)-(16): Local negation reflection (w=2) & contrast-clause sliding
- Eq. (18)-(21): 3-Axis selective ray gate, Hebbian trace, illumination & closure
"""

from .prism_3d import (
    PolarPrism3D,
    build_ppmi_zcooc,
    circ_dist,
    circular_kmeans,
    wrap_angle,
)
from .torus_td import PolarPrismTorus

__all__ = [
    "PolarPrism3D",
    "PolarPrismTorus",
    "build_ppmi_zcooc",
    "circ_dist",
    "circular_kmeans",
    "wrap_angle",
]
__version__ = "3.7.0-honest"
