"""
Polar-Prism Semantic Space (PPSS) Core Package.

Implements:
- Architecture B (v3.5): 3D Cylindrical Polar-Prism Core with 3-Axis Selective Ray Gate,
  Hebbian-decay trace memory, closure-aware decoding, and uncertainty-locked continual learning.
- PPSS v4.0: On-demand Gated 3D+5D Local Fiber Bundle (Algorithm 1: Two-Beat Lazy 8D Inference).
- Automatic NL clause/rule parser and Brain-Mouth Hybrid SLM verbalizer interface.
"""

from .prism_3d import PolarPrism3D
from .fiber_bundle_8d import GatedFiberBundle8D
from .nl_parser import (
    norm_ent,
    norm_verb,
    parse_atomic,
    parse_theory,
    solve_ruletaker_3d_or_8d,
)
from .hybrid_slm import HybridSLMInterface

__all__ = [
    "PolarPrism3D",
    "GatedFiberBundle8D",
    "HybridSLMInterface",
    "norm_ent",
    "norm_verb",
    "parse_atomic",
    "parse_theory",
    "solve_ruletaker_3d_or_8d",
]
__version__ = "4.0.0"
