"""ScatterMoE package root (vendored from upstream ScatterMoE v0.3.0, Apache 2.0).

Usage:
    from scattermoe.mlp import GLUMLP
    mlp = GLUMLP(input_size=h, hidden_size=s, num_experts=M, top_k=k)
    y = mlp(x, routing_weights, top_indices)   # x: (N, h); weights and indices: (N, k)

Unchanged from upstream. The local changes are in kernels/ops.py and parallel_experts.py,
as their headers describe.
"""

from .parallel_experts import flatten_sort_count, parallel_linear, ParallelExperts
from . import parallel_experts
from . import kernels
from . import mlp
from . import utils

__all__ = [
    "flatten_sort_count",
    "parallel_linear",
    "ParallelExperts",
    "parallel_experts",
    "kernels",
    "mlp",
    "utils"
]
