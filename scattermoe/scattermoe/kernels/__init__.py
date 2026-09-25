"""Triton kernels of ScatterMoE (vendored). See ops.py for the kernel this folder edits.

Usage:
    from scattermoe.kernels import ops
    y = ops.scatter2scatter(X=x, W=w, k=k, sorted_expert_idxs=se, sorted_scattered_idxs=ss)
"""

from . import ops

__all__ = ["ops"]