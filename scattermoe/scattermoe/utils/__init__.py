"""Helpers that patch Hugging Face MoE blocks with ScatterMoE (vendored, unchanged).

Usage:
    import scattermoe.utils.replace_moe   # patches supported HF MoE classes on import

Not used by the experiments of this folder; kept because scattermoe/__init__.py
imports it.
"""

from . import replace_moe

__all__ = ['replace_moe']