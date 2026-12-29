"""C550 time model. Fixed workload only. No NumPy or timings needed for inference."""
from .model import score, explain

__all__ = ["score", "explain"]
