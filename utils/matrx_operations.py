"""Backward-compatible shim for utils.matrix_operations."""

from .matrix_operations import cumulative_variance, prepare_matrix

__all__ = ["prepare_matrix", "cumulative_variance"]
