"""Reusable matrix preparation and variance utilities."""

import numpy as np

from .errors import MatrixOperationError


def prepare_matrix(data: object) -> np.ndarray:
    """Convert data to a finite float matrix and standardize each feature."""
    try:
        matrix = np.asarray(data, dtype=float)
    except (TypeError, ValueError) as error:
        raise MatrixOperationError(
            "Matrix must contain numeric values",
            details={"operation": "prepare_matrix"},
        ) from error

    if matrix.ndim != 2:
        raise MatrixOperationError(
            "Matrix must be two-dimensional",
            details={"dimension_count": matrix.ndim},
        )
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise MatrixOperationError("Matrix cannot be empty")
    if not np.isfinite(matrix).all():
        raise MatrixOperationError(
            "Matrix contains NaN or infinite values",
            details={"operation": "prepare_matrix"},
        )

    means = np.mean(matrix, axis=0)
    variances = np.sum((matrix - means) ** 2, axis=0) / matrix.shape[0]
    standard_deviations = np.sqrt(variances)
    standard_deviations[standard_deviations == 0] = 1.0
    return (matrix - means) / standard_deviations


def cumulative_variance(explained_variance: object) -> np.ndarray:
    """Return cumulative explained variance for component selection plots."""
    ratios = np.asarray(explained_variance, dtype=float)
    if ratios.ndim != 1:
        raise MatrixOperationError(
            "Explained variance must be a one-dimensional array"
        )
    if ratios.size == 0:
        raise MatrixOperationError("Explained variance cannot be empty")
    return np.cumsum(ratios)
