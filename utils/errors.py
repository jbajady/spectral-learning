"""Central exception hierarchy and global error handling utilities."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import re
from typing import Any

from .logging_config import get_error_logger


_SENSITIVE_KEYS = {
    "password", "passwd", "secret", "token", "api_key",
    "apikey", "authorization", "cookie",
}



class SpectralLearningError(Exception):
    """Base exception for all project-specific errors."""

    default_error_code = "SPECTRAL_LEARNING_ERROR"

    def __init__(
        self,
        message: str,
        error_code: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code or self.default_error_code
        self.details = self._sanitize_details(details)

    @staticmethod
    def _sanitize_details(details: Mapping[str, Any] | None) -> dict[str, Any]:
        if details is None:
            return {}
        safe_details = deepcopy(dict(details))
        for key in list(safe_details):
            if str(key).lower() in _SENSITIVE_KEYS:
                safe_details[key] = "[REDACTED]"
        return safe_details


class DataLoadingError(SpectralLearningError, ValueError):
    """Raised when datasets cannot be loaded or prepared."""

    default_error_code = "DATA_LOADING_ERROR"


class MatrixOperationError(SpectralLearningError, ValueError):
    """Raised when matrix preparation or transformation fails."""

    default_error_code = "MATRIX_OPERATION_ERROR"


class PCAError(SpectralLearningError, ValueError):
    """Raised when PCA input or computation fails."""

    default_error_code = "PCA_ERROR"


class SVDError(SpectralLearningError, ValueError):
    """Raised when SVD input or computation fails."""

    default_error_code = "SVD_ERROR"


class ClusteringError(SpectralLearningError, ValueError):
    """Raised when clustering cannot be performed."""

    default_error_code = "CLUSTERING_ERROR"


class VisualizationError(SpectralLearningError, RuntimeError):
    """Raised when visualization generation fails."""

    default_error_code = "VISUALIZATION_ERROR"


def handle_error(error: BaseException) -> dict[str, Any]:
    """Log an exception and return a safe, structured application response."""
    error_logger = get_error_logger()

    if isinstance(error, SpectralLearningError):
        response = {
            "status": "error",
            "error_type": type(error).__name__,
            "error_code": error.error_code,
            "message": error.message,
            "details": error.details,
        }
        error_logger.error(
            "Project error: %s (%s)",
            error.error_code,
            error.message,
            exc_info=(type(error), error, error.__traceback__),
        )
        return response

    error_logger.critical(
        "Unexpected application failure",
        exc_info=(type(error), error, error.__traceback__),
    )
    return {
        "status": "error",
        "error_type": type(error).__name__,
        "error_code": "UNEXPECTED_ERROR",
        "message": "An unexpected application error occurred.",
        "details": {},
    }
