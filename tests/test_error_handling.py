import logging
from pathlib import Path

import pytest

from models.pca_model import PCA
from models.svd_model import SVD
from utils.errors import (
    DataLoadingError,
    MatrixOperationError,
    PCAError,
    SpectralLearningError,
    SVDError,
    VisualizationError,
    ClusteringError,
    handle_error,
)
from utils.logging_config import configure_logging


@pytest.mark.parametrize(
    ("exception_type", "error_code"),
    [
        (DataLoadingError, "DATA_LOADING_ERROR"),
        (MatrixOperationError, "MATRIX_OPERATION_ERROR"),
        (PCAError, "PCA_ERROR"),
        (SVDError, "SVD_ERROR"),
        (ClusteringError, "CLUSTERING_ERROR"),
        (VisualizationError, "VISUALIZATION_ERROR"),
    ],
)
def test_custom_exceptions_support_codes_and_details(exception_type, error_code):
    error = exception_type(
        "Test failure",
        error_code="CUSTOM_CODE",
        details={"rows": 12, "token": "secret-value"},
    )

    assert isinstance(error, SpectralLearningError)
    assert str(error) == "Test failure"
    assert error.error_code == "CUSTOM_CODE"
    assert error.details["rows"] == 12
    assert error.details["token"] == "[REDACTED]"


def test_custom_exception_default_error_code():
    error = PCAError("Bad PCA input")

    assert error.error_code == "PCA_ERROR"


def test_structured_project_error_response(tmp_path):
    configure_logging(tmp_path)
    error = PCAError(
        "Invalid component count",
        error_code="PCA_COMPONENTS",
        details={"n_components": 0},
    )

    response = handle_error(error)

    assert response == {
        "status": "error",
        "error_type": "PCAError",
        "error_code": "PCA_COMPONENTS",
        "message": "Invalid component count",
        "details": {"n_components": 0},
    }


def test_unexpected_exception_is_classified_safely(tmp_path):
    configure_logging(tmp_path)
    response = handle_error(RuntimeError("Sensitive internal password=abc123"))

    assert response["status"] == "error"
    assert response["error_type"] == "RuntimeError"
    assert response["error_code"] == "UNEXPECTED_ERROR"
    assert response["message"] == "An unexpected application error occurred."
    assert response["details"] == {}
    assert "abc123" not in response["message"]


def test_real_pca_error():
    with pytest.raises(PCAError):
        PCA(n_components=0)


def test_real_svd_error():
    with pytest.raises(SVDError):
        SVD(n_components=-1)


def test_exception_chaining_is_preserved():
    original = ValueError("bad value")

    try:
        raise PCAError("PCA conversion failed") from original
    except PCAError as error:
        assert error.__cause__ is original


def test_error_handler_records_traceback(tmp_path):
    configure_logging(tmp_path)

    try:
        raise PCAError("Traceback test", details={"operation": "fit"})
    except PCAError as error:
        handle_error(error)

    error_log = tmp_path / "errors.log"
    assert error_log.exists()
    content = error_log.read_text(encoding="utf-8")
    assert "PCA_ERROR" in content
    assert "Traceback test" in content
    assert "Traceback (most recent call last)" in content


def test_no_duplicate_log_handlers(tmp_path):
    first_application, first_error = configure_logging(tmp_path)
    second_application, second_error = configure_logging(tmp_path)

    assert first_application is second_application
    assert first_error is second_error

    owned_application = [
        handler for handler in first_application.handlers
        if getattr(handler, "_spectral_learning_owned", False)
    ]
    owned_error = [
        handler for handler in first_error.handlers
        if getattr(handler, "_spectral_learning_owned", False)
    ]
    assert len(owned_application) == 2
    assert len(owned_error) == 2


def test_sensitive_details_are_redacted(tmp_path):
    configure_logging(tmp_path)
    error = PCAError(
        "Authentication-like data was not used",
        details={"token": "top-secret", "api_key": "key-value", "shape": [10, 2]},
    )

    response = handle_error(error)

    assert response["details"]["token"] == "[REDACTED]"
    assert response["details"]["api_key"] == "[REDACTED]"
    assert response["details"]["shape"] == [10, 2]


def test_application_and_error_logs_are_created(tmp_path):
    application, error = configure_logging(tmp_path)
    application.info("Application test")
    error.error("Error test")

    assert (tmp_path / "application.log").exists()
    assert (tmp_path / "errors.log").exists()
