"""Central logging configuration for Spectral Learning."""

from __future__ import annotations

import logging
import re
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional


APPLICATION_LOGGER = "spectral_learning.application"
ERROR_LOGGER = "spectral_learning.error"
_LOG_FORMAT = (
    "%(asctime)s | %(levelname)s | %(name)s | "
    "%(filename)s:%(lineno)d | %(funcName)s | %(message)s"
)


def _build_handler(
    path: Path,
    level: int,
    formatter: logging.Formatter,
) -> RotatingFileHandler:
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        path,
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    handler.setLevel(level)
    handler.setFormatter(formatter)
    handler.addFilter(RedactingFilter())
    return handler


def configure_logging(
    log_dir: Optional[Path | str] = None,
    level: int = logging.INFO,
) -> tuple[logging.Logger, logging.Logger]:
    """Configure application and error loggers once and return them.

    Existing handlers are reused so repeated calls do not duplicate log output.
    """
    project_root = Path(__file__).resolve().parent.parent
    logs_directory = Path(log_dir) if log_dir is not None else project_root / "logs"
    logs_directory.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(_LOG_FORMAT)
    application_logger = logging.getLogger(APPLICATION_LOGGER)
    error_logger = logging.getLogger(ERROR_LOGGER)

    application_logger.setLevel(level)
    error_logger.setLevel(logging.DEBUG)
    application_logger.propagate = False
    error_logger.propagate = False

    for logger in (application_logger, error_logger):
        owned_handlers = [
            handler for handler in logger.handlers
            if getattr(handler, "_spectral_learning_owned", False)
        ]
        for handler in owned_handlers:
            logger.removeHandler(handler)
            handler.close()

    application_handler = _build_handler(
        logs_directory / "application.log", level, formatter
    )
    application_handler._spectral_learning_owned = True
    application_console = logging.StreamHandler()
    application_console.setLevel(level)
    application_console.setFormatter(formatter)
    application_console.addFilter(RedactingFilter())
    application_console._spectral_learning_owned = True
    application_logger.addHandler(application_handler)
    application_logger.addHandler(application_console)

    error_handler = _build_handler(
        logs_directory / "errors.log", logging.ERROR, formatter
    )
    error_handler._spectral_learning_owned = True
    error_console = logging.StreamHandler()
    error_console.setLevel(logging.ERROR)
    error_console.setFormatter(formatter)
    error_console.addFilter(RedactingFilter())
    error_console._spectral_learning_owned = True
    error_logger.addHandler(error_handler)
    error_logger.addHandler(error_console)

    return application_logger, error_logger


def get_application_logger() -> logging.Logger:
    """Return the application logger, configuring it only when needed."""
    logger = logging.getLogger(APPLICATION_LOGGER)
    if not logger.handlers:
        return configure_logging()[0]
    return logger


def get_error_logger() -> logging.Logger:
    """Return the error logger, configuring it only when needed."""
    logger = logging.getLogger(ERROR_LOGGER)
    if not logger.handlers:
        return configure_logging()[1]
    return logger


_SENSITIVE_PATTERN = re.compile(
    r"(?i)(password|passwd|secret|token|api_key|authorization)"
    r"\s*[:=]\s*[\w.-]+"
)


class RedactingFilter(logging.Filter):
    """Redact likely secrets from log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = _SENSITIVE_PATTERN.sub(r"\1=[REDACTED]", str(record.msg))
        if record.args:
            record.args = tuple(record.args)
        # Filter traceback information
        if hasattr(record, 'exc_info') and record.exc_info:
            record.exc_text = RedactingFilter._redact_traceback(record.exc_info)
        return True

    @staticmethod
    def _redact_traceback(exc_info) -> str:
        """Redact sensitive information from traceback."""
        tb_lines = traceback.format_exception(*exc_info)
        redacted_lines = [
            _SENSITIVE_PATTERN.sub(r"\1=[REDACTED]", line) for line in tb_lines
        ]
        return ''.join(redacted_lines)
