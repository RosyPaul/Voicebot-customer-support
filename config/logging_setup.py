"""
Centralized logging configuration for VoiceBot.
Sets up structured logging with request tracing support.
"""

import logging
import logging.handlers
import uuid
from contextvars import ContextVar
from pathlib import Path
from typing import Optional

# Context variable for request-level trace ID
request_id_var: ContextVar[str] = ContextVar("request_id", default="no-request")


class RequestIDFilter(logging.Filter):
    """Inject request_id into every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get("no-request")
        return True


def setup_logging(log_dir: str = "logs", log_level: str = "INFO") -> None:
    """Configure root logger with file + console handlers."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(log_dir) / "voicebot.log"

    level = getattr(logging, log_level.upper(), logging.INFO)

    fmt = "%(asctime)s | %(levelname)-8s | %(request_id)s | %(name)s | %(message)s"
    formatter = logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S")

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.addFilter(RequestIDFilter())

    # Rotating file handler (10 MB x 5 backups)
    file_handler = logging.handlers.RotatingFileHandler(
        log_path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    file_handler.addFilter(RequestIDFilter())

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers.clear()
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    logging.getLogger("uvicorn.access").propagate = False


def new_request_id() -> str:
    """Generate a short unique request ID and set it in context."""
    rid = uuid.uuid4().hex[:12]
    request_id_var.set(rid)
    return rid
