"""Logging setup: readable text for the console, or one JSON object per line.

Structured fields go in ``extra={"fields": {...}}``. Text output appends them
as key=value pairs, JSON output adds them as keys. Inside an API request every
record also carries the request id.
"""

from __future__ import annotations

import contextvars
import json
import logging
import logging.handlers
import os
from datetime import datetime, timezone
from pathlib import Path

from src.config import PROJECT_ROOT  # also loads .env

request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="")

LOG_FORMATS = ("text", "json")
# attributes every LogRecord has; anything else came in through extra=
_STANDARD_ATTRS = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime"}


def fields(**values) -> dict:
    """Shorthand for logger.info("event", extra=fields(a=1, b=2))."""
    return {"fields": values}


def _round(value):
    return round(value, 1) if isinstance(value, float) else value


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id.get()
        return True


class TextFormatter(logging.Formatter):
    def __init__(self) -> None:
        super().__init__("%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")

    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        extra = dict(getattr(record, "fields", None) or {})
        if getattr(record, "request_id", ""):
            extra = {"request_id": record.request_id, **extra}
        if extra:
            line += " | " + " ".join(f"{k}={_text_value(v)}" for k, v in extra.items())
        return line


def _text_value(value) -> str:
    if isinstance(value, dict):
        return "{" + ",".join(f"{k}:{_text_value(v)}" for k, v in value.items()) + "}"
    if isinstance(value, float):
        return f"{value:.1f}"
    return str(value)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if getattr(record, "request_id", ""):
            entry["request_id"] = record.request_id
        for key, value in (getattr(record, "fields", None) or {}).items():
            entry[key] = {k: _round(v) for k, v in value.items()} if isinstance(value, dict) else _round(value)
        # extra= keys passed without the "fields" wrapper (uvicorn and other libraries do this)
        for key, value in vars(record).items():
            if key not in _STANDARD_ATTRS and key not in ("fields", "request_id") and key not in entry:
                entry[key] = value if isinstance(value, (str, int, float, bool, type(None))) else str(value)
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


def setup_logging(
    level: int | str | None = None,
    fmt: str | None = None,
    log_file: str | Path | None = None,
) -> None:
    """Configure the root logger. Unset arguments come from LOG_LEVEL, LOG_FORMAT and LOG_FILE."""
    level = level or os.getenv("LOG_LEVEL", "INFO").upper()
    fmt = (fmt or os.getenv("LOG_FORMAT", "text")).lower()
    if fmt not in LOG_FORMATS:
        raise ValueError(f"LOG_FORMAT must be one of {LOG_FORMATS}, got {fmt!r}")
    if log_file is None:
        log_file = os.getenv("LOG_FILE", "").strip() or None

    formatter = JsonFormatter() if fmt == "json" else TextFormatter()
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        path = Path(log_file)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path.parent.mkdir(parents=True, exist_ok=True)
        # the file is always JSON lines so it can be read back by a script;
        # it rolls over at 5 MB and keeps three old files
        file_handler = logging.handlers.RotatingFileHandler(
            path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(JsonFormatter())
        handlers.append(file_handler)

    for handler in handlers:
        if handler.formatter is None:
            handler.setFormatter(formatter)
        handler.addFilter(_RequestIdFilter())
    logging.basicConfig(level=level, handlers=handlers, force=True)
    # httpx logs every request to Ollama at INFO
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # send uvicorn's messages through the same handlers; its access log is replaced
    # by the API's request log, which also has the duration and request id
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uv = logging.getLogger(name)
        uv.handlers.clear()
        uv.propagate = True
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
