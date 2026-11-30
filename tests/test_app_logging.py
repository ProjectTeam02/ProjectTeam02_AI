from __future__ import annotations

import io
import logging

import app.core.logging as app_logging
from app.core.config import Settings, get_settings
from app.core.logging import APP_LOGGER, configure_logging


def test_app_import_enables_tutor_latency_info_logs():
    import app.main  # noqa: F401  - importing the app must configure logging

    logger = logging.getLogger("app.services.tutor_service")
    assert logger.isEnabledFor(logging.INFO)
    handlers = [
        h
        for h in logging.getLogger(APP_LOGGER).handlers
        if h.get_name() == "leren-app-stdout"
    ]
    assert len(handlers) == 1


def test_configure_logging_is_idempotent_and_writes_info(monkeypatch):
    logger = configure_logging()
    configure_logging()
    handlers = [h for h in logger.handlers if h.get_name() == "leren-app-stdout"]
    assert len(handlers) == 1
    stream = io.StringIO()
    monkeypatch.setattr(handlers[0], "stream", stream)
    tutor_logger = logging.getLogger("app.services.tutor_service")
    tutor_logger.info('tutor_latency {"event":"tutor_latency"}')
    assert "tutor_latency" in stream.getvalue()
    assert logger.propagate is False


def test_log_level_env_and_invalid_value(monkeypatch):
    # LOG_LEVEL is read through the cached Settings, so clear it per value.
    try:
        monkeypatch.setenv("LOG_LEVEL", "warning")
        get_settings.cache_clear()
        assert configure_logging().level == logging.WARNING
        monkeypatch.setenv("LOG_LEVEL", "not-a-level")
        get_settings.cache_clear()
        assert configure_logging().level == logging.INFO
    finally:
        monkeypatch.delenv("LOG_LEVEL", raising=False)
        get_settings.cache_clear()
        configure_logging()


def test_log_level_defaults_to_info_in_settings(monkeypatch):
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    assert Settings(_env_file=None).log_level == "INFO"


def test_configure_logging_reads_level_from_settings(monkeypatch):
    monkeypatch.setattr(
        app_logging,
        "get_settings",
        lambda: Settings(_env_file=None, log_level="ERROR"),
    )
    try:
        assert configure_logging().level == logging.ERROR
        # An explicit argument still wins over Settings.
        assert configure_logging("debug").level == logging.DEBUG
    finally:
        monkeypatch.undo()
        configure_logging()
