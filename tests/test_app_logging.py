from __future__ import annotations

import io
import logging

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
    monkeypatch.setenv("LOG_LEVEL", "warning")
    assert configure_logging().level == logging.WARNING
    monkeypatch.setenv("LOG_LEVEL", "not-a-level")
    assert configure_logging().level == logging.INFO
    monkeypatch.delenv("LOG_LEVEL")
    configure_logging()
