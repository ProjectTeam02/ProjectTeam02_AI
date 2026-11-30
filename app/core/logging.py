# 파일 역할: 환경 설정, 예외, 로깅 등 애플리케이션 공통 기능을 제공합니다.
"""Application logging.

uvicorn configures only its own loggers, so without this the ``app.*`` INFO
records (for example the ``tutor_latency`` events used for latency/usage
monitoring) are dropped by the root logger's WARNING default. Only the ``app``
namespace is configured so third-party INFO noise is not enabled.
"""

import logging
import sys

from app.core.config import get_settings

APP_LOGGER = "app"
_HANDLER_NAME = "leren-app-stdout"


def configure_logging(level: str | int | None = None) -> logging.Logger:
    """Attach one stdout handler to the ``app`` logger. Safe to call repeatedly.

    Without ``level`` the value comes from ``Settings.log_level`` (``LOG_LEVEL``).
    """
    logger = logging.getLogger(APP_LOGGER)
    resolved = level if level is not None else get_settings().log_level
    if isinstance(resolved, str):
        resolved = logging.getLevelName(resolved.strip().upper())
        if not isinstance(resolved, int):
            resolved = logging.INFO
    logger.setLevel(resolved)
    if not any(getattr(h, "name", None) == _HANDLER_NAME for h in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.set_name(_HANDLER_NAME)
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        )
        logger.addHandler(handler)
    # Avoid duplicate lines if a host process also configures the root logger.
    logger.propagate = False
    return logger
