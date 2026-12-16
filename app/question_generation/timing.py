# 파일 역할: 문제 생성 한 번의 단계별 시간을 재고 안전한 로그 한 줄로 남긴다.
"""Stage timings of one question generation run.

Like ``tutor_latency``, the record holds only numbers, status codes and version
names. Questions, answers, evidence, feedback and error details never enter it.
A stage that did not run is left out instead of being written as zero.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter

import httpx

EVENT = "question_latency"

EVIDENCE_LOOKUP = "evidence_lookup"
EXISTING_LOOKUP = "existing_lookup"
QG = "qg"
CODE_VALIDATION = "code_validation"
QV = "qv"
REVISION = "revision"
# Stages that run once per question in every round.
_ROUND_STAGES = (QV, REVISION)


def _error_status(exc: BaseException) -> str:
    if isinstance(exc, asyncio.CancelledError):
        return "cancelled"
    if isinstance(exc, TimeoutError) or isinstance(
        exc.__cause__, httpx.TimeoutException
    ):
        return "timeout"
    # JSON, schema and contract checks of a model response raise ValueError.
    return "invalid_response" if isinstance(exc, ValueError) else "error"


def _ms(seconds: float) -> int:
    return max(0, round(seconds * 1000))


class StageTimer:
    def __init__(self) -> None:
        self._started = perf_counter()
        self._seconds: dict[str, float] = {}
        self._rounds: dict[str, dict[int, list[float]]] = {}
        self._statuses: dict[str, str] = {}

    @contextmanager
    def stage(self, name: str, round_number: int | None = None) -> Iterator[None]:
        """Time one call of a stage. Repeated calls add up."""
        started = perf_counter()
        status = "ok"
        try:
            yield
        except BaseException as exc:
            status = _error_status(exc)
            raise
        finally:
            elapsed = perf_counter() - started
            self._seconds[name] = self._seconds.get(name, 0.0) + elapsed
            self._statuses[name] = status
            if round_number is not None:
                rounds = self._rounds.setdefault(name, {})
                rounds.setdefault(round_number, []).append(elapsed)

    def fail(self, name: str, status: str) -> None:
        """The stage ran, but its outcome ended the run."""
        self._statuses[name] = status

    def record(self) -> dict[str, object]:
        result: dict[str, object] = {
            "end_to_end_ms": _ms(perf_counter() - self._started),
            **{f"{name}_ms": _ms(value) for name, value in self._seconds.items()},
        }
        for name in _ROUND_STAGES:
            if name in self._rounds:
                # One list per round, one number per call.
                result[f"{name}_rounds_ms"] = [
                    [_ms(value) for value in self._rounds[name][number]]
                    for number in sorted(self._rounds[name])
                ]
        result["stage_statuses"] = {
            f"{name}_ms": status for name, status in self._statuses.items()
        }
        return result


def log_latency(
    logger: logging.Logger,
    timer: StageTimer,
    *,
    request_id: str | None,
    failure_code: str | None,
    question_count: int,
    model_id: str | None,
    prompt_versions: dict[str, str],
) -> None:
    """Emit one machine-readable record per run, in the message itself."""
    payload = {
        "event": EVENT,
        "request_id": request_id,
        "status": "failed" if failure_code else "completed",
        **timer.record(),
        "question_count": question_count,
        "model_id": model_id,
        "prompt_versions": prompt_versions,
    }
    if failure_code:
        payload["failure_code"] = failure_code
    logger.info(
        "%s %s",
        EVENT,
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
    )
