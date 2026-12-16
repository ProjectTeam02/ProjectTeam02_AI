"""Offline-first execution of the five-model tutor comparison."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Awaitable, Callable

from openai import APITimeoutError

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    ConfigurationError,
    GenerationError,
    GenerationTimeoutError,
    RetrievalError,
)
from app.model_comparison.catalog import MODEL_SPECS, ModelSpec
from app.model_comparison.contracts import ComparisonCase, ComparisonResult
from app.model_comparison.io import JsonlResultStore
from app.model_comparison.openrouter_catalog import OpenRouterModelMetadata
from app.model_comparison.routing import ROUTING_AUTO, ROUTING_PINNED
from app.model_comparison.timing import TimedLLM, find_timed
from app.rag.generation.answer_generator import (
    TUTOR_PROMPT_VERSION,
    AnswerGenerator,
)
from app.rag.harness import ExecutionHarness
from app.rag.indexing.llm_factory import LLMFactory
from app.rag.memory.context_builder import ContextBuilder
from app.rag.memory.history_manager import HistoryManager
from app.rag.pipeline import MultiTurnRAG
from app.rag.retrieval.query_rewriter import QueryRewriter
from app.rag.retrieval.retriever import InMemoryRetriever, Retriever

logger = logging.getLogger(__name__)

# Live comparison calls always go through the OpenRouter boundary.
LIVE_PROVIDER = "openrouter"
# OpenRouter had no endpoint for the pinned provider with these parameters.
STATUS_CONDITION_NOT_MET = "excluded_condition_not_met"

CACHE_RECORD = "RECORD"
CACHE_AVOID = "AVOID"

SpecKey = tuple[str, str | None]


@dataclass(slots=True)
class _MockResponse:
    text: str
    raw: dict


class _MockLLM:
    """Deterministic no-network LLM used by the CLI's default mode."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.calls = 0

    async def acomplete(self, prompt: str) -> _MockResponse:
        del prompt
        self.calls += 1
        return _MockResponse(
            text="모의 실행입니다. 실제 모델 호출 없이 공통 튜터 경로를 검증했습니다.",
            raw={
                "usage": {
                    "prompt_tokens": 32,
                    "completion_tokens": 18,
                    "total_tokens": 50,
                }
            },
        )


class EvaluationBudgetExceeded(RuntimeError):
    """The explicit evaluation call or cost budget has been exhausted."""


@dataclass(slots=True)
class ComparisonBudget:
    max_calls: int | None = None
    max_cost_usd: float | None = None
    max_retries: int = 0
    min_interval_seconds: float = 0.0
    calls: int = 0
    estimated_cost_usd: float = 0.0
    # Time spent waiting for the call interval. It is not model time, so it is
    # subtracted from latency_ms.
    waited_seconds: float = 0.0
    _last_call_at: float | None = None

    def reserve_call(self) -> None:
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise EvaluationBudgetExceeded("maximum evaluation calls reached")
        self.calls += 1
        self._last_call_at = time.perf_counter()

    async def wait_for_rate_limit(self) -> None:
        """Wait until the next call may start. Call this outside any timeout."""
        if self._last_call_at is None:
            return
        started = time.perf_counter()
        remaining = self.min_interval_seconds - (started - self._last_call_at)
        if remaining > 0:
            await asyncio.sleep(remaining)
            self.waited_seconds += time.perf_counter() - started

    def record_cost(self, cost: float | None) -> None:
        if cost is not None:
            self.estimated_cost_usd += cost

    @property
    def exhausted(self) -> bool:
        return (
            self.max_cost_usd is not None
            and self.estimated_cost_usd >= self.max_cost_usd
        )


@dataclass(frozen=True, slots=True)
class ExperimentBlock:
    """The part of an experiment plan that one invocation runs."""

    plan_sha256: str
    time_block: str
    first_repetition: int
    # Called before every case. It raises when the plan file has changed.
    guard: Callable[[], None]


class _CacheAvoidingLLM:
    """Put a different short value before every prompt so that no provider
    prompt cache can match it. The production prompt is not changed."""

    def __init__(self, inner):
        self.inner = inner
        self.model_id = getattr(inner, "model_id", "unknown")

    async def acomplete(self, prompt: str):
        return await self.inner.acomplete(f"[{uuid.uuid4().hex[:12]}]\n{prompt}")


@dataclass(frozen=True, slots=True)
class _Attempt:
    """What one provider attempt ended with. Observed values only."""

    outcome: str  # "ok", "timeout" or "error"
    ttft_ms: int | None = None
    provider: str | None = None
    status_code: int | None = None


class _BudgetedLLM:
    """Count provider attempts against the budget and keep each one's outcome.

    Retries and the call interval are handled by ``_with_retries``, outside the
    stage timeout, so waiting never turns into model time or into a timeout.
    """

    def __init__(self, inner, budget: ComparisonBudget, *, pinned: bool = False):
        self.inner = inner
        self.pinned = pinned
        self.budget = budget
        self.model_id = getattr(inner, "model_id", "unknown")
        # Provider attempts made through this wrapper, retries included.
        self.calls = 0
        self.first_attempt: _Attempt | None = None
        self.last_attempt: _Attempt | None = None

    @property
    def not_routable(self) -> bool:
        """The pinned provider cannot take this request, so a retry cannot help."""
        last = self.last_attempt
        return self.pinned and last is not None and last.status_code == 404

    def start_case(self) -> None:
        self.first_attempt = self.last_attempt = None

    async def acomplete(self, prompt: str):
        self.last_attempt = None
        self.budget.reserve_call()
        self.calls += 1
        outcome = "error"
        status_code = None
        try:
            response = await self.inner.acomplete(prompt)
            outcome = "ok"
            return response
        except (asyncio.CancelledError, TimeoutError, APITimeoutError):
            # The stage timeout cancels the call.
            outcome = "timeout"
            raise
        except Exception as exc:
            # The pipeline wraps this error, which hides the HTTP status.
            status_code = _provider_status(exc)
            raise
        finally:
            timed = find_timed(self.inner)
            timing = timed.last_timing if timed is not None else None
            self.last_attempt = _Attempt(
                outcome,
                timing.ttft_ms if timing else None,
                timing.response_provider if timing else None,
                status_code,
            )
            self.first_attempt = self.first_attempt or self.last_attempt


async def _with_retries(call: Callable[[], Awaitable], llm):
    """Run ``call`` with the --max-retries bound and the call interval.

    ``call`` applies its own timeout, so the interval is spent outside it. Only
    failed provider attempts are repeated here; a timeout, an exhausted budget
    or an empty answer is left to the caller.
    """
    budget = getattr(llm, "budget", None)
    if budget is None:
        return await call()
    for attempt in range(budget.max_retries + 1):
        await budget.wait_for_rate_limit()
        try:
            return await call()
        except Exception:
            last = llm.last_attempt
            failed = last is not None and last.outcome == "error"
            if not failed or llm.not_routable or attempt >= budget.max_retries:
                raise


class _ComparisonHarness(ExecutionHarness):
    """The pipeline harness with the same limits. Answer generation waits for
    the call interval and applies --max-retries before each stage timeout."""

    def __init__(self, harness: ExecutionHarness, llm):
        super().__init__(harness.timeout_seconds, harness.max_retries)
        self.llm = llm

    async def run(self, contract, operation, trace):
        if contract.name != "answer_generation":
            return await ExecutionHarness.run(self, contract, operation, trace)
        single = ExecutionHarness(self.timeout_seconds)
        for attempt in range(self.max_retries + 1):
            try:
                return await _with_retries(
                    lambda: single.run(contract, operation, trace), self.llm
                )
            except Exception:
                not_routable = getattr(self.llm, "not_routable", False)
                if not_routable or attempt >= self.max_retries:
                    raise


class ModelComparisonRunner:
    """Run identical Multi-turn RAG inputs against each model in the catalog."""

    # Written to rows that fail before a provider call. Subclasses that send a
    # different prompt override it.
    prompt_version = TUTOR_PROMPT_VERSION

    def __init__(
        self,
        settings: Settings | None = None,
        model_specs: tuple[ModelSpec, ...] = MODEL_SPECS,
        llm_builder: Callable[..., object] | None = None,
        top_k: int | None = None,
        model_metadata: dict[str, OpenRouterModelMetadata] | None = None,
        budget: ComparisonBudget | None = None,
        avoid_cache: bool = False,
    ):
        self.avoid_cache = avoid_cache
        self.settings = settings or get_settings()
        self.model_specs = model_specs
        self.llm_builder = llm_builder
        self.top_k = top_k or self.settings.retrieval_top_k
        self.model_metadata = model_metadata or {}
        self.budget = budget

    async def run(
        self,
        cases: list[ComparisonCase],
        output_path: str,
        *,
        execute: bool = False,
        resume: bool = True,
        max_cases: int | None = None,
        run_label: str | None = None,
        repetitions: int = 1,
        run_location: str | None = None,
        experiment: ExperimentBlock | None = None,
    ) -> list[ComparisonResult]:
        """Run the batch sequentially and append each result immediately.

        Models are interleaved: for every repetition and case, each model runs
        once before the next case starts, and the starting model rotates, so a
        slow period of the provider does not fall on one model only.
        ``run_location`` is a label given by the person running the batch; it is
        recorded as given and never inferred.
        """

        if repetitions < 1:
            raise ValueError("repetitions must be at least 1")
        selected_cases = cases[:max_cases] if max_cases is not None else cases
        mode = run_label or ("live" if execute else "mock")
        store = JsonlResultStore(
            output_path, keep_failed_calls=experiment is not None
        )
        results: list[ComparisonResult] = []
        budget = self.budget or ComparisonBudget()
        conditions = _RunConditions(
            run_location=run_location,
            cache_mode=CACHE_AVOID if self.avoid_cache else CACHE_RECORD,
            experiment=experiment,
        )
        first_repetition = experiment.first_repetition if experiment else 1

        generators: dict[SpecKey, AnswerGenerator] = {}
        build_errors: dict[SpecKey, Exception] = {}
        unavailable: set[SpecKey] = set()
        # Pinned providers that OpenRouter could not route to (404).
        unmet: set[SpecKey] = set()
        for spec in self.model_specs:
            metadata = self.model_metadata.get(spec.model_id)
            if execute and metadata is not None and not metadata.available:
                unavailable.add(spec.key)
                continue
            try:
                generators[spec.key] = self._build_generator(
                    spec, execute, budget
                )
            except Exception as exc:
                build_errors[spec.key] = exc
        # Route = the provider setting the generators are built with.
        route = LIVE_PROVIDER if execute else "mock"

        called_models: set[SpecKey] = set()
        for repetition in range(first_repetition, repetitions + 1):
            for case_index, case in enumerate(selected_cases):
                offset = (repetition - 1 + case_index) % max(1, len(self.model_specs))
                ordered = self.model_specs[offset:] + self.model_specs[:offset]
                for spec in ordered:
                    metadata = self.model_metadata.get(spec.model_id)
                    row_conditions = conditions.for_row(
                        repetition=repetition, route=route, spec=spec
                    )
                    if spec.key in unavailable:
                        result = _error_result(
                            case,
                            spec,
                            mode,
                            ConfigurationError(metadata.reason or "model unavailable"),
                            metadata,
                            row_conditions,
                            self.prompt_version,
                        )
                        result.status = "excluded_unavailable_model"
                        store.append(result)
                        results.append(result)
                        continue
                    if resume and store.is_completed(
                        case.case_id, spec.model_id, mode, repetition, spec.key[1]
                    ):
                        continue
                    if spec.key in build_errors:
                        result = _error_result(
                            case,
                            spec,
                            mode,
                            build_errors[spec.key],
                            metadata,
                            row_conditions,
                            self.prompt_version,
                        )
                        store.append(result)
                        results.append(result)
                        continue
                    if spec.key in unmet:
                        result = _error_result(
                            case,
                            spec,
                            mode,
                            ConfigurationError("pinned provider returned 404"),
                            metadata,
                            row_conditions,
                            self.prompt_version,
                        )
                        result.status = STATUS_CONDITION_NOT_MET
                        store.append(result)
                        results.append(result)
                        continue
                    if execute and budget.exhausted:
                        result = _error_result(
                            case,
                            spec,
                            mode,
                            EvaluationBudgetExceeded("maximum evaluation cost reached"),
                            metadata,
                            row_conditions,
                            self.prompt_version,
                        )
                        result.status = "blocked_budget"
                        store.append(result)
                        results.append(result)
                        continue
                    if experiment is not None:
                        experiment.guard()
                    result = await self._run_case(
                        case,
                        spec,
                        generators[spec.key],
                        mode,
                        row_conditions,
                        first_call=spec.key not in called_models,
                    )
                    if result.first_call_for_model is not None:
                        called_models.add(spec.key)
                    budget.record_cost(result.estimated_cost_usd)
                    if spec.provider is not None and result.provider_status == 404:
                        # Do not try another provider or drop a parameter.
                        unmet.add(spec.key)
                        result.status = STATUS_CONDITION_NOT_MET
                    elif execute and budget.exhausted:
                        result.status = "blocked_budget"
                    store.append(result)
                    results.append(result)
        return results

    async def _run_case(
        self,
        case: ComparisonCase,
        spec: ModelSpec,
        generator: AnswerGenerator,
        mode: str,
        conditions: dict | None = None,
        *,
        first_call: bool = True,
    ) -> ComparisonResult:
        conditions = dict(conditions or {})
        conditions["started_at"] = _utc_now()
        clock = _CaseClock(generator.llm)
        usage: dict[str, int | None] = {}
        calls_before = _call_count(generator.llm)
        # The generator is shared across cases. generate() is not called when no
        # evidence is retrieved, so clear its usage first; otherwise the previous
        # case's tokens and cost would be recorded on this row.
        generator.last_usage = None
        generator.last_output_truncated = None
        timed = find_timed(generator.llm)
        if timed is not None:
            timed.reset()
        try:
            history_manager = HistoryManager(
                max_messages=self.settings.history_max_messages,
                max_tokens=self.settings.history_max_tokens,
            )
            history, history_from_seq = history_manager.from_external(
                conversation_id=f"comparison:{case.case_id}",
                user_id="comparison",
                messages=case.history,
                stage_id=case.stage_id,
                concept_id=case.concept_id,
            )
            pipeline = MultiTurnRAG(
                history_manager=history_manager,
                query_rewriter=QueryRewriter(),
                retriever=Retriever(
                    InMemoryRetriever(case.corpus),
                    top_k=self.top_k,
                ),
                context_builder=ContextBuilder(
                    max_tokens=self.settings.context_max_tokens
                ),
                answer_generator=generator,
            )
            pipeline.harness = _ComparisonHarness(pipeline.harness, generator.llm)
            conditions["timeout_ms"] = _limit_ms(
                pipeline.harness.timeout_seconds, self.settings.llm_timeout_seconds
            )
            rag_result = await pipeline.run_external(
                user_id="comparison",
                conversation_id=f"comparison:{case.case_id}",
                message=case.question,
                history=history,
                learning_concept=case.learning_concept,
                incorrect_answer=case.incorrect_answer,
                stage_id=case.stage_id,
                concept_id=case.concept_id,
                concept_codes=case.concept_codes,
                history_from_seq=history_from_seq,
                personalized_context=case.personalized_context,
            )
            usage = _merge_usage(
                generator.last_usage,
                getattr(pipeline.query_rewriter, "last_usage", None),
            )
            latency_ms = clock.elapsed_ms()
            timing = timed.last_timing if timed is not None else None
            status = (
                "mock"
                if mode == "mock"
                else "smoke_ok"
                if mode in {"smoke", "live_smoke"}
                else "ok"
            )
            if not rag_result.retrieved_documents:
                status = "no_evidence"
            return ComparisonResult(
                case_id=case.case_id,
                model_id=spec.model_id,
                mode=mode,
                status=status,
                latency_ms=latency_ms,
                input_hash=case.fingerprint(),
                prompt_version=TUTOR_PROMPT_VERSION,
                answer=rag_result.answer,
                rewritten_query=rag_result.rewritten_query,
                grounding_status="GROUNDED" if rag_result.grounded else "INSUFFICIENT",
                grounding=rag_result.grounding,
                output_truncated=generator.last_output_truncated,
                citations=[
                    {
                        "document_id": item.document_id,
                        "chunk_id": item.chunk_id,
                        "score": item.score,
                    }
                    for item in rag_result.citations
                ],
                usage=usage,
                estimated_cost_usd=_estimate_cost(
                    spec, usage, self.model_metadata.get(spec.model_id)
                ),
                model_metadata=_metadata_dict(self.model_metadata.get(spec.model_id)),
                context_variant=case.context_variant,
                **(timing.row_fields() if timing else {}),
                **_call_conditions(
                    conditions, generator.llm, calls_before, first_call, timing
                ),
            )
        except Exception as exc:
            logger.warning(
                "tutor model comparison case failed",
                extra={
                    "case_id": case.case_id,
                    "model_id": spec.model_id,
                    "error_type": type(exc).__name__,
                },
            )
            return ComparisonResult(
                case_id=case.case_id,
                model_id=spec.model_id,
                mode=mode,
                status="error",
                latency_ms=clock.elapsed_ms(),
                input_hash=case.fingerprint(),
                prompt_version=TUTOR_PROMPT_VERSION,
                usage=usage,
                error_type=type(exc).__name__,
                error_code=_error_code(exc),
                provider_status=_last_status(generator.llm) or _provider_status(exc),
                model_metadata=_metadata_dict(self.model_metadata.get(spec.model_id)),
                context_variant=case.context_variant,
                **_call_conditions(
                    conditions,
                    generator.llm,
                    calls_before,
                    first_call,
                    timed.last_timing if timed is not None else None,
                ),
            )

    def _build_generator(
        self, spec: ModelSpec, execute: bool, budget: ComparisonBudget
    ) -> AnswerGenerator:
        if not execute:
            return AnswerGenerator(llm=_MockLLM(spec.model_id), settings=self.settings)
        model_settings = self.settings.model_copy(
            update={"llm_model": spec.model_id, "llm_provider": LIVE_PROVIDER}
        )
        metadata = self.model_metadata.get(spec.model_id)
        supported_parameters = (
            set(metadata.supported_parameters) if metadata is not None else None
        )
        if self.llm_builder is not None:
            try:
                llm = self.llm_builder(spec, model_settings, supported_parameters)
            except TypeError as exc:
                # Keep compatibility with existing two-argument test adapters.
                try:
                    llm = self.llm_builder(spec, model_settings)
                except TypeError:
                    raise exc
        else:
            llm = self._build_live_llm(spec, model_settings, supported_parameters)
        # TimedLLM records TTFT and generation time per call (evaluation only).
        timed = TimedLLM(llm)
        return AnswerGenerator(
            llm=_BudgetedLLM(
                _CacheAvoidingLLM(timed) if self.avoid_cache else timed,
                budget, pinned=spec.provider is not None
            ),
            settings=model_settings,
        )

    @staticmethod
    def _build_live_llm(
        spec: ModelSpec,
        settings: Settings,
        supported_parameters: set[str] | None = None,
    ):
        llm = LLMFactory(settings).create(supported_parameters)
        # The client retries on its own by default. Those requests would bypass
        # --max-calls and retry_count and add their wait to the measured time,
        # so every retry must go through _BudgetedLLM. LLMFactory is unchanged.
        llm.max_retries = 0
        if spec.provider is not None:
            # AUTO sends no provider object, like production.
            llm.additional_kwargs = {
                **llm.additional_kwargs,
                "extra_body": {"provider": spec.provider.request_body()},
            }
        return llm


@dataclass(slots=True)
class _RunConditions:
    run_location: str | None = None
    cache_mode: str | None = None
    experiment: ExperimentBlock | None = None

    def for_row(self, *, repetition: int, route: str, spec: ModelSpec) -> dict:
        return {
            "repetition": repetition,
            "run_location": self.run_location,
            "route": route,
            "requested_model_id": spec.model_id,
            "routing_mode": ROUTING_PINNED if spec.provider else ROUTING_AUTO,
            "requested_provider": spec.provider.slug if spec.provider else None,
            "requested_provider_name": (
                spec.provider.provider_name if spec.provider else None
            ),
            "cache_mode": self.cache_mode,
            "plan_sha256": self.experiment.plan_sha256 if self.experiment else None,
            "time_block": self.experiment.time_block if self.experiment else None,
        }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _call_count(llm) -> int:
    value = getattr(llm, "calls", 0)
    return value if isinstance(value, int) else 0


def _call_conditions(
    conditions: dict,
    llm,
    calls_before: int,
    first_call: bool,
    timing,
) -> dict:
    """Per-row call conditions. Rows without a provider call keep call-level
    values (first call, retries, streaming, response route) as None."""
    attempts = _call_count(llm) - calls_before
    called = attempts > 0
    first_attempt = getattr(llm, "first_attempt", None) if called else None
    return {
        **conditions,
        "first_call_for_model": first_call if called else None,
        "retry_count": attempts - 1 if called else None,
        "streamed": timing.streamed if called and timing else None,
        "response_model": timing.response_model if called and timing else None,
        "response_provider": (
            timing.response_provider if called and timing else None
        ),
        "timeout_ms": conditions.get("timeout_ms") if called else None,
        "first_attempt_outcome": first_attempt.outcome if first_attempt else None,
        "first_attempt_ttft_ms": first_attempt.ttft_ms if first_attempt else None,
        "first_attempt_provider": first_attempt.provider if first_attempt else None,
        **{
            name: getattr(timing, name) if called and timing else None
            for name in (
                "generation_id",
                "cached_input_tokens",
                "cache_write_tokens",
                "finish_reason",
            )
        },
    }


def _limit_ms(*timeouts_seconds: float) -> int:
    """The limit that cuts an attempt off: the shortest of the timeouts."""
    return round(min(timeouts_seconds) * 1000)


class _CaseClock:
    """Time of one case without the call-interval waits."""

    def __init__(self, llm):
        self.budget = getattr(llm, "budget", None)
        if isinstance(llm, _BudgetedLLM):
            llm.start_case()
        self._waited = self._budget_wait()
        self._started = time.perf_counter()

    def _budget_wait(self) -> float:
        return self.budget.waited_seconds if self.budget is not None else 0.0

    def elapsed_ms(self) -> int:
        elapsed = time.perf_counter() - self._started
        return max(0, round((elapsed - (self._budget_wait() - self._waited)) * 1000))


def _merge_usage(*usages: dict | None) -> dict[str, int | None]:
    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    found_prompt = found_completion = found_reasoning = False
    for raw in usages:
        if not raw:
            continue
        prompt = _first_int(raw, "prompt_tokens", "input_tokens")
        completion = _first_int(raw, "completion_tokens", "output_tokens")
        reasoning = _nested_int(raw, "completion_tokens_details", "reasoning_tokens")
        if prompt is not None:
            prompt_tokens += prompt
            found_prompt = True
        if completion is not None:
            completion_tokens += completion
            found_completion = True
        if reasoning is not None:
            reasoning_tokens += reasoning
            found_reasoning = True
    input_value = prompt_tokens if found_prompt else None
    output_value = completion_tokens if found_completion else None
    result: dict[str, int | None] = {
        "input_tokens": input_value,
        "output_tokens": output_value,
        "total_tokens": (
            prompt_tokens + completion_tokens
            if found_prompt and found_completion
            else None
        ),
    }
    if found_reasoning:
        result["reasoning_tokens"] = reasoning_tokens
    return result


def _first_int(payload: dict, *keys: str) -> int | None:
    for key in keys:
        value = payload.get(key)
        if value is not None:
            return int(value)
    return None


def _nested_int(payload: dict, *keys: str) -> int | None:
    value: object = payload
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return int(value) if value is not None else None


def _estimate_cost(
    spec: ModelSpec,
    usage: dict[str, int | None],
    metadata: OpenRouterModelMetadata | None = None,
) -> float | None:
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    if (
        input_tokens is None
        or output_tokens is None
    ):
        return None
    # Endpoints of one model can have different prices.
    priced = spec.provider or metadata or spec
    input_price = priced.input_price_per_million
    output_price = priced.output_price_per_million
    if input_price is None or output_price is None:
        return None
    return round(
        input_tokens / 1_000_000 * input_price
        + output_tokens / 1_000_000 * output_price,
        8,
    )


def _error_code(exc: Exception) -> str:
    if isinstance(exc, EvaluationBudgetExceeded):
        return "budget_exceeded"
    if isinstance(exc, GenerationTimeoutError):
        return "timeout"
    if isinstance(exc, ConfigurationError):
        return "configuration_error"
    if isinstance(exc, GenerationError):
        return "generation_error"
    if isinstance(exc, RetrievalError):
        return "retrieval_error"
    if isinstance(exc, asyncio.CancelledError):
        return "cancelled"
    return "unexpected_error"


def _error_result(
    case: ComparisonCase,
    spec: ModelSpec,
    mode: str,
    exc: Exception,
    metadata: OpenRouterModelMetadata | None = None,
    conditions: dict | None = None,
    prompt_version: str = TUTOR_PROMPT_VERSION,
) -> ComparisonResult:
    # No provider call was made for these rows.
    row_conditions = dict(conditions or {})
    row_conditions.setdefault("started_at", _utc_now())
    return ComparisonResult(
        case_id=case.case_id,
        model_id=spec.model_id,
        mode=mode,
        status="error",
        latency_ms=0,
        input_hash=case.fingerprint(),
        prompt_version=prompt_version,
        error_type=type(exc).__name__,
        error_code=_error_code(exc),
        provider_status=_provider_status(exc),
        model_metadata=_metadata_dict(metadata),
        context_variant=case.context_variant,
        **row_conditions,
    )


def _metadata_dict(
    metadata: OpenRouterModelMetadata | None,
) -> dict | None:
    return metadata.as_dict() if metadata is not None else None


def _last_status(llm) -> int | None:
    last = getattr(llm, "last_attempt", None)
    return last.status_code if last is not None else None


def _provider_status(exc: Exception) -> int | None:
    value = getattr(exc, "status_code", None)
    return int(value) if isinstance(value, int) and 100 <= value <= 599 else None
