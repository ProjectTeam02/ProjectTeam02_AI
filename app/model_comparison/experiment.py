# 파일 역할: 응답 시간 반복 실험의 계획 파일을 읽고 검사하고 호출 수와 비용을 계산한다.
"""Experiment plan for repeated latency measurements.

A plan fixes everything before the first call: the model and provider
combinations, the cases, the repetitions per time block, the limits and the
decision metric. Its SHA-256 is written to every row, so rows from a changed plan
are never mixed. Values that people decide stay ``None`` until they are given; a
live run refuses a plan that still has them.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping

from app.core.config import Settings
from app.model_comparison.catalog import (
    MODEL_BY_ID,
    ModelSpec,
    production_baseline_spec,
)
from app.model_comparison.contracts import ComparisonCase
from app.model_comparison.io import record_repetition, record_requested_provider
from app.model_comparison.latency_summary import LATENCY_METRICS
from app.model_comparison.routing import ROUTING_AUTO, ROUTING_PINNED
from app.model_comparison.runner import (
    CACHE_AVOID,
    CACHE_RECORD,
    ModelComparisonRunner,
)
from app.rag.generation.answer_generator import AnswerGenerator

PLAN_SCHEMA_VERSION = 1
MODE_LIVE = "experiment"
MODE_MOCK = "mock"

# Decided by people. A draft leaves them null and only a mock run accepts that.
HUMAN_FIELDS = (
    "run_location",
    "max_calls",
    "max_cost_usd",
    "min_meaningful_difference_ms",
)


class PlanError(ValueError):
    """The plan is invalid, incomplete or no longer matches what it fixed."""


@dataclass(frozen=True, slots=True)
class Combination:
    model: str
    provider: str | None = None

    @property
    def key(self) -> tuple[str, str | None]:
        return self.model, self.provider


@dataclass(frozen=True, slots=True)
class TimeBlock:
    name: str
    repetitions: int


@dataclass(frozen=True, slots=True)
class ExperimentPlan:
    name: str
    kind: str
    combinations: tuple[Combination, ...]
    cases_path: str
    cases_sha256: str
    case_ids: tuple[str, ...]
    time_blocks: tuple[TimeBlock, ...]
    primary_metric: str
    cache_mode: str
    prompt_version: str
    commit: str
    run_location: str | None = None
    max_calls: int | None = None
    max_cost_usd: float | None = None
    min_meaningful_difference_ms: float | None = None

    @property
    def repetitions(self) -> int:
        return sum(block.repetitions for block in self.time_blocks)

    def block_range(self, name: str) -> tuple[int, int]:
        """First and last repetition of a time block, counted over the plan."""
        first = 1
        for block in self.time_blocks:
            if block.name == name:
                return first, first + block.repetitions - 1
            first += block.repetitions
        known = ", ".join(block.name for block in self.time_blocks)
        raise PlanError(f"unknown time block {name!r}; the plan has: {known}")

    def missing_human_fields(self) -> list[str]:
        return [name for name in HUMAN_FIELDS if getattr(self, name) is None]

    def as_dict(self) -> dict[str, Any]:
        return {"schema_version": PLAN_SCHEMA_VERSION, **asdict(self)}


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _positive(value: Any, *, whole: bool) -> bool:
    if isinstance(value, bool) or not isinstance(value, int if whole else (int, float)):
        return False
    return value > 0


def parse_plan(payload: Any) -> ExperimentPlan:
    if not isinstance(payload, dict):
        raise PlanError("a plan must be a JSON object")
    data = dict(payload)
    if data.pop("schema_version", None) != PLAN_SCHEMA_VERSION:
        raise PlanError(f"plan schema_version must be {PLAN_SCHEMA_VERSION}")
    try:
        data["combinations"] = tuple(Combination(**c) for c in data["combinations"])
        data["time_blocks"] = tuple(TimeBlock(**b) for b in data["time_blocks"])
        data["case_ids"] = tuple(data["case_ids"])
        plan = ExperimentPlan(**data)
    except (KeyError, TypeError) as exc:
        raise PlanError(f"plan fields are wrong: {exc}") from exc
    _check_values(plan)
    return plan


def _check_values(plan: ExperimentPlan) -> None:
    for name in ("name", "cases_path", "cases_sha256", "prompt_version", "commit"):
        value = getattr(plan, name)
        if not isinstance(value, str) or not value.strip():
            raise PlanError(f"{name} must be text")
    if plan.kind not in {ROUTING_AUTO, ROUTING_PINNED}:
        raise PlanError("kind must be AUTO or PINNED")
    if plan.cache_mode not in {CACHE_RECORD, CACHE_AVOID}:
        raise PlanError("cache_mode must be RECORD or AVOID")
    if plan.primary_metric not in LATENCY_METRICS:
        raise PlanError(f"primary_metric must be one of {', '.join(LATENCY_METRICS)}")
    for label, values in (
        ("combinations", [c.key for c in plan.combinations]),
        ("case_ids", list(plan.case_ids)),
        ("time_blocks", [b.name for b in plan.time_blocks]),
    ):
        if not values or len(set(values)) != len(values):
            raise PlanError(f"{label} must be non-empty and without duplicates")
    for combination in plan.combinations:
        if (combination.provider is not None) != (plan.kind == ROUTING_PINNED):
            raise PlanError("PINNED needs a provider for every model; AUTO has none")
    if any(not _positive(b.repetitions, whole=True) for b in plan.time_blocks):
        raise PlanError("repetitions must be a whole number of at least 1")
    if plan.run_location is not None and not str(plan.run_location).strip():
        raise PlanError("run_location must be text")
    for name, whole in (
        ("max_calls", True),
        ("max_cost_usd", False),
        ("min_meaningful_difference_ms", False),
    ):
        value = getattr(plan, name)
        if value is not None and not _positive(value, whole=whole):
            raise PlanError(f"{name} must be greater than zero")


def load_plan(path: str | Path) -> tuple[ExperimentPlan, str]:
    """The plan and the SHA-256 of its file."""
    raw = Path(path).read_bytes()
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise PlanError(f"{path} is not valid JSON") from exc
    return parse_plan(payload), hashlib.sha256(raw).hexdigest()


def plan_guard(path: str | Path, sha256: str):
    def check() -> None:
        if not Path(path).is_file() or file_sha256(path) != sha256:
            raise PlanError("the plan file changed during the run; stopped")

    return check


def select_cases(
    plan: ExperimentPlan, cases: Iterable[ComparisonCase]
) -> list[ComparisonCase]:
    if file_sha256(plan.cases_path) != plan.cases_sha256:
        raise PlanError("the case file differs from the one in the plan")
    by_id = {case.case_id: case for case in cases}
    missing = [case_id for case_id in plan.case_ids if case_id not in by_id]
    if missing:
        raise PlanError(f"cases not in the file: {', '.join(missing)}")
    return [by_id[case_id] for case_id in plan.case_ids]


def base_specs(plan: ExperimentPlan, settings: Settings) -> tuple[ModelSpec, ...]:
    """Catalog candidates, or the tutor model that Settings names."""
    specs = []
    for model_id in dict.fromkeys(c.model for c in plan.combinations):
        spec = MODEL_BY_ID.get(model_id)
        if spec is None:
            try:
                spec = production_baseline_spec(settings)
            except ValueError as exc:
                raise PlanError(str(exc)) from exc
            if spec.model_id != model_id:
                raise PlanError(
                    f"{model_id} is neither a catalog model nor the tutor model in "
                    "Settings"
                )
        specs.append(spec)
    return tuple(specs)


# --- 생성이 일어나는 사례 고르기 ----------------------------------------------------


class _ProbeLLM:
    model_id = "probe"

    def __init__(self):
        self.prompt_chars: int | None = None

    async def acomplete(self, prompt: str):
        self.prompt_chars = len(prompt)
        return SimpleNamespace(text="모의 답변", raw=None)


class _ProbeRunner(ModelComparisonRunner):
    def _build_generator(self, spec, execute, budget):
        self.probe = _ProbeLLM()
        return AnswerGenerator(llm=self.probe, settings=self.settings)


async def generating_cases(
    cases: Iterable[ComparisonCase], settings: Settings
) -> dict[str, int]:
    """Case ID -> prompt length in characters, only for cases that reach the
    model. A case without retrieved evidence never does. No network."""
    spec = ModelSpec("probe", "probe", "probe", 0)
    lengths: dict[str, int] = {}
    with tempfile.TemporaryDirectory() as folder:
        for index, case in enumerate(cases):
            runner = _ProbeRunner(settings=settings, model_specs=(spec,))
            await runner.run([case], f"{folder}/{index}.jsonl")
            if runner.probe.prompt_chars is not None:
                lengths[case.case_id] = runner.probe.prompt_chars
    return lengths


def pick_by_length(lengths: Mapping[str, int], per_size: int) -> dict[str, list[str]]:
    """The shortest, the middle and the longest cases, ``per_size`` of each."""
    if per_size < 1:
        raise PlanError("the number of cases per size must be at least 1")
    ordered = sorted(lengths, key=lambda case_id: (lengths[case_id], case_id))
    if len(ordered) < 3 * per_size:
        raise PlanError(
            f"{3 * per_size} cases are needed but only {len(ordered)} reach the model"
        )
    start = (len(ordered) - per_size) // 2
    return {
        "short": ordered[:per_size],
        "middle": ordered[start : start + per_size],
        "long": ordered[-per_size:],
    }


# --- 호출 수와 비용 ---------------------------------------------------------------


def measured_tokens(
    rows: Iterable[Mapping[str, Any]],
) -> dict[tuple[str, str], tuple[float, float]]:
    """(model, case) -> mean input and output tokens that providers reported."""
    found: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for row in rows:
        usage = row.get("usage") or {}
        pair = (usage.get("input_tokens"), usage.get("output_tokens"))
        if row.get("mode") != MODE_MOCK and all(isinstance(v, int) for v in pair):
            found[(str(row.get("model_id")), str(row.get("case_id")))].append(pair)
    return {
        key: (
            sum(pair[0] for pair in pairs) / len(pairs),
            sum(pair[1] for pair in pairs) / len(pairs),
        )
        for key, pairs in found.items()
    }


def expected_cost(
    plan: ExperimentPlan,
    prices: Mapping[tuple[str, str | None], tuple[float | None, float | None]],
    tokens: Mapping[tuple[str, str], tuple[float, float]],
) -> float | None:
    """Earlier measured tokens times list prices for the whole plan. None when
    any is missing; a part of the sum would look like the whole."""
    total = 0.0
    for combination in plan.combinations:
        price = prices.get(combination.key, (None, None))
        for case_id in plan.case_ids:
            used = tokens.get((combination.model, case_id))
            if used is None or None in price:
                return None
            total += (used[0] * price[0] + used[1] * price[1]) / 1_000_000
    return round(total * plan.repetitions, 6)


def planned_calls(plan: ExperimentPlan) -> int:
    """Calls of the whole plan without retries."""
    return len(plan.combinations) * len(plan.case_ids) * plan.repetitions


# --- 이미 있는 결과 --------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Progress:
    calls: int
    cost_usd: float
    # Time block -> (case, combination, repetition) rows still without a result.
    remaining: dict[str, int]
    last_started_at: str | None


def check_progress(
    plan: ExperimentPlan, sha256: str, rows: Iterable[dict[str, Any]], mode: str
) -> Progress:
    """Refuse an output file that holds anything but rows of this plan."""
    calls, cost = 0, 0.0
    done: set[tuple] = set()
    started: list[str] = []
    for row in rows:
        conditions = row.get("conditions") or {}
        if conditions.get("plan_sha256") != sha256:
            raise PlanError("the output file has rows of another plan; use a new file")
        if row.get("mode") != mode:
            raise PlanError("the output file mixes mock and live rows; use a new file")
        retries = conditions.get("retry_count")
        calls += 0 if retries is None else retries + 1
        cost += row.get("estimated_cost_usd") or 0.0
        if conditions.get("started_at"):
            started.append(conditions["started_at"])
        # A row that failed or was blocked before any call is still to be done.
        unsent = retries is None and row.get("status") in {"error", "blocked_budget"}
        if not unsent:
            done.add(
                (
                    row.get("case_id"),
                    row.get("model_id"),
                    record_requested_provider(row),
                    record_repetition(row),
                )
            )
    remaining = {}
    for block in plan.time_blocks:
        first, last = plan.block_range(block.name)
        remaining[block.name] = sum(
            (case_id, *combination.key, repetition) not in done
            for repetition in range(first, last + 1)
            for case_id in plan.case_ids
            for combination in plan.combinations
        )
    return Progress(calls, cost, remaining, max(started, default=None))


def check_block_order(plan: ExperimentPlan, progress: Progress, name: str) -> None:
    plan.block_range(name)
    for block in plan.time_blocks:
        if block.name == name:
            return
        if progress.remaining[block.name]:
            raise PlanError(
                f"time block {block.name!r} is not finished "
                f"({progress.remaining[block.name]} left); run it first"
            )
