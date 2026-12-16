# 파일 역할: 모델 비교 결과로 조합별 응답 시간 통계, 짝 비교 판정, 보고서를 만든다.
"""Latency report of comparison results: aggregates only, no network.

A section holds rows of one plan and one set of run conditions. PINNED and AUTO
are always separate sections. Within a section a combination is what was
requested: a model, plus its provider when pinned. An AUTO combination therefore
covers every provider that answered, and reports how often that changed.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping

from app.model_comparison.experiment import ExperimentPlan
from app.model_comparison.io import record_repetition
from app.model_comparison.latency_stats import (
    FASTER,
    MIN_SAMPLES,
    MIN_UNITS,
    NOT_DISTINGUISHED,
    SLOWER,
    UNDECIDABLE,
    Comparison,
    Estimate,
    Sample,
    compare_all,
    confidence_interval,
    describe,
    ranks,
)
from app.model_comparison.latency_summary import (
    LATENCY_METRICS,
    _cache_state,
    _conditions,
    _error_code,
    _first_attempt_timed_out,
    _is_first_call,
    _measured,
    _number,
    _pin_problem,
    _retries,
    _timeout_limit,
    _was_called,
)
from app.model_comparison.routing import ROUTING_AUTO, ROUTING_PINNED
from app.model_comparison.runner import STATUS_CONDITION_NOT_MET

Combo = tuple[str, str | None]

ENVIRONMENT = (
    "plan_sha256",
    "routing_mode",
    "route",
    "run_location",
    "cache_mode",
)
EXCLUSIONS = {
    "mock": "모의 실행",
    "no_evidence": "근거 없음 (모델을 부르지 않음)",
    "not_called": "상한 등으로 부르지 않음",
    "condition_not_met": "조건 불충족 (404)",
    "provider_different": "고정한 제공자가 아닌 곳이 응답",
    "provider_missing": "고정했지만 응답한 제공자를 모름",
    "first_call": "첫 호출",
    "error": "오류",
    "retried": "재시도한 호출",
    "timeout_without_limit": "타임아웃 값 미기록",
    "metric_missing": "주 지표 값 없음",
}


@dataclass(frozen=True, slots=True)
class Judgement:
    """How a section is judged. Fixed in the plan, or given for unplanned rows."""

    primary_metric: str
    min_difference_ms: float


@dataclass(slots=True)
class Section:
    environment: dict[str, Any]
    prompt_version: str | None
    plan_name: str | None
    judgement: Judgement
    combos: dict[Combo, dict[str, Any]]
    samples: dict[Combo, list[Sample]]
    comparisons: list[Comparison]
    ranks: dict[Combo, int | None]
    excluded: Counter = field(default_factory=Counter)

    @property
    def routing_mode(self) -> str | None:
        return self.environment["routing_mode"]

    @property
    def routing(self) -> str:
        return self.routing_mode or "라우팅 미기록"


def combo_label(combo: Combo) -> str:
    return combo[0] if combo[1] is None else f"{combo[0]} @ {combo[1]}"


def _combo(row: Mapping[str, Any]) -> Combo:
    conditions = row.get("conditions") or {}
    model = conditions.get("requested_model_id") or row.get("model_id")
    return str(model), conditions.get("requested_provider")


def _sample_value(row: dict[str, Any], metric: str) -> tuple[float, bool] | str:
    """The sample of a called row, or the reason it is not one."""
    if _is_first_call(row):
        return "first_call"
    if _first_attempt_timed_out(row):
        first_chunk = _number(_conditions(row) or {}, "first_attempt_ttft_ms")
        if metric == "ttft_ms" and first_chunk is not None:
            return first_chunk, False
        limit = _timeout_limit(row)
        return "timeout_without_limit" if limit is None else (limit, True)
    if not _measured(row):
        return "error"
    if _retries(row):
        return "retried"
    value = _number(row, metric)
    return "metric_missing" if value is None else (value, False)


def _rate(count: int, total: int) -> float | None:
    return round(count / total, 4) if total else None


def _median(values: Iterable[float | None]) -> float | None:
    found = [value for value in values if value is not None]
    return round(statistics.median(found), 2) if found else None


def _combo_facts(called: list[dict[str, Any]], routing: str | None) -> dict[str, Any]:
    """Rates over all calls, and answer properties over successful ones."""
    timeouts = [
        r for r in called
        if _first_attempt_timed_out(r) or _error_code(r) == "timeout"
    ]
    errors = [r for r in called if r.get("status") == "error" and r not in timeouts]
    answered = [r for r in called if _measured(r)]
    held = [r["grounding_status"] for r in answered if r.get("grounding_status")]
    cut = [r["output_truncated"] for r in answered
           if r.get("output_truncated") is not None]
    tokens = [
        r["usage"]["output_tokens"] for r in answered
        if isinstance((r.get("usage") or {}).get("output_tokens"), int)
    ]
    providers = Counter(
        (_conditions(r) or {}).get("response_provider") for r in answered
    )
    unknown_provider = providers.pop(None, 0)
    cache = Counter(_cache_state(r) for r in answered)
    plain = [r for r in answered if not _retries(r) and not _is_first_call(r)]
    known = sum(providers.values())
    return {
        "calls": len(called),
        "timeout_rate": _rate(len(timeouts), len(called)),
        "error_rate": _rate(len(errors), len(called)),
        "retry_rate": _rate(sum(_retries(r) > 0 for r in called), len(called)),
        "hold_rate": _rate(sum(value != "GROUNDED" for value in held), len(held)),
        "output_cap_rate": _rate(sum(cut), len(cut)),
        "mean_output_tokens": round(statistics.fmean(tokens), 1) if tokens else None,
        "tpot_median_ms": _median(_number(r, "tpot_ms") for r in plain),
        "ttft_median_ms": _median(_number(r, "ttft_ms") for r in plain),
        "after_first_chunk_median_ms": _median(
            _number(r, "generation_ms") - _number(r, "ttft_ms")
            for r in plain
            if _number(r, "ttft_ms") is not None
        ),
        "cache": dict(cache),
        "cache_hit_rate": _rate(cache["hit"], cache["hit"] + cache["miss"]),
        "providers": dict(providers.most_common()),
        "provider_unknown": unknown_provider,
        # Share of answers that did not come from the most frequent provider.
        "provider_change_rate": (
            _rate(known - max(providers.values()), known)
            if routing == ROUTING_AUTO and known
            else None
        ),
    }


def _section(
    environment: dict[str, Any],
    rows: list[dict[str, Any]],
    plan: ExperimentPlan | None,
    judgement: Judgement,
    *,
    min_pairs: int,
    resamples: int,
    seed: int,
) -> Section:
    combos: list[Combo] = [c.key for c in plan.combinations] if plan else []
    combos += [c for c in dict.fromkeys(map(_combo, rows)) if c not in combos]
    samples: dict[Combo, list[Sample]] = {combo: [] for combo in combos}
    called: dict[Combo, list[dict[str, Any]]] = {combo: [] for combo in combos}
    blocked: dict[Combo, str] = {}
    reasons: dict[Combo, Counter] = {combo: Counter() for combo in combos}
    seen: set[tuple] = set()
    for row in rows:
        combo = _combo(row)
        if row.get("status") == "no_evidence":
            reasons[combo]["no_evidence"] += 1
            continue
        if row.get("status") == STATUS_CONDITION_NOT_MET:
            reasons[combo]["condition_not_met"] += 1
            blocked[combo] = "조건 불충족"
            continue
        if not _was_called(row):
            reasons[combo]["not_called"] += 1
            continue
        problem = _pin_problem(row)
        if problem:
            reasons[combo][problem] += 1
            continue
        called[combo].append(row)
        value = _sample_value(row, judgement.primary_metric)
        if isinstance(value, str):
            reasons[combo][value] += 1
            if value == "timeout_without_limit":
                blocked[combo] = EXCLUSIONS[value]
            continue
        case, repetition = row.get("case_id"), record_repetition(row)
        block = (_conditions(row) or {}).get("time_block")
        samples[combo].append(
            Sample(value[0], (block, case), (case, repetition), value[1])
        )
        # A rerun of the same pair is a sample but must not replace the first one.
        if (combo, case, repetition) in seen:
            samples[combo][-1] = Sample(value[0], (block, case), object(), value[1])
        seen.add((combo, case, repetition))

    options = {"resamples": resamples, "seed": seed}
    facts = {}
    for combo in combos:
        found = samples[combo]
        blocks: dict[Any, list[Sample]] = defaultdict(list)
        for sample in found:
            blocks[sample.unit[0]].append(sample)
        facts[combo] = {
            **describe(found),
            "ci95": {
                name: confidence_interval(found, name, **options)
                for name in ("p50", "p95")
            },
            "units": len({s.unit for s in found}),
            "timeout_samples": sum(s.censored for s in found),
            "by_time_block": {
                str(name): {"n": len(part), "p50": describe(part)["p50"]}
                for name, part in blocks.items()
            },
            **_combo_facts(called[combo], environment["routing_mode"]),
            "excluded": dict(reasons[combo]),
        }
    comparisons = compare_all(
        samples,
        min_difference_ms=judgement.min_difference_ms,
        min_pairs=min_pairs,
        blocked=blocked,
        **options,
    )
    versions = {row.get("prompt_version") for row in rows}
    return Section(
        environment=environment,
        prompt_version=versions.pop() if len(versions) == 1 else None,
        plan_name=plan.name if plan else None,
        judgement=judgement,
        combos=facts,
        samples=samples,
        comparisons=comparisons,
        ranks=ranks(combos, comparisons),
        excluded=sum(reasons.values(), Counter()),
    )


def build_sections(
    rows: Iterable[dict[str, Any]],
    plans: Mapping[str, ExperimentPlan],
    *,
    unplanned: Judgement | None = None,
    min_pairs: int,
    resamples: int = 10_000,
    seed: int = 0,
) -> tuple[list[Section], int]:
    """Sections in a stable order, and the number of mock rows left out."""
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    mock = 0
    for row in rows:
        conditions = row.get("conditions") or {}
        if row.get("mode") == "mock" or conditions.get("route") == "mock":
            mock += 1
            continue
        key = tuple(conditions.get(name) for name in ENVIRONMENT)
        groups[(key, row.get("prompt_version"))].append(row)
    sections = []
    for (key, _), members in sorted(groups.items(), key=lambda kv: str(kv[0])):
        environment = dict(zip(ENVIRONMENT, key, strict=True))
        sha256 = environment["plan_sha256"]
        plan = plans.get(sha256)
        if sha256 is not None and plan is None:
            # The thresholds were fixed there; do not let them be chosen now.
            raise ValueError(f"give the plan file with SHA-256 {sha256[:12]}")
        if plan is not None:
            judgement = Judgement(
                plan.primary_metric, plan.min_meaningful_difference_ms
            )
        else:
            judgement = unplanned
        if judgement is None or judgement.min_difference_ms is None:
            raise ValueError("the smallest meaningful difference is not given")
        if judgement.primary_metric not in LATENCY_METRICS:
            raise ValueError("unknown primary metric")
        sections.append(
            _section(
                environment, members, plan, judgement,
                min_pairs=min_pairs, resamples=resamples, seed=seed,
            )
        )
    order = {ROUTING_PINNED: 0, ROUTING_AUTO: 1}
    sections.sort(key=lambda s: order.get(s.environment["routing_mode"], 2))
    return sections, mock


# --- 질문에 대한 답 ---------------------------------------------------------------


def _verdict_text(comparison: Comparison) -> str:
    first, second = combo_label(comparison.first), combo_label(comparison.second)
    if comparison.verdict == SLOWER:
        first, second = second, first
    if comparison.verdict in {FASTER, SLOWER}:
        return f"`{first}`이(가) `{second}`보다 빠름"
    return f"`{first}`과(와) `{second}`: {comparison.verdict}"


def _pair_verdicts(sections: list[Section]) -> dict[frozenset, set[str | None]]:
    """Model pair -> winners that were judged. None stands for no difference."""
    result: dict[frozenset, set[str | None]] = defaultdict(set)
    for section in sections:
        for c in section.comparisons:
            models = frozenset((c.first[0], c.second[0]))
            if c.verdict == UNDECIDABLE or len(models) < 2:
                continue
            winner = {FASTER: c.first[0], SLOWER: c.second[0]}.get(c.verdict)
            result[models].add(winner)
    return result


def answers(sections: list[Section], baseline: str | None = None) -> dict[str, str]:
    pinned = [s for s in sections if s.environment["routing_mode"] == ROUTING_PINNED]
    auto = [s for s in sections if s.environment["routing_mode"] == ROUTING_AUTO]
    judged = [
        c for s in pinned for c in s.comparisons if c.verdict != UNDECIDABLE
    ]
    result = {}
    clear = [c for c in judged if c.verdict != NOT_DISTINGUISHED]
    if not pinned:
        result["Q1"] = f"{UNDECIDABLE}. 제공사를 고정한(PINNED) 결과가 없다."
    elif not judged:
        result["Q1"] = f"{UNDECIDABLE}. 판정할 수 있는 조합 쌍이 없다."
    elif not clear:
        result["Q1"] = f"비교한 {len(judged)}쌍 모두 {NOT_DISTINGUISHED}."
    else:
        result["Q1"] = (
            "; ".join(_verdict_text(c) for c in clear)
            + f". 나머지 {len(judged) - len(clear)}쌍은 {NOT_DISTINGUISHED}."
        )

    first, second = _pair_verdicts(pinned), _pair_verdicts(auto)
    both = [models for models in first if models in second]
    if not both:
        result["Q2"] = (
            f"{UNDECIDABLE}. 고정과 자동 라우팅에서 함께 판정된 모델 쌍이 없다."
        )
    else:
        same = [m for m in both if len(first[m]) == 1 and first[m] == second[m]]
        result["Q2"] = (
            f"함께 판정된 모델 {len(both)}쌍 중 {len(same)}쌍에서 판정이 같다. "
            "자동 라우팅의 타임아웃·오류율과 제공자가 바뀐 비율은 AUTO 표에 있다."
        )
    result["Q3"] = (
        f"{UNDECIDABLE}. 이 결과에는 임베딩·검색·DB 시간이 없다. 같은 위치에서 잰 튜터"
        " 전체 응답 시간이 필요하다."
    )
    text = "속도만으로 정하지 않는다. 품질 평가와 이전 비교(G2)의 재검증이 더 필요하다."
    related = [
        c for s in sections for c in s.comparisons
        if baseline in (c.first[0], c.second[0])
    ] if baseline else []
    if related:
        counts = Counter(
            c.verdict if c.verdict in {NOT_DISTINGUISHED, UNDECIDABLE}
            else FASTER if (c.verdict == FASTER) == (c.first[0] == baseline)
            else SLOWER
            for c in related
        )
        text += f" 기준선 `{baseline}`의 속도 판정: " + ", ".join(
            f"{name} {counts[name]}쌍" for name in
            (FASTER, SLOWER, NOT_DISTINGUISHED, UNDECIDABLE) if counts[name]
        ) + "."
    result["Q4"] = f"{UNDECIDABLE}. {text}"
    return result


# --- 출력 ------------------------------------------------------------------------

QUESTIONS = {
    "Q1": "제공사를 고정하면 어떤 조합의 답변 생성이 더 빨리 끝나는가",
    "Q2": "자동 라우팅에서도 그 차이와 안정성이 유지되는가",
    "Q3": "모델을 바꾸면 튜터 전체 응답 시간이 얼마나 줄어드는가",
    "Q4": "운영 모델을 유지할 근거가 있는가",
}
INSUFFICIENT = "표본 부족"


def _ms(value: Estimate | float | None, missing: str = "—") -> str:
    if value is None:
        return missing
    if isinstance(value, Estimate):
        return f"{value.value:,.0f}" + (" 이상" if value.at_least else "")
    return f"{value:,.0f}"


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _plain(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value:,.{digits}f}"


def _with_interval(facts: dict[str, Any], name: str) -> str:
    point = _ms(facts[name], INSUFFICIENT)
    interval = facts["ci95"][name]
    if interval is None:
        return point if facts[name] is None else f"{point} (구간: {INSUFFICIENT})"
    return f"{point} ({_ms(interval[0])}~{_ms(interval[1])})"


def _section_markdown(section: Section, images: Mapping[str, str]) -> list[str]:
    env = section.environment
    metric = section.judgement.primary_metric
    lines = [
        "",
        f"## {section.routing}: {section.plan_name or '계획 없이 실행한 결과'}",
        "",
        f"- 실행 위치: {env['run_location'] or '미기록'}, 경유: {env['route'] or '—'},"
        f" 프롬프트: `{section.prompt_version}`, 캐시:"
        f" {env['cache_mode'] or '미기록'}",
        f"- 계획 SHA-256: {(env['plan_sha256'] or '없음')[:12]}",
        f"- 주 지표: `{metric}`, 최소 의미 차이:"
        f" {section.judgement.min_difference_ms:,.0f}ms",
        "",
        "### 짝 비교 판정",
        "",
        "차이는 앞 조합에서 뒤 조합을 뺀 값의 중간값이다. 음수면 앞 조합이 빠르다.",
        "",
        "| 앞 조합 | 뒤 조합 | 짝 | 차이 (ms) | 95% 구간 (ms) | 보정한 p | 앞 조합의"
        " 판정 |",
        "|---|---|---:|---:|---|---:|---|",
    ]
    for c in section.comparisons:
        low_high = (
            f"{c.interval_ms[0]:,.0f}~{c.interval_ms[1]:,.0f}" if c.interval_ms else "—"
        )
        notes = []
        if c.reason:
            notes.append(c.reason)
        if c.timeout_pairs:
            notes.append(f"타임아웃 짝 {c.timeout_pairs}개는 차이를 작게 잡음")
        if c.both_timeout_pairs:
            notes.append(f"둘 다 타임아웃인 짝 {c.both_timeout_pairs}개는 뺌")
        lines.append(
            f"| `{combo_label(c.first)}` | `{combo_label(c.second)}` | {c.pairs} |"
            f" {_plain(c.difference_ms, 0)} | {low_high} |"
            f" {_plain(c.adjusted_p, 3)} | {c.verdict}"
            + (f" ({'; '.join(notes)})" if notes else "")
            + " |"
        )
    lines += [
        "",
        "### 조합별 분포",
        "",
        f"`{metric}`, 단위 ms. 괄호는 95% 신뢰구간이다. 순위는 더 빠르다고 판정된 조합"
        " 수 + 1이며, 구분되지 않는 조합은 같은 순위가 될 수 있다.",
        "",
        "| 순위 | 조합 | 표본 | P50 | P95 | P99 | P95/P50 | 평균 | 표준편차 | IQR |"
        " 최소~최대 |",
        "|---:|---|---:|---|---|---|---:|---:|---:|---:|---|",
    ]
    ordered = sorted(
        section.combos,
        key=lambda c: (section.ranks[c] is None, section.ranks[c] or 0, str(c)),
    )
    for combo in ordered:
        f = section.combos[combo]
        lines.append(
            f"| {section.ranks[combo] or '—'} | `{combo_label(combo)}` | {f['n']} |"
            f" {_with_interval(f, 'p50')} | {_with_interval(f, 'p95')} |"
            f" {_ms(f['p99'], INSUFFICIENT)} | {_plain(f['p95_p50_ratio'], 2)} |"
            f" {_ms(f['mean'])} | {_ms(f['stdev'])} | {_ms(f['iqr'])} |"
            f" {_ms(f['min'])}~{_ms(f['max'])} |"
        )
    lines += [
        "",
        "### 출력 길이와 안정성",
        "",
        "| 조합 | 평균 출력 토큰 | 토큰당 시간 중간값 (ms) | 첫 토큰 중간값 (ms) |"
        " 호출 | 타임아웃율 | 오류율 | 재시도율 | 보류율 | 출력 상한 도달률 |"
        " 캐시 적중률 |"
        + (" 제공자가 바뀐 비율 |" if section.routing == ROUTING_AUTO else ""),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        + ("---:|" if section.routing == ROUTING_AUTO else ""),
    ]
    for combo in ordered:
        f = section.combos[combo]
        row = (
            f"| `{combo_label(combo)}` | {_plain(f['mean_output_tokens'])} |"
            f" {_plain(f['tpot_median_ms'], 2)} | {_ms(f['ttft_median_ms'])} |"
            f" {f['calls']} | {_percent(f['timeout_rate'])} |"
            f" {_percent(f['error_rate'])} | {_percent(f['retry_rate'])} |"
            f" {_percent(f['hold_rate'])} | {_percent(f['output_cap_rate'])} |"
            f" {_percent(f['cache_hit_rate'])} |"
        )
        if section.routing == ROUTING_AUTO:
            providers = ", ".join(f"{k} {v}" for k, v in f["providers"].items())
            row += f" {_percent(f['provider_change_rate'])} ({providers or '—'}) |"
        lines.append(row)
    if section.excluded:
        lines += ["", "분포에서 뺀 행:", ""]
        lines += [
            f"- {EXCLUSIONS[name]}: {count}건"
            for name, count in section.excluded.most_common()
        ]
    if images:
        lines += ["", "### 그래프", ""]
        lines += [f"![{title}]({path})\n" for title, path in images.items()]
    return lines


def render_markdown(
    sections: list[Section],
    *,
    baseline: str | None,
    min_pairs: int,
    resamples: int,
    seed: int,
    mock_rows: int = 0,
    images: list[Mapping[str, str]] | None = None,
) -> str:
    found = answers(sections, baseline)
    lines = [
        "# 모델별 응답 속도 비교 (예비, 비Gold)",
        "",
        "## 답",
        "",
    ]
    for name, question in QUESTIONS.items():
        lines += [f"**{name}. {question}**", "", found[name], ""]
    lines += [
        "## 판정 방법",
        "",
        f"- `{FASTER}`/`{SLOWER}`: 차이의 95% 구간이 0을 포함하지 않고, 보정한 p가 0.05"
        " 미만이고, 차이가 최소 의미 차이 이상이다.",
        f"- `{NOT_DISTINGUISHED}`: 그 밖의 경우다. 속도가 같다는 뜻은 아니다.",
        f"- `{UNDECIDABLE}`: 짝이 {min_pairs}개 미만이거나, (시간대, 사례) 단위가"
        f" {MIN_UNITS}개 미만이거나, 조건을 맞추지 못했다.",
        "- 짝은 같은 사례, 같은 반복 순번의 두 호출이다. 첫 호출과 재시도한 호출은"
        " 뺀다.",
        f"- 구간은 (시간대, 사례) 단위 부트스트랩(재표집 {resamples:,}회, 시드 {seed}),"
        " p는 같은 단위로 부호를 뒤집는 순위 검정이며 Holm 방법으로 보정했다.",
        f"- P95는 {MIN_SAMPLES['p95']}건, P99는 {MIN_SAMPLES['p99']}건부터 적는다."
        " 백분위가 최댓값과 같아지지 않는 최소한이며 안정적이라는 뜻이 아니다.",
        "- `이상`이 붙은 값은 타임아웃 때문에 실제로는 그보다 클 수 있다.",
    ]
    for index, section in enumerate(sections):
        lines += _section_markdown(section, images[index] if images else {})
    lines += [
        "",
        "## 한계",
        "",
        "- 검수된 Gold 사례로 확인한 결과가 아니다. 속도만 비교했고 답변 품질은 재지"
        " 않았다.",
        "- 호출을 한 번에 하나씩 보냈다. 동시 요청을 처리하는 시스템 처리량은 재지"
        " 않았다.",
        "- 실행 위치가 운영과 다르면 네트워크 시간이 달라 절댓값을 운영에 옮길 수"
        " 없다.",
        "- 임베딩, 검색, DB 시간이 없으므로 튜터 전체 응답 시간이 아니다.",
        "- 시간대 묶음이 적으면 다른 날이나 시간대의 변동이 구간에 다 들어가지 않는다.",
        "- 토큰당 시간은 추론 토큰이 있거나 내용 조각이 하나뿐인 호출에서는 비어 있다.",
    ]
    if mock_rows:
        lines.append(f"- 모의 실행 {mock_rows}건은 뺐다.")
    return "\n".join(lines) + "\n"


def _jsonable(value: Any) -> Any:
    if isinstance(value, Estimate):
        return value.as_dict()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return round(value, 4) if isinstance(value, float) else value


def as_dict(sections: list[Section], baseline: str | None) -> dict[str, Any]:
    """Aggregates without case IDs or single measurements."""
    return {
        "schema_version": 1,
        "gold": False,
        "answers": answers(sections, baseline),
        "sections": [
            {
                "environment": s.environment,
                "prompt_version": s.prompt_version,
                "plan": s.plan_name,
                "judgement": asdict(s.judgement),
                "combinations": [
                    {
                        "model": combo[0],
                        "provider": combo[1],
                        "rank": s.ranks[combo],
                        **_jsonable(facts),
                    }
                    for combo, facts in s.combos.items()
                ],
                "comparisons": [
                    {
                        **_jsonable(asdict(c)),
                        "first": combo_label(c.first),
                        "second": combo_label(c.second),
                    }
                    for c in s.comparisons
                ],
                "excluded": dict(s.excluded),
            }
            for s in sections
        ],
    }
