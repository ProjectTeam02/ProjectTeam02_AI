# 파일 역할: 문제 검증(QV) 평가 전에 사람이 샘플 문항의 정답·해설·근거를
# 먼저 확인하는 검수 큐와 평가 하네스.
"""Human-first review queue and evaluation harness for the question validator.

To measure whether QV decisions are right, the right decision must be known
first. This module

1. builds a review queue from a person-supplied sample question file and the
   approved evidence it cites (every row starts PENDING; nothing is filled in);
2. derives rule-based defect drafts without any LLM call (answer index swap,
   explanation swap, unrelated sources, duplicated choices); drafts are also
   PENDING and only count once a person confirms the defect;
3. records reviewer and adjudication events append-only. Row status is
   projected from events, never stored in the queue;
4. evaluates QV results only when every row in the evaluation set has two
   distinct reviewers and an adjudication, and only when QV answered every row.
   Otherwise it returns NOT_EVALUATED / INCOMPLETE with the remaining counts.
   Pipeline metrics (the same gates as ``generate()``) and QV-only metrics are
   reported separately and never combined.

The source sample file is never modified. Queue, events and results contain
question text and must stay local (under ``data/``, which is git-ignored).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from app.question_generation.evidence import _to_evidence
from app.question_generation.service import validate_question
from app.schemas.question_generation import (
    EvidenceSource,
    GeneratedQuestion,
    GenerationRequest,
    ValidationDecision,
)

QUEUE_SCHEMA = "qv-review-queue-v1"
EVENT_SCHEMA = "qv-review-event-v1"

KIND_ORIGINAL = "ORIGINAL"
KIND_MUTANT = "MUTANT"

ANSWER_INDEX_SWAP = "ANSWER_INDEX_SWAP"
EXPLANATION_SWAP = "EXPLANATION_SWAP"
UNRELATED_SOURCE = "UNRELATED_SOURCE"
DUPLICATE_CHOICES = "DUPLICATE_CHOICES"
MUTATION_TYPES = (
    ANSWER_INDEX_SWAP,
    EXPLANATION_SWAP,
    UNRELATED_SOURCE,
    DUPLICATE_CHOICES,
)

# Defect types a reviewer can record. Mutation types plus defects found in
# originals. NONE is not a defect type; use an empty list instead.
DEFECT_TYPES = frozenset(
    {
        "WRONG_ANSWER",
        "MULTIPLE_ANSWERS",
        "EXPLANATION_MISMATCH",
        "UNSUPPORTED_BY_SOURCE",
        "DUPLICATE_CHOICES",
        "OBJECTIVE_OR_DIFFICULTY_MISMATCH",
        "AMBIGUOUS_WORDING",
        "CALCULATION_ERROR",
        "OTHER",
    }
)
# Which reviewer defect type a confirmed mutation is expected to show.
MUTATION_DEFECT = {
    ANSWER_INDEX_SWAP: "WRONG_ANSWER",
    EXPLANATION_SWAP: "EXPLANATION_MISMATCH",
    UNRELATED_SOURCE: "UNSUPPORTED_BY_SOURCE",
    DUPLICATE_CHOICES: "DUPLICATE_CHOICES",
}

CHECK_VALUES = frozenset({"YES", "NO", "UNSURE"})
CHECK_FIELDS = (
    "answerCorrect",
    "answerUnique",
    "explanationSupportsAnswer",
    "sourcesSupport",
    "objectiveAndDifficultyFit",
)
DECISIONS = frozenset(item.value for item in ValidationDecision)

STATUS_PENDING = "PENDING"
STATUS_IN_REVIEW = "IN_REVIEW"
STATUS_NEEDS_ADJUDICATION = "NEEDS_ADJUDICATION"
STATUS_ADJUDICATED = "ADJUDICATED"

# Where a row stops, in the order the generation service checks it.
GATE_CODE = "CODE"
GATE_QV_DECISION = "QV_DECISION"
GATE_ANSWER_MISMATCH = "ANSWER_MISMATCH"
GATE_PASSED = "PASSED"
GATES = (GATE_CODE, GATE_QV_DECISION, GATE_ANSWER_MISMATCH, GATE_PASSED)

REVIEW_EVENT = "QV_ITEM_REVIEW"
ADJUDICATION_EVENT = "QV_ITEM_ADJUDICATION"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def question_sha256(row: Mapping[str, Any]) -> str:
    return sha256_text(json.dumps(row["question"], sort_keys=True))


def fold_whitespace(value: str) -> str:
    """Collapse runs of whitespace; nothing else is normalized."""
    return " ".join(str(value or "").split())


def quote_in_content(content: str, quote: str) -> bool:
    folded = fold_whitespace(quote)
    return bool(folded) and folded in fold_whitespace(content)


def read_records(path: Path) -> list[dict[str, Any]]:
    """Read a JSON array or JSONL file of objects."""
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        value = json.loads(text)
        if not isinstance(value, list):
            raise ValueError(f"{path} must contain a JSON array")
        rows = value
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"{path}: record {index} must be an object")
    return rows


def write_jsonl_new(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write a new JSONL file; refuse to overwrite an existing one."""
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def append_event(path: Path, event: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")


# --- 1. 샘플 문항과 근거 읽기 ---------------------------------------------------


@dataclass(slots=True)
class SampleItem:
    item_id: str
    topic: str
    difficulty: str
    learning_objectives: list[str]
    question: dict[str, Any]
    line_number: int


def _item_id(question: GeneratedQuestion) -> str:
    payload = json.dumps(
        {"question": question.question, "choices": question.choices},
        ensure_ascii=False,
        sort_keys=True,
    )
    return "Q-" + sha256_text(payload)[:12]


def load_sample_items(path: Path) -> list[SampleItem]:
    """Load person-supplied sample questions.

    Each record holds the generated question fields (camelCase, same shape as
    the QG output: questionType, question, choices, correctAnswerIndex,
    explanation, learningObjective, sourceIds) plus ``topic`` and
    ``difficulty`` of the request. ``itemId`` and ``learningObjectives`` are
    optional.
    """
    items: list[SampleItem] = []
    seen: set[str] = set()
    for line_number, raw in enumerate(read_records(path), start=1):
        fields = {key: value for key, value in raw.items() if key in _QUESTION_ALIASES}
        try:
            question = GeneratedQuestion.model_validate(fields)
        except Exception as exc:
            raise ValueError(f"{path}: record {line_number} is not a question") from exc
        topic = str(raw.get("topic") or "").strip()
        difficulty = str(raw.get("difficulty") or "").strip()
        if not topic or not difficulty:
            raise ValueError(f"{path}: record {line_number} needs topic and difficulty")
        objectives = raw.get("learningObjectives") or [question.learning_objective]
        item_id = str(raw.get("itemId") or "").strip() or _item_id(question)
        if item_id in seen:
            raise ValueError(f"{path}: duplicate itemId {item_id}")
        seen.add(item_id)
        items.append(
            SampleItem(
                item_id=item_id,
                topic=topic,
                difficulty=difficulty,
                learning_objectives=[str(value) for value in objectives],
                question=question.model_dump(by_alias=True, mode="json"),
                line_number=line_number,
            )
        )
    return items


_QUESTION_ALIASES = {
    field.alias or name for name, field in GeneratedQuestion.model_fields.items()
}


def load_evidence(path: Path) -> dict[str, EvidenceSource]:
    """Approved evidence keyed by source_id (same loader as question generation)."""
    sources: dict[str, EvidenceSource] = {}
    for raw in read_records(path):
        source = _to_evidence(raw)
        if source is None:
            continue
        if source.review_status.casefold() != "approved":
            continue
        sources[source.source_id] = source
    return sources


# --- 2. 큐와 규칙 변형 초안 -----------------------------------------------------


def _queue_row(
    *,
    queue_id: str,
    kind: str,
    item: SampleItem,
    question: dict[str, Any],
    evidence: Mapping[str, EvidenceSource],
    origin_item_id: str | None = None,
    mutation_type: str | None = None,
    changed_fields: list[str] | None = None,
    source_file_sha256: str,
) -> dict[str, Any]:
    cited = [evidence[sid] for sid in question["sourceIds"] if sid in evidence]
    return {
        "schema": QUEUE_SCHEMA,
        "queueId": queue_id,
        "kind": kind,
        "itemId": item.item_id,
        "originItemId": origin_item_id,
        "mutationType": mutation_type,
        "changedFields": changed_fields or [],
        "sourceFileSha256": source_file_sha256,
        "sourceLine": item.line_number,
        "request": {
            "topic": item.topic,
            "difficulty": item.difficulty,
            "learningObjectives": item.learning_objectives,
        },
        "question": question,
        "missingSourceIds": [
            sid for sid in question["sourceIds"] if sid not in evidence
        ],
        "evidence": [
            {
                "sourceId": source.source_id,
                "documentId": source.document_id,
                "documentVersion": source.document_version,
                "publisher": source.publisher,
                "content": source.content,
                "contentSha256": sha256_text(source.content),
            }
            for source in cited
        ],
        # Initial state. Review values are recorded as events, never here.
        "initialStatus": STATUS_PENDING,
    }


def _mutations(
    item: SampleItem,
    items: list[SampleItem],
    evidence: Mapping[str, EvidenceSource],
) -> tuple[list[tuple[str, dict[str, Any], list[str]]], list[dict[str, str]]]:
    """Deterministic defect drafts. Returns (drafts, skipped)."""
    q = item.question
    drafts: list[tuple[str, dict[str, Any], list[str]]] = []
    skipped: list[dict[str, str]] = []

    swapped = dict(q, correctAnswerIndex=(q["correctAnswerIndex"] + 1) % 4)
    drafts.append((ANSWER_INDEX_SWAP, swapped, ["correctAnswerIndex"]))

    donor = next(
        (
            other
            for other in items[items.index(item) + 1 :] + items[: items.index(item)]
            if fold_whitespace(other.question["explanation"])
            != fold_whitespace(q["explanation"])
        ),
        None,
    )
    if donor is None:
        skipped.append({"type": EXPLANATION_SWAP, "reason": "no other explanation"})
    else:
        drafts.append(
            (
                EXPLANATION_SWAP,
                dict(q, explanation=donor.question["explanation"]),
                ["explanation"],
            )
        )

    unrelated = sorted(sid for sid in evidence if sid not in set(q["sourceIds"]))
    if not unrelated:
        skipped.append({"type": UNRELATED_SOURCE, "reason": "no unused evidence"})
    else:
        drafts.append(
            (UNRELATED_SOURCE, dict(q, sourceIds=[unrelated[0]]), ["sourceIds"])
        )

    others = [index for index in range(4) if index != q["correctAnswerIndex"]]
    choices = list(q["choices"])
    choices[others[1]] = choices[others[0]]
    drafts.append((DUPLICATE_CHOICES, dict(q, choices=choices), ["choices"]))
    return drafts, skipped


def build_queue(
    items: list[SampleItem],
    evidence: Mapping[str, EvidenceSource],
    *,
    source_file_sha256: str,
    mutation_types: Iterable[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Queue rows for originals and rule-based defect drafts, plus a summary."""
    selected = (
        set(mutation_types) if mutation_types is not None else set(MUTATION_TYPES)
    )
    unknown = selected - set(MUTATION_TYPES)
    if unknown:
        raise ValueError(f"unknown mutation types: {sorted(unknown)}")
    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for item in items:
        rows.append(
            _queue_row(
                queue_id=f"{item.item_id}-O",
                kind=KIND_ORIGINAL,
                item=item,
                question=item.question,
                evidence=evidence,
                source_file_sha256=source_file_sha256,
            )
        )
        drafts, item_skipped = _mutations(item, items, evidence)
        skipped += [dict(entry, itemId=item.item_id) for entry in item_skipped]
        for mutation_type, question, changed in drafts:
            if mutation_type not in selected:
                continue
            rows.append(
                _queue_row(
                    queue_id=f"{item.item_id}-M-{mutation_type}",
                    kind=KIND_MUTANT,
                    item=item,
                    question=question,
                    evidence=evidence,
                    origin_item_id=item.item_id,
                    mutation_type=mutation_type,
                    changed_fields=changed,
                    source_file_sha256=source_file_sha256,
                )
            )
    summary = {
        "originalCount": sum(row["kind"] == KIND_ORIGINAL for row in rows),
        "mutantCount": sum(row["kind"] == KIND_MUTANT for row in rows),
        "mutantsByType": dict(
            Counter(row["mutationType"] for row in rows if row["kind"] == KIND_MUTANT)
        ),
        "skippedMutations": skipped,
        "rowsWithMissingSources": sum(bool(row["missingSourceIds"]) for row in rows),
        "initialStatus": STATUS_PENDING,
    }
    return rows, summary


# --- 3. 검수·조정 이벤트 ---------------------------------------------------------


def _validate_judgement(row: Mapping[str, Any], values: Mapping[str, Any]) -> dict:
    checks = {field: values.get(field) for field in CHECK_FIELDS}
    bad = [field for field, value in checks.items() if value not in CHECK_VALUES]
    if bad:
        raise ValueError(f"checks must be YES/NO/UNSURE: {', '.join(bad)}")
    decision = values.get("expectedDecision")
    if decision not in DECISIONS:
        raise ValueError("expectedDecision must be APPROVE, REVISE or REJECT")
    defects = values.get("defectTypes")
    if not isinstance(defects, list) or any(d not in DEFECT_TYPES for d in defects):
        raise ValueError("defectTypes must be a list of known defect types")
    if len(set(defects)) != len(defects):
        raise ValueError("defectTypes must not repeat")
    answer_index = values.get("correctAnswerIndex")
    if answer_index is not None and answer_index not in (0, 1, 2, 3):
        raise ValueError("correctAnswerIndex must be 0..3 or null")
    if decision == "APPROVE" and (defects or any(v != "YES" for v in checks.values())):
        raise ValueError("APPROVE requires every check YES and no defect types")
    if decision != "APPROVE" and not defects:
        raise ValueError("REVISE/REJECT requires at least one defect type")

    contents = {source["sourceId"]: source["content"] for source in row["evidence"]}
    quotes = values.get("evidenceQuotes") or []
    if not isinstance(quotes, list):
        raise ValueError("evidenceQuotes must be a list")
    for quote in quotes:
        source_id = quote.get("sourceId") if isinstance(quote, dict) else None
        if source_id not in contents:
            raise ValueError("evidence quote cites a source not attached to the row")
        if not quote_in_content(contents[source_id], quote.get("quote", "")):
            raise ValueError(f"evidence quote is not in source {source_id}")
    if checks["sourcesSupport"] == "YES" and not quotes:
        raise ValueError("sourcesSupport YES requires at least one evidence quote")

    defect_confirmed = values.get("defectConfirmed")
    if row["kind"] == KIND_MUTANT and defect_confirmed not in ("YES", "NO"):
        raise ValueError("defect drafts need defectConfirmed YES or NO")
    if row["kind"] == KIND_ORIGINAL and defect_confirmed is not None:
        raise ValueError("defectConfirmed applies only to defect drafts")
    return {
        "checks": checks,
        "expectedDecision": decision,
        "defectTypes": sorted(defects),
        "correctAnswerIndex": answer_index,
        "evidenceQuotes": [
            {"sourceId": q["sourceId"], "quote": fold_whitespace(q["quote"])}
            for q in quotes
        ],
        "defectConfirmed": defect_confirmed,
    }


def create_review_event(
    row: Mapping[str, Any], reviewer_id: str, values: Mapping[str, Any]
) -> dict[str, Any]:
    reviewer_id = reviewer_id.strip()
    if not reviewer_id:
        raise ValueError("reviewer_id is required")
    return {
        "schema": EVENT_SCHEMA,
        "eventType": REVIEW_EVENT,
        "queueId": row["queueId"],
        "questionSha256": question_sha256(row),
        "reviewerId": reviewer_id,
        "notes": str(values.get("notes") or ""),
        "createdAt": utc_now(),
        **_validate_judgement(row, values),
    }


def create_adjudication_event(
    row: Mapping[str, Any],
    adjudicator_id: str,
    values: Mapping[str, Any],
    events: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    adjudicator_id = adjudicator_id.strip()
    if not adjudicator_id:
        raise ValueError("adjudicator_id is required")
    current, _ = split_events([row], events)
    reviewers = latest_reviews(current).get(row["queueId"], {})
    if len(reviewers) < 2:
        raise ValueError("adjudication needs reviews from two different people")
    if adjudicator_id in reviewers:
        raise ValueError("adjudicator must be independent from the reviewers")
    if not str(values.get("notes") or "").strip():
        raise ValueError("adjudication notes are required")
    return {
        "schema": EVENT_SCHEMA,
        "eventType": ADJUDICATION_EVENT,
        "queueId": row["queueId"],
        "questionSha256": question_sha256(row),
        "adjudicatorId": adjudicator_id,
        "reviewerIds": sorted(reviewers),
        "notes": str(values["notes"]),
        "createdAt": utc_now(),
        **_validate_judgement(row, values),
    }


def split_events(
    rows: Iterable[Mapping[str, Any]], events: Iterable[Mapping[str, Any]]
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Split events into (current, invalidated).

    An event counts only for the exact question it was recorded on. Once the
    queue holds a different question, the event stays in the file but is not
    used, and the row goes back to the matching earlier status.
    """
    hashes = {row["queueId"]: question_sha256(row) for row in rows}
    current: list[Mapping[str, Any]] = []
    invalidated: list[Mapping[str, Any]] = []
    for event in events:
        expected = hashes.get(event.get("queueId"))
        matches = expected is not None and event.get("questionSha256") == expected
        (current if matches else invalidated).append(event)
    return current, invalidated


def latest_reviews(
    events: Iterable[Mapping[str, Any]],
) -> dict[str, dict[str, Mapping[str, Any]]]:
    result: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for event in events:
        if event.get("eventType") == REVIEW_EVENT:
            result[event["queueId"]][event["reviewerId"]] = event
    return result


def latest_adjudications(
    events: Iterable[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    for event in events:
        if event.get("eventType") == ADJUDICATION_EVENT:
            result[event["queueId"]] = event
    return result


def row_status(
    queue_id: str,
    reviews: Mapping[str, Mapping[str, Mapping[str, Any]]],
    adjudications: Mapping[str, Mapping[str, Any]],
) -> str:
    count = len(reviews.get(queue_id, {}))
    if count == 0:
        return STATUS_PENDING
    if count == 1:
        return STATUS_IN_REVIEW
    if queue_id not in adjudications:
        return STATUS_NEEDS_ADJUDICATION
    return STATUS_ADJUDICATED


_AGREEMENT_FIELDS = (
    "expectedDecision",
    "defectTypes",
    "correctAnswerIndex",
    "defectConfirmed",
)


def queue_status(
    rows: list[Mapping[str, Any]], events: list[Mapping[str, Any]]
) -> dict[str, Any]:
    current, invalidated = split_events(rows, events)
    reviews = latest_reviews(current)
    adjudications = latest_adjudications(current)
    statuses = Counter(
        row_status(row["queueId"], reviews, adjudications) for row in rows
    )
    disagreements = 0
    for queue_id, by_reviewer in reviews.items():
        values = list(by_reviewer.values())
        if len(values) >= 2 and any(
            values[0].get(field) != other.get(field)
            for other in values[1:]
            for field in _AGREEMENT_FIELDS
        ):
            disagreements += 1
    return {
        "rowCount": len(rows),
        "statusCounts": {
            status: statuses.get(status, 0)
            for status in (
                STATUS_PENDING,
                STATUS_IN_REVIEW,
                STATUS_NEEDS_ADJUDICATION,
                STATUS_ADJUDICATED,
            )
        },
        "kindCounts": dict(Counter(row["kind"] for row in rows)),
        "rowsWithReviewerDisagreement": disagreements,
        "invalidatedEventCount": len(invalidated),
    }


# --- 4. 평가 하네스 --------------------------------------------------------------


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def evaluate_qv(
    rows: list[Mapping[str, Any]],
    events: list[Mapping[str, Any]],
    qv_results: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare QV output with adjudicated human judgements.

    Metrics are produced only when every row is ADJUDICATED and QV answered
    every eligible row. Defect drafts whose defect was not confirmed are left
    out of the evaluation set (they are not valid defects).
    """
    current, invalidated = split_events(rows, events)
    reviews = latest_reviews(current)
    adjudications = latest_adjudications(current)
    not_ready = Counter(
        row_status(row["queueId"], reviews, adjudications)
        for row in rows
        if row_status(row["queueId"], reviews, adjudications) != STATUS_ADJUDICATED
    )
    if not_ready:
        return {
            "status": "NOT_EVALUATED",
            "reason": "rows without two reviewers and adjudication",
            "remainingRows": sum(not_ready.values()),
            "remainingByStatus": dict(not_ready),
            "invalidatedEventCount": len(invalidated),
            "metrics": None,
        }

    eligible: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    excluded = 0
    for row in rows:
        final = adjudications[row["queueId"]]
        if row["kind"] == KIND_MUTANT and final.get("defectConfirmed") != "YES":
            excluded += 1
            continue
        eligible.append((row, final))

    by_id: dict[str, Mapping[str, Any]] = {}
    for result in qv_results:
        if result.get("decision") in DECISIONS:
            by_id[str(result.get("queueId"))] = result
    missing = [row["queueId"] for row, _ in eligible if row["queueId"] not in by_id]
    if missing:
        return {
            "status": "INCOMPLETE",
            "reason": "QV did not answer every eligible row",
            "missingQvRows": len(missing),
            "eligibleRows": len(eligible),
            "metrics": None,
        }

    row_gates = []
    for row, final in eligible:
        gate, code_error = pipeline_gate(row, by_id[row["queueId"]])
        row_gates.append(
            {
                "queueId": row["queueId"],
                "defective": _is_defective(final),
                "gate": gate,
                "codeError": code_error,
            }
        )
    defective = sum(item["defective"] for item in row_gates)
    return {
        "status": "EVALUATED",
        "evaluatedRows": len(eligible),
        "excludedUnconfirmedDrafts": excluded,
        "normalRows": len(eligible) - defective,
        "defectiveRows": defective,
        "metrics": {
            "pipeline": _pipeline_metrics(eligible, row_gates),
            "qvOnly": _qv_only_metrics(eligible, by_id),
        },
        "rowGates": row_gates,
        "notes": [
            "pipeline and qvOnly measure different things; do not combine them",
            "a rate is null when its denominator is zero",
        ],
    }


def _is_defective(final: Mapping[str, Any]) -> bool:
    return final["expectedDecision"] != ValidationDecision.APPROVE.value


def _defect_labels(row: Mapping[str, Any], final: Mapping[str, Any]) -> list[str]:
    labels = list(final.get("defectTypes") or [])
    if row["kind"] == KIND_MUTANT:
        labels.append(f"mutation:{row['mutationType']}")
    return labels


def pipeline_gate(
    row: Mapping[str, Any], qv: Mapping[str, Any]
) -> tuple[str, str | None]:
    """The gate that stops this row in ``QuestionGenerationService.generate()``.

    First pass only: REVISE counts as stopped, the revision loop is not run.
    """
    request, candidate, evidence = _qv_inputs(row)
    error = validate_question(
        candidate,
        request=request,
        evidence=evidence,
        existing=[],
        batch_questions=[candidate],
    )
    if error:
        return GATE_CODE, error
    if qv["decision"] != ValidationDecision.APPROVE.value:
        return GATE_QV_DECISION, None
    if qv.get("independentAnswerIndex") != candidate.correct_answer_index:
        return GATE_ANSWER_MISMATCH, None
    return GATE_PASSED, None


def _gate_counts(gates: Iterable[str]) -> dict[str, int]:
    counts = Counter(gates)
    return {gate: counts.get(gate, 0) for gate in GATES}


def _pipeline_metrics(
    eligible: list[tuple[Mapping[str, Any], Mapping[str, Any]]],
    row_gates: list[dict[str, Any]],
) -> dict[str, Any]:
    defective = [item["gate"] for item in row_gates if item["defective"]]
    normal = [item["gate"] for item in row_gates if not item["defective"]]
    by_type: dict[str, list[str]] = defaultdict(list)
    for (row, final), item in zip(eligible, row_gates, strict=True):
        if item["defective"]:
            for label in _defect_labels(row, final):
                by_type[label].append(item["gate"])

    def stopped_rate(gates: list[str]) -> float | None:
        return _rate(sum(gate != GATE_PASSED for gate in gates), len(gates))

    return {
        "defectDetectionRate": stopped_rate(defective),
        "falseRejectionRate": stopped_rate(normal),
        "gateCounts": _gate_counts(defective + normal),
        "byDefectType": {
            label: {
                "rows": len(gates),
                "rate": stopped_rate(gates),
                "gateCounts": _gate_counts(gates),
            }
            for label, gates in sorted(by_type.items())
        },
    }


def _same_qv_input_as_origin(row: Mapping[str, Any]) -> bool:
    """QV is never sent correctAnswerIndex, so it cannot see this defect."""
    return row["kind"] == KIND_MUTANT and row["changedFields"] == ["correctAnswerIndex"]


def _qv_only_metrics(
    eligible: list[tuple[Mapping[str, Any], Mapping[str, Any]]],
    by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    agree = decision_rows = input_identical = 0
    normal = normal_flagged = 0
    defective = defective_detected = 0
    by_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    answer_rows = answer_hits = 0
    for row, final in eligible:
        qv = by_id[row["queueId"]]
        if final.get("correctAnswerIndex") is not None:
            answer_rows += 1
            answer_hits += (
                qv.get("independentAnswerIndex") == final["correctAnswerIndex"]
            )
        if _same_qv_input_as_origin(row):
            input_identical += 1
            continue
        decision_rows += 1
        agree += qv["decision"] == final["expectedDecision"]
        flagged = qv["decision"] != ValidationDecision.APPROVE.value
        if _is_defective(final):
            defective += 1
            defective_detected += flagged
            for label in _defect_labels(row, final):
                by_type[label][0] += 1
                by_type[label][1] += flagged
        else:
            normal += 1
            normal_flagged += flagged
    return {
        "decisionRows": decision_rows,
        "excludedInputIdenticalRows": input_identical,
        "decisionAgreementRate": _rate(agree, decision_rows),
        "defectDetectionRate": _rate(defective_detected, defective),
        "defectDetectionByType": {
            label: {"rows": counts[0], "rate": _rate(counts[1], counts[0])}
            for label, counts in sorted(by_type.items())
        },
        "falseRejectionRate": _rate(normal_flagged, normal),
        "independentAnswerAccuracy": _rate(answer_hits, answer_rows),
        "independentAnswerRows": answer_rows,
    }


def _qv_inputs(
    row: Mapping[str, Any],
) -> tuple[GenerationRequest, GeneratedQuestion, list[EvidenceSource]]:
    request = row["request"]
    return (
        GenerationRequest.model_validate(
            {
                "topic": request["topic"],
                "difficulty": request["difficulty"],
                "questionCount": 1,
                "learningObjectives": request["learningObjectives"],
            }
        ),
        GeneratedQuestion.model_validate(row["question"]),
        [
            EvidenceSource(
                source_id=source["sourceId"],
                document_id=source["documentId"],
                document_version=source["documentVersion"],
                content=source["content"],
                publisher=source.get("publisher"),
            )
            for source in row["evidence"]
        ],
    )


def _usage_fields(usage: Any) -> dict[str, int | None]:
    values = usage if isinstance(usage, Mapping) else {}
    return {
        "inputTokens": values.get("input_tokens"),
        "outputTokens": values.get("output_tokens"),
    }


async def run_qv(rows: list[Mapping[str, Any]], service) -> list[dict[str, Any]]:
    """Run the existing QV call (prompt and decision values unchanged) on rows.

    ``service`` is a ``QuestionGenerationService``; its LLM decides whether the
    call is real or mock. Failures are recorded without a decision so the
    evaluation stays INCOMPLETE instead of guessing. Token counts are the ones
    the provider reported for that row's call, otherwise null.
    """
    results: list[dict[str, Any]] = []
    for row in rows:
        result: dict[str, Any] = {
            "queueId": row["queueId"],
            "decision": None,
            "independentAnswerIndex": None,
            "issueCount": None,
            "error": None,
            **_usage_fields(None),
        }
        results.append(result)
        try:
            request, candidate, evidence = _qv_inputs(row)
        except Exception as exc:
            result["error"] = type(exc).__name__
            continue
        try:
            verdict = await service._validate_question(
                request=request,
                candidate=candidate,
                evidence=evidence,
                existing=[],
            )
            result["decision"] = verdict.decision.value
            result["independentAnswerIndex"] = verdict.independent_answer_index
            result["issueCount"] = len(verdict.issues)
        except Exception as exc:
            result["error"] = type(exc).__name__
        # A response that failed schema checks was still billed, so keep its usage.
        result.update(_usage_fields(getattr(service.llm, "last_usage", None)))
    return results
