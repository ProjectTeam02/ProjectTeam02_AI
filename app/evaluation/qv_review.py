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
from app.schemas.question_generation import (
    EvidenceSource,
    GeneratedQuestion,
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

REVIEW_EVENT = "QV_ITEM_REVIEW"
ADJUDICATION_EVENT = "QV_ITEM_ADJUDICATION"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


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
        "questionSha256": sha256_text(json.dumps(row["question"], sort_keys=True)),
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
    reviewers = latest_reviews(events).get(row["queueId"], {})
    if len(reviewers) < 2:
        raise ValueError("adjudication needs reviews from two different people")
    if not str(values.get("notes") or "").strip():
        raise ValueError("adjudication notes are required")
    return {
        "schema": EVENT_SCHEMA,
        "eventType": ADJUDICATION_EVENT,
        "queueId": row["queueId"],
        "questionSha256": sha256_text(json.dumps(row["question"], sort_keys=True)),
        "adjudicatorId": adjudicator_id,
        "reviewerIds": sorted(reviewers),
        "notes": str(values["notes"]),
        "createdAt": utc_now(),
        **_validate_judgement(row, values),
    }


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
    reviews = latest_reviews(events)
    adjudications = latest_adjudications(events)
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
    reviews = latest_reviews(events)
    adjudications = latest_adjudications(events)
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

    agree = 0
    normal = normal_flagged = 0
    defective = defective_detected = 0
    by_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    answer_rows = answer_hits = 0
    for row, final in eligible:
        qv = by_id[row["queueId"]]
        agree += qv["decision"] == final["expectedDecision"]
        is_defective = final["expectedDecision"] != "APPROVE"
        flagged = qv["decision"] != "APPROVE"
        if is_defective:
            defective += 1
            defective_detected += flagged
            types = list(final.get("defectTypes") or [])
            if row["kind"] == KIND_MUTANT:
                types.append(f"mutation:{row['mutationType']}")
            for defect in types:
                by_type[defect][0] += 1
                by_type[defect][1] += flagged
        else:
            normal += 1
            normal_flagged += flagged
        if final.get("correctAnswerIndex") is not None:
            answer_rows += 1
            answer_hits += (
                qv.get("independentAnswerIndex") == final["correctAnswerIndex"]
            )

    return {
        "status": "EVALUATED",
        "evaluatedRows": len(eligible),
        "excludedUnconfirmedDrafts": excluded,
        "normalRows": normal,
        "defectiveRows": defective,
        "metrics": {
            "decisionAgreementRate": _rate(agree, len(eligible)),
            "defectDetectionRate": _rate(defective_detected, defective),
            "defectDetectionByType": {
                defect: {"rows": counts[0], "rate": _rate(counts[1], counts[0])}
                for defect, counts in sorted(by_type.items())
            },
            "falseRejectionRate": _rate(normal_flagged, normal),
            "independentAnswerAccuracy": _rate(answer_hits, answer_rows),
            "independentAnswerRows": answer_rows,
        },
        "notes": [
            "defectDetectionRate is null when there are no defective rows",
            "falseRejectionRate is null when there are no normal rows",
        ],
    }


async def run_qv(rows: list[Mapping[str, Any]], service) -> list[dict[str, Any]]:
    """Run the existing QV call (prompt and decision values unchanged) on rows.

    ``service`` is a ``QuestionGenerationService``; its LLM decides whether the
    call is real or mock. Failures are recorded without a decision so the
    evaluation stays INCOMPLETE instead of guessing.
    """
    from app.schemas.question_generation import GenerationRequest

    results: list[dict[str, Any]] = []
    for row in rows:
        request = row["request"]
        evidence = [
            EvidenceSource(
                source_id=source["sourceId"],
                document_id=source["documentId"],
                document_version=source["documentVersion"],
                content=source["content"],
                publisher=source.get("publisher"),
            )
            for source in row["evidence"]
        ]
        try:
            candidate = GeneratedQuestion.model_validate(row["question"])
            verdict = await service._validate_question(
                request=GenerationRequest.model_validate(
                    {
                        "topic": request["topic"],
                        "difficulty": request["difficulty"],
                        "questionCount": 1,
                        "learningObjectives": request["learningObjectives"],
                    }
                ),
                candidate=candidate,
                evidence=evidence,
                existing=[],
            )
            results.append(
                {
                    "queueId": row["queueId"],
                    "decision": verdict.decision.value,
                    "independentAnswerIndex": verdict.independent_answer_index,
                    "issueCount": len(verdict.issues),
                    "error": None,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "queueId": row["queueId"],
                    "decision": None,
                    "independentAnswerIndex": None,
                    "issueCount": None,
                    "error": type(exc).__name__,
                }
            )
    return results
