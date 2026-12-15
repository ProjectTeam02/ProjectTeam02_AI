"""M2: QV 평가 전 사람 검수 큐, 규칙 변형 초안, 2인 검수·조정, 평가 하네스.

합성 픽스처만 쓰고 외부 호출이 없다.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from app.core.config import Settings
from app.evaluation import qv_review as qr
from app.question_generation.service import QuestionGenerationService
from scripts import qv_review as cli

EVIDENCE = [
    {
        "source_id": "SYN-SRC-1",
        "document_id": "SYN-DOC-1",
        "document_version": "v1",
        "content": "합성 근거 1: 물가가 계속 오르는 현상을 인플레이션이라고 한다.",
        "review_status": "approved",
        "publisher": "합성 발행처",
    },
    {
        "source_id": "SYN-SRC-2",
        "document_id": "SYN-DOC-2",
        "document_version": "v1",
        "content": "합성 근거 2: 물가가 계속 내리는 현상을 디플레이션이라고 한다.",
        "review_status": "approved",
    },
    {
        "source_id": "SYN-SRC-3",
        "document_id": "SYN-DOC-3",
        "document_version": "v1",
        "content": "합성 근거 3: 이 문서는 문항과 관련이 없는 합성 문장이다.",
        "review_status": "approved",
    },
]

ITEMS = [
    {
        "itemId": "SYN-Q1",
        "topic": "합성 주제",
        "difficulty": "EASY",
        "questionType": "CONCEPT",
        "question": "합성 문항 1: 물가가 지속적으로 오르는 현상은?",
        "choices": ["인플레이션", "디플레이션", "스태그네이션", "리세션"],
        "correctAnswerIndex": 0,
        "explanation": "합성 해설 1: 지속적인 물가 상승은 인플레이션이다.",
        "learningObjective": "합성 목표",
        "sourceIds": ["SYN-SRC-1"],
    },
    {
        "itemId": "SYN-Q2",
        "topic": "합성 주제",
        "difficulty": "EASY",
        "questionType": "CONCEPT",
        "question": "합성 문항 2: 물가가 지속적으로 내리는 현상은?",
        "choices": ["인플레이션", "디플레이션", "스태그네이션", "리세션"],
        "correctAnswerIndex": 1,
        "explanation": "합성 해설 2: 지속적인 물가 하락은 디플레이션이다.",
        "learningObjective": "합성 목표",
        "sourceIds": ["SYN-SRC-2"],
    },
]


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


@pytest.fixture()
def files(tmp_path: Path):
    return (
        write_jsonl(tmp_path / "items.jsonl", ITEMS),
        write_jsonl(tmp_path / "evidence.jsonl", EVIDENCE),
    )


@pytest.fixture()
def queue(files):
    items, evidence = files
    rows, summary = qr.build_queue(
        qr.load_sample_items(items),
        qr.load_evidence(evidence),
        source_file_sha256="test",
    )
    return rows, summary


def by_id(rows):
    return {row["queueId"]: row for row in rows}


def approve_values(row):
    source = row["evidence"][0]
    return {
        **{field: "YES" for field in qr.CHECK_FIELDS},
        "expectedDecision": "APPROVE",
        "defectTypes": [],
        "correctAnswerIndex": row["question"]["correctAnswerIndex"],
        "evidenceQuotes": [
            {"sourceId": source["sourceId"], "quote": source["content"]}
        ],
    }


def defect_values(row, confirmed="YES", original_index=None):
    defect = qr.MUTATION_DEFECT.get(row["mutationType"], "OTHER")
    return {
        "answerCorrect": "NO" if defect == "WRONG_ANSWER" else "YES",
        "answerUnique": "NO" if defect == "DUPLICATE_CHOICES" else "YES",
        "explanationSupportsAnswer": "NO",
        "sourcesSupport": "NO",
        "objectiveAndDifficultyFit": "YES",
        "expectedDecision": "REJECT",
        "defectTypes": [defect],
        "correctAnswerIndex": original_index,
        "evidenceQuotes": [],
        "defectConfirmed": confirmed,
    }


def review_all(rows, *, unconfirmed: set[str] = frozenset()):
    """Two reviewers and an adjudication for every row (test helper only)."""
    originals = {row["itemId"]: row for row in rows if row["kind"] == qr.KIND_ORIGINAL}
    events: list[dict] = []
    for row in rows:
        if row["kind"] == qr.KIND_ORIGINAL:
            values = approve_values(row)
        else:
            index = originals[row["itemId"]]["question"]["correctAnswerIndex"]
            confirmed = "NO" if row["queueId"] in unconfirmed else "YES"
            values = defect_values(row, confirmed, index)
        events.append(qr.create_review_event(row, "reviewer-a", values))
        events.append(qr.create_review_event(row, "reviewer-b", values))
        events.append(
            qr.create_adjudication_event(
                row, "adjudicator", {**values, "notes": "합성 조정"}, events
            )
        )
    return events


# --- 큐 ------------------------------------------------------------------------


def test_queue_has_originals_and_four_draft_types_all_pending(queue):
    rows, summary = queue
    assert summary["originalCount"] == 2
    assert summary["mutantCount"] == 8
    assert summary["mutantsByType"] == {t: 2 for t in qr.MUTATION_TYPES}
    assert all(row["initialStatus"] == qr.STATUS_PENDING for row in rows)
    # 검수 값은 큐에 쓰지 않는다.
    for row in rows:
        assert not {"expectedDecision", "defectTypes", "answerCorrect"} & set(row)
    status = qr.queue_status(rows, [])
    assert status["statusCounts"][qr.STATUS_PENDING] == 10


def test_drafts_change_only_the_rule_field_and_keep_origin(queue):
    rows = by_id(queue[0])
    original = rows["SYN-Q1-O"]["question"]
    swap = rows["SYN-Q1-M-ANSWER_INDEX_SWAP"]
    assert swap["originItemId"] == "SYN-Q1"
    assert swap["question"]["correctAnswerIndex"] == 1
    assert swap["changedFields"] == ["correctAnswerIndex"]
    explanation = rows["SYN-Q1-M-EXPLANATION_SWAP"]["question"]["explanation"]
    assert explanation == ITEMS[1]["explanation"]
    unrelated = rows["SYN-Q1-M-UNRELATED_SOURCE"]
    assert unrelated["question"]["sourceIds"] == ["SYN-SRC-2"]
    assert unrelated["evidence"][0]["sourceId"] == "SYN-SRC-2"
    choices = rows["SYN-Q1-M-DUPLICATE_CHOICES"]["question"]["choices"]
    assert len(set(choices)) == 3
    assert choices[original["correctAnswerIndex"]] == original["choices"][0]
    # 원본 행의 문항은 바뀌지 않는다.
    assert original == {key: ITEMS[0][key] for key in original}


def test_explanation_swap_is_skipped_with_a_single_item(files):
    items, evidence = files
    rows, summary = qr.build_queue(
        qr.load_sample_items(items)[:1],
        qr.load_evidence(evidence),
        source_file_sha256="x",
    )
    assert any(s["type"] == qr.EXPLANATION_SWAP for s in summary["skippedMutations"])
    assert qr.EXPLANATION_SWAP not in summary["mutantsByType"]


def test_definition_records_are_not_accepted_as_questions(tmp_path: Path):
    path = write_jsonl(
        tmp_path / "terms.jsonl",
        [
            {
                "id": "T1",
                "keyword": "합성어",
                "definition": "합성 정의",
                "source_code": "X",
            }
        ],
    )
    with pytest.raises(ValueError, match="not a question"):
        qr.load_sample_items(path)


def test_queue_file_is_never_overwritten(tmp_path: Path):
    path = tmp_path / "queue.jsonl"
    qr.write_jsonl_new(path, [{"a": 1}])
    with pytest.raises(FileExistsError):
        qr.write_jsonl_new(path, [{"a": 2}])


# --- 검수 값 검증 -----------------------------------------------------------------


def test_review_rules_reject_inconsistent_values(queue):
    rows = by_id(queue[0])
    original = rows["SYN-Q1-O"]
    good = approve_values(original)
    qr.create_review_event(original, "reviewer-a", good)

    with pytest.raises(ValueError, match="APPROVE requires"):
        qr.create_review_event(original, "r", {**good, "answerUnique": "NO"})
    with pytest.raises(ValueError, match="not in source"):
        qr.create_review_event(
            original,
            "r",
            {
                **good,
                "evidenceQuotes": [{"sourceId": "SYN-SRC-1", "quote": "없는 문장"}],
            },
        )
    with pytest.raises(ValueError, match="requires at least one evidence quote"):
        qr.create_review_event(original, "r", {**good, "evidenceQuotes": []})
    with pytest.raises(ValueError, match="defect type"):
        qr.create_review_event(original, "r", {**good, "expectedDecision": "REVISE"})
    mutant = rows["SYN-Q1-M-ANSWER_INDEX_SWAP"]
    with pytest.raises(ValueError, match="defectConfirmed"):
        qr.create_review_event(
            mutant, "r", {**defect_values(mutant, "YES", 0), "defectConfirmed": None}
        )


def test_whitespace_differences_in_quotes_are_allowed(queue):
    original = by_id(queue[0])["SYN-Q1-O"]
    content = original["evidence"][0]["content"]
    quote = content.replace(" ", "   \n", 1)
    values = {
        **approve_values(original),
        "evidenceQuotes": [{"sourceId": "SYN-SRC-1", "quote": quote}],
    }
    event = qr.create_review_event(original, "reviewer-a", values)
    assert event["evidenceQuotes"][0]["quote"] == content


def test_adjudication_needs_two_different_reviewers(queue):
    original = by_id(queue[0])["SYN-Q1-O"]
    values = approve_values(original)
    events = [
        qr.create_review_event(original, "reviewer-a", values),
        qr.create_review_event(original, "reviewer-a", values),
    ]
    with pytest.raises(ValueError, match="two different people"):
        qr.create_adjudication_event(original, "adj", {**values, "notes": "x"}, events)
    events.append(qr.create_review_event(original, "reviewer-b", values))
    with pytest.raises(ValueError, match="notes"):
        qr.create_adjudication_event(original, "adj", values, events)
    event = qr.create_adjudication_event(
        original, "adj", {**values, "notes": "x"}, events
    )
    assert event["reviewerIds"] == ["reviewer-a", "reviewer-b"]


def test_status_projection_and_disagreement_count(queue):
    rows = queue[0]
    original = by_id(rows)["SYN-Q1-O"]
    values = approve_values(original)
    mutant = by_id(rows)["SYN-Q1-M-ANSWER_INDEX_SWAP"]
    events = [
        qr.create_review_event(original, "reviewer-a", values),
        qr.create_review_event(mutant, "reviewer-a", defect_values(mutant, "YES", 0)),
        qr.create_review_event(mutant, "reviewer-b", defect_values(mutant, "NO", 0)),
    ]
    status = qr.queue_status(rows, events)
    assert status["statusCounts"] == {
        qr.STATUS_PENDING: 8,
        qr.STATUS_IN_REVIEW: 1,
        qr.STATUS_NEEDS_ADJUDICATION: 1,
        qr.STATUS_ADJUDICATED: 0,
    }
    assert status["rowsWithReviewerDisagreement"] == 1


# --- 평가 하네스 ------------------------------------------------------------------


def qv_answers(rows, decision_for):
    return [
        {
            "queueId": row["queueId"],
            "decision": decision_for(row),
            "independentAnswerIndex": 0,
        }
        for row in rows
    ]


def test_not_evaluated_when_rows_are_not_adjudicated(queue):
    rows = queue[0]
    events = review_all(rows)
    # 마지막 행은 한 사람만 본 상태로 되돌린다.
    last = rows[-1]["queueId"]
    partial = [
        event
        for event in events
        if not (event["queueId"] == last and event.get("reviewerId") != "reviewer-a")
    ]
    report = qr.evaluate_qv(rows, partial, qv_answers(rows, lambda r: "APPROVE"))
    assert report["status"] == "NOT_EVALUATED"
    assert report["metrics"] is None
    assert report["remainingRows"] == 1
    assert report["remainingByStatus"] == {qr.STATUS_IN_REVIEW: 1}


def test_incomplete_when_qv_misses_a_row(queue):
    rows = queue[0]
    events = review_all(rows)
    answers = qv_answers(rows, lambda r: "APPROVE")[:-1]
    answers.append({"queueId": rows[-1]["queueId"], "decision": None})
    report = qr.evaluate_qv(rows, events, answers)
    assert report["status"] == "INCOMPLETE"
    assert report["missingQvRows"] == 1
    assert report["metrics"] is None


def test_metrics_after_full_adjudication(queue):
    rows = queue[0]
    unconfirmed = {"SYN-Q2-M-EXPLANATION_SWAP"}
    events = review_all(rows, unconfirmed=unconfirmed)

    def decision(row):
        if row["kind"] == qr.KIND_ORIGINAL:
            return "REVISE" if row["itemId"] == "SYN-Q2" else "APPROVE"
        # QV misses every duplicate-choice draft.
        return "APPROVE" if row["mutationType"] == qr.DUPLICATE_CHOICES else "REJECT"

    report = qr.evaluate_qv(rows, events, qv_answers(rows, decision))
    assert report["status"] == "EVALUATED"
    assert report["excludedUnconfirmedDrafts"] == 1
    assert report["evaluatedRows"] == 9
    assert report["normalRows"] == 2
    assert report["defectiveRows"] == 7
    metrics = report["metrics"]["qvOnly"]
    # 정답 번호만 바꾼 2행은 QV 입력이 원본과 같아 판정 지표에서 빠진다.
    # 일치: 원본 1(Q1) + 결함 3(중복 보기 2건 제외) = 4 / 7
    assert metrics["decisionAgreementRate"] == round(4 / 7, 4)
    assert metrics["defectDetectionRate"] == round(3 / 5, 4)
    assert metrics["falseRejectionRate"] == 0.5
    by_type = metrics["defectDetectionByType"]
    assert by_type["mutation:DUPLICATE_CHOICES"] == {"rows": 2, "rate": 0.0}
    assert by_type["mutation:EXPLANATION_SWAP"] == {"rows": 1, "rate": 1.0}
    # 독립 풀이는 모두 0번이다.
    # Q1 계열(확정 정답 0) 5행은 맞고, Q2 계열(확정 정답 1) 4행은 틀린다.
    assert metrics["independentAnswerRows"] == 9
    assert metrics["independentAnswerAccuracy"] == round(5 / 9, 4)


class SequenceLLM:
    """모의 QV LLM: 정해진 응답을 차례로 돌려준다."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    async def complete_json(self, *, system_prompt, user_payload):
        del system_prompt, user_payload
        response = self.responses[self.calls]
        self.calls += 1
        if isinstance(response, Exception):
            raise response
        return response


def test_run_qv_records_decisions_and_failures(queue):
    rows = queue[0][:3]
    approve = {
        "decision": "APPROVE",
        "independentAnswerIndex": 0,
        "issues": [],
        "feedback": "",
    }
    reject = {
        "decision": "REJECT",
        "independentAnswerIndex": 0,
        "issues": ["합성 이슈"],
        "feedback": "합성 피드백",
    }
    llm = SequenceLLM([approve, reject, RuntimeError("provider down")])
    service = QuestionGenerationService(settings=Settings(_env_file=None), llm=llm)
    results = asyncio.run(qr.run_qv(rows, service))
    assert [r["decision"] for r in results] == ["APPROVE", "REJECT", None]
    assert results[2]["error"] == "RuntimeError"
    assert llm.calls == 3


# --- 파이프라인 관문과 QV 단독 지표 ---------------------------------------------


class InputOnlyValidator:
    """모의 검증자. QV 입력만 보고 원본과 다르면 거부한다.

    ``approve_all``이면 정답은 맞히면서 모두 승인한다.
    """

    def __init__(self, approve_all=False, usage=None):
        self.approve_all = approve_all
        self.usage = usage
        self.last_usage = None

    async def complete_json(self, *, system_prompt, user_payload):
        del system_prompt
        asked = user_payload["question"]
        assert "correctAnswerIndex" not in asked
        original = next(i for i in ITEMS if i["question"] == asked["question"])
        ok = self.approve_all or all(
            asked[key] == original[key]
            for key in ("choices", "explanation", "sourceIds")
        )
        self.last_usage = self.usage
        return {
            "decision": "APPROVE" if ok else "REJECT",
            "independentAnswerIndex": original["correctAnswerIndex"],
            "issues": [] if ok else ["합성 이슈"],
            "feedback": "" if ok else "합성 피드백",
        }


def evaluate_with(rows, llm):
    service = QuestionGenerationService(settings=Settings(_env_file=None), llm=llm)
    results = asyncio.run(qr.run_qv(rows, service))
    return qr.evaluate_qv(rows, review_all(rows), results)


def test_perfect_validator_detects_every_defect_in_the_pipeline(queue):
    report = evaluate_with(queue[0], InputOnlyValidator())
    pipeline = report["metrics"]["pipeline"]
    assert pipeline["defectDetectionRate"] == 1.0
    assert pipeline["falseRejectionRate"] == 0.0
    assert pipeline["gateCounts"] == {
        "CODE": 2,
        "QV_DECISION": 4,
        "ANSWER_MISMATCH": 2,
        "PASSED": 2,
    }
    swap = pipeline["byDefectType"]["mutation:ANSWER_INDEX_SWAP"]
    assert swap["rate"] == 1.0
    assert swap["gateCounts"]["ANSWER_MISMATCH"] == 2
    gates = {item["queueId"]: item["gate"] for item in report["rowGates"]}
    assert gates["SYN-Q1-O"] == "PASSED"
    assert gates["SYN-Q1-M-DUPLICATE_CHOICES"] == "CODE"
    assert gates["SYN-Q1-M-EXPLANATION_SWAP"] == "QV_DECISION"
    assert gates["SYN-Q1-M-ANSWER_INDEX_SWAP"] == "ANSWER_MISMATCH"

    # QV에 보이지 않는 결함은 QV 단독 판정 지표에서 빼고 건수를 적는다.
    qv_only = report["metrics"]["qvOnly"]
    assert qv_only["excludedInputIdenticalRows"] == 2
    assert qv_only["decisionRows"] == 8
    assert qv_only["decisionAgreementRate"] == 1.0
    assert qv_only["defectDetectionRate"] == 1.0
    assert "mutation:ANSWER_INDEX_SWAP" not in qv_only["defectDetectionByType"]


def test_approve_everything_validator_misses_content_defects(queue):
    report = evaluate_with(queue[0], InputOnlyValidator(approve_all=True))
    by_type = report["metrics"]["pipeline"]["byDefectType"]
    assert by_type["mutation:EXPLANATION_SWAP"]["rate"] == 0.0
    assert by_type["mutation:UNRELATED_SOURCE"]["rate"] == 0.0
    assert by_type["mutation:ANSWER_INDEX_SWAP"]["rate"] == 1.0
    assert by_type["mutation:DUPLICATE_CHOICES"]["rate"] == 1.0
    assert report["metrics"]["qvOnly"]["defectDetectionRate"] == 0.0


def test_adjudicator_must_not_be_a_reviewer_of_the_row(queue):
    original = by_id(queue[0])["SYN-Q1-O"]
    values = {**approve_values(original), "notes": "합성 조정"}
    events = [
        qr.create_review_event(original, name, values)
        for name in ("reviewer-a", "reviewer-b")
    ]
    with pytest.raises(ValueError, match="independent from the reviewers"):
        qr.create_adjudication_event(original, " reviewer-a ", values, events)


def test_records_for_changed_questions_do_not_count(queue):
    rows = queue[0]
    events = review_all(rows)
    changed = json.loads(json.dumps(rows))
    changed[0]["question"]["explanation"] += " 바뀐 문장"
    before = json.dumps(events, sort_keys=True)

    status = qr.queue_status(changed, events)
    assert status["invalidatedEventCount"] == 3
    assert status["statusCounts"][qr.STATUS_PENDING] == 1
    assert status["statusCounts"][qr.STATUS_ADJUDICATED] == 9
    assert qr.queue_status(rows, events)["invalidatedEventCount"] == 0

    report = qr.evaluate_qv(changed, events, qv_answers(rows, lambda r: "APPROVE"))
    assert report["status"] == "NOT_EVALUATED"
    assert report["remainingByStatus"] == {qr.STATUS_PENDING: 1}
    # 무효가 된 검수로는 조정할 수 없다.
    values = {**approve_values(changed[0]), "notes": "합성 조정"}
    with pytest.raises(ValueError, match="two different people"):
        qr.create_adjudication_event(changed[0], "adj", values, events)
    assert json.dumps(events, sort_keys=True) == before


def test_run_qv_records_provider_usage_through_the_call_limiter(queue):
    rows = queue[0][:2]
    usage = {"input_tokens": 120, "output_tokens": 30}
    limited = cli._CallLimitedLLM(InputOnlyValidator(usage=usage), max_calls=1)
    service = QuestionGenerationService(settings=Settings(_env_file=None), llm=limited)
    first, refused = asyncio.run(qr.run_qv(rows, service))
    assert (first["inputTokens"], first["outputTokens"]) == (120, 30)
    # 상한에 걸려 호출하지 않은 행에 앞 행의 값이 남지 않는다.
    assert refused["error"] == "RuntimeError"
    assert (refused["inputTokens"], refused["outputTokens"]) == (None, None)


def test_run_qv_usage_is_null_when_not_reported_or_not_called(queue):
    rows = json.loads(json.dumps(queue[0][:2]))
    service = QuestionGenerationService(
        settings=Settings(_env_file=None), llm=InputOnlyValidator()
    )
    assert asyncio.run(qr.run_qv(rows[:1], service))[0]["inputTokens"] is None

    # 문항 형식이 깨져 호출 전에 실패한 행도 앞 행의 값을 물려받지 않는다.
    rows[1]["question"]["choices"] = []
    service.llm = InputOnlyValidator(usage={"input_tokens": 1, "output_tokens": 2})
    called, broken = asyncio.run(qr.run_qv(rows, service))
    assert called["inputTokens"] == 1
    assert broken["error"] == "ValidationError"
    assert broken["inputTokens"] is None


# --- CLI ------------------------------------------------------------------------


def test_cli_flow_keeps_source_file_unchanged(files, tmp_path: Path, capsys):
    items, evidence = files
    before = items.read_bytes()
    queue_path = tmp_path / "q" / "queue.jsonl"
    events_path = tmp_path / "q" / "events.jsonl"
    assert (
        cli.main(
            [
                "build-queue",
                "--items",
                str(items),
                "--evidence",
                str(evidence),
                "--output",
                str(queue_path),
            ]
        )
        == 0
    )
    assert items.read_bytes() == before
    with pytest.raises(FileExistsError):
        cli.main(
            [
                "build-queue",
                "--items",
                str(items),
                "--evidence",
                str(evidence),
                "--output",
                str(queue_path),
            ]
        )

    capsys.readouterr()
    cli.main(["template", "--queue", str(queue_path), "--queue-id", "SYN-Q1-O"])
    template = json.loads(capsys.readouterr().out)
    assert template["expectedDecision"] is None
    assert "defectConfirmed" not in template

    rows = qr.read_records(queue_path)
    answers = tmp_path / "a.json"
    answers.write_text(
        json.dumps(approve_values(by_id(rows)["SYN-Q1-O"]), ensure_ascii=False),
        encoding="utf-8",
    )
    for reviewer in ("reviewer-a", "reviewer-b"):
        cli.main(
            [
                "review",
                "--queue",
                str(queue_path),
                "--events",
                str(events_path),
                "--queue-id",
                "SYN-Q1-O",
                "--reviewer-id",
                reviewer,
                "--answers",
                str(answers),
            ]
        )
    final = tmp_path / "final.json"
    final.write_text(
        json.dumps({**approve_values(by_id(rows)["SYN-Q1-O"]), "notes": "합성"}),
        encoding="utf-8",
    )
    cli.main(
        [
            "adjudicate",
            "--queue",
            str(queue_path),
            "--events",
            str(events_path),
            "--queue-id",
            "SYN-Q1-O",
            "--adjudicator-id",
            "adj",
            "--answers",
            str(final),
        ]
    )
    capsys.readouterr()
    cli.main(["status", "--queue", str(queue_path), "--events", str(events_path)])
    status = json.loads(capsys.readouterr().out)
    assert status["statusCounts"][qr.STATUS_ADJUDICATED] == 1
    assert status["statusCounts"][qr.STATUS_PENDING] == 9

    cli.main(
        [
            "evaluate",
            "--queue",
            str(queue_path),
            "--events",
            str(events_path),
            "--qv-results",
            str(tmp_path / "none.jsonl"),
        ]
    )
    assert json.loads(capsys.readouterr().out)["status"] == "NOT_EVALUATED"


def test_cli_rejects_invalid_review_without_writing(files, tmp_path: Path):
    items, evidence = files
    queue_path = tmp_path / "queue.jsonl"
    events_path = tmp_path / "events.jsonl"
    cli.main(
        [
            "build-queue",
            "--items",
            str(items),
            "--evidence",
            str(evidence),
            "--output",
            str(queue_path),
        ]
    )
    answers = tmp_path / "bad.json"
    answers.write_text(json.dumps({"expectedDecision": "APPROVE"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="not recorded"):
        cli.main(
            [
                "review",
                "--queue",
                str(queue_path),
                "--events",
                str(events_path),
                "--queue-id",
                "SYN-Q1-O",
                "--reviewer-id",
                "a",
                "--answers",
                str(answers),
            ]
        )
    assert not events_path.exists()


def test_cli_run_qv_is_dry_run_without_execute(files, tmp_path: Path, capsys):
    items, evidence = files
    queue_path = tmp_path / "queue.jsonl"
    cli.main(
        [
            "build-queue",
            "--items",
            str(items),
            "--evidence",
            str(evidence),
            "--output",
            str(queue_path),
        ]
    )
    capsys.readouterr()
    output = tmp_path / "qv.jsonl"
    cli.main(["run-qv", "--queue", str(queue_path), "--output", str(output)])
    assert "dry run: QV would be called 10 time(s)" in capsys.readouterr().out
    assert not output.exists()
    with pytest.raises(SystemExit, match="--max-calls"):
        cli.main(
            [
                "run-qv",
                "--queue",
                str(queue_path),
                "--output",
                str(output),
                "--execute",
                "--max-calls",
                "3",
            ]
        )
