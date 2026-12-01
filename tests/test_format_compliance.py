"""형식 준수 지표(T5-1) 테스트. 외부 호출 없음."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from app.evaluation.format_compliance import (
    analyze_answer,
    case_source_pairs,
    summarize,
)

GOOD = (
    "기준금리는 한국은행이 금융기관과 거래할 때 기준이 되는 정책금리예요.\n"
    "쉽게 말하면 나라 전체 이자의 출발점이에요.\n"
    "그래서 기준금리가 오르면 대출금리도 따라 오르는 경향이 있어요.\n"
    "월급에서 대출 이자를 내는 상황을 떠올려 보세요.\n"
    "기준금리가 내려가면 예금금리는 어떻게 될지 설명해 볼래요?\n"
    "[출처: DOC-RATE/DOC-RATE:1]"
)


def row(answer, grounding="GROUNDED", status="ok", case_id="C1", **extra):
    return {
        "case_id": case_id,
        "model_id": "m",
        "prompt_version": "tutor-v3-teaching-moves",
        "status": status,
        "answer": answer,
        "grounding_status": grounding,
        **extra,
    }


def test_v3_shaped_answer_passes_every_check():
    result = analyze_answer(GOOD, ["ECON_RATE"])
    assert result.citation_on_last_line
    assert result.single_check_question_before_citation
    assert result.sentence_count_in_range
    assert result.no_markdown
    assert result.no_internal_ids_outside_citation
    assert result.sentence_count == 5


def test_citation_not_on_last_line_or_repeated_fails():
    moved = GOOD.replace("\n[출처: DOC-RATE/DOC-RATE:1]", "") + (
        "\n[출처: DOC-RATE/DOC-RATE:1]\n추가 설명이에요."
    )
    assert not analyze_answer(moved).citation_on_last_line
    inline = GOOD.replace("정책금리예요.", "정책금리예요 [출처: DOC-RATE/DOC-RATE:1].")
    assert not analyze_answer(inline).citation_on_last_line


def test_question_count_and_position():
    none = GOOD.replace("설명해 볼래요?", "설명해 보세요.")
    assert not analyze_answer(none).single_check_question_before_citation
    two = GOOD.replace("떠올려 보세요.", "떠올려 볼까요?")
    assert not analyze_answer(two).single_check_question_before_citation
    early = (
        "기준금리가 뭘까요?\n기준금리는 정책금리예요.\n대출금리가 따라 올라요.\n"
        "예금금리도 올라요.\n[출처: D/C]"
    )
    assert not analyze_answer(early).single_check_question_before_citation


def test_sentence_count_bounds():
    short = "기준금리는 정책금리예요. 어떻게 될까요?\n[출처: D/C]"
    assert not analyze_answer(short).sentence_count_in_range
    long = " ".join(["문장이에요."] * 8) + " 어떻게 될까요?\n[출처: D/C]"
    assert not analyze_answer(long).sentence_count_in_range


def test_markdown_detection():
    assert not analyze_answer("**기준금리**는 정책금리예요.\n[출처: D/C]").no_markdown
    assert not analyze_answer("# 제목\n본문이에요.\n[출처: D/C]").no_markdown
    assert not analyze_answer("| a | b |\n[출처: D/C]").no_markdown
    assert not analyze_answer("* 항목\n[출처: D/C]").no_markdown
    assert analyze_answer("A-B 비교예요.\n[출처: D/C]").no_markdown


def test_internal_id_only_allowed_in_citation_line():
    leaked = GOOD.replace("정책금리예요.", "정책금리(ECON_RATE)예요.")
    assert not analyze_answer(leaked, ["ECON_RATE"]).no_internal_ids_outside_citation
    in_citation = GOOD.replace("DOC-RATE/DOC-RATE:1", "ECON_RATE/DOC-RATE:1")
    assert analyze_answer(in_citation, ["ECON_RATE"]).no_internal_ids_outside_citation


def test_summarize_uses_grounding_status_for_holds_and_returns_ratios_only():
    rows = [
        row(GOOD),
        row(GOOD.replace("설명해 볼래요?", "설명해 보세요."), case_id="C2"),
        row("보류 문구", grounding="INSUFFICIENT", case_id="C3"),
        row(None, status="error", case_id="C4"),
    ]
    summary = summarize(rows, {"C1": {"conceptCode": "ECON_RATE"}})
    assert summary["row_count"] == 4
    assert summary["error_count"] == 1
    assert summary["hold_count"] == 1
    assert summary["hold_rate"] == round(1 / 3, 4)
    assert summary["delivered_count"] == 2
    assert summary["format"]["single_check_question_before_citation"] == 0.5
    assert summary["format"]["citation_on_last_line"] == 1.0
    assert summary["all_format_checks_rate"] == 0.5
    assert "보류 문구" not in json.dumps(summary, ensure_ascii=False)
    assert "기준금리" not in json.dumps(summary, ensure_ascii=False)


def test_summarize_empty_returns_none_ratios():
    summary = summarize([])
    assert summary["hold_rate"] is None
    assert summary["format"]["no_markdown"] is None


def test_report_script_groups_by_prompt_version(tmp_path: Path):
    results = tmp_path / "results.jsonl"
    rows = [row(GOOD), {**row(GOOD), "prompt_version": "tutor-v2-x"}]
    results.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows),
        encoding="utf-8",
    )
    script = Path(__file__).resolve().parents[1] / "scripts/format_compliance_report.py"
    output = subprocess.run(
        [sys.executable, str(script), str(results)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    groups = json.loads(output)["groups"]
    assert [group["prompt_version"] for group in groups] == [
        "tutor-v2-x",
        "tutor-v3-teaching-moves",
    ]


NAMED = (
    "한국은행 자료의 '기준금리' 항목에는 기준금리가 정책금리라고 나와 있어요.\n"
    "쉽게 말하면 나라 전체 이자의 출발점이에요.\n"
    "그래서 기준금리가 오르면 대출금리도 따라 오르는 경향이 있어요.\n"
    "월급에서 대출 이자를 내는 상황을 떠올려 보세요.\n"
    "기준금리가 내려가면 예금금리는 어떻게 될지 설명해 볼래요?\n"
    "[출처: DOC-RATE/DOC-RATE:1]"
)
CASE_WITH_NAMES = {
    "caseId": "C1",
    "corpus": [
        {"documentId": "DOC-RATE", "title": "기준금리", "publisher": "한국은행"},
        {"documentId": "DOC-OTHER", "title": "환율", "publisher": "KDI"},
    ],
}


def test_v3_shaped_answer_passes_new_checks():
    result = analyze_answer(GOOD)
    assert result.no_admin_fields
    assert result.no_exclamation_or_emoji
    # 근거 이름이 주어지지 않으면 해당 없음(None)이다.
    assert result.names_source_when_available is None


def test_source_name_check_uses_only_cited_documents():
    pairs = case_source_pairs(CASE_WITH_NAMES, ["DOC-RATE"])
    assert pairs == [("한국은행", "기준금리")]
    assert analyze_answer(NAMED, source_pairs=pairs).names_source_when_available
    # 인용하지 않은 문서(KDI·환율)의 이름은 요구하지 않는다.
    other = case_source_pairs(CASE_WITH_NAMES, ["DOC-OTHER"])
    assert analyze_answer(GOOD, source_pairs=other).names_source_when_available is False
    assert case_source_pairs(CASE_WITH_NAMES, []) == []


def test_source_name_needs_both_publisher_and_title():
    # 프롬프트는 발행처나 제목이 '(없음)'이면 "학습자료에는"이라고만 쓰게 한다.
    title_only = {"corpus": [{"documentId": "D", "title": "기준금리"}]}
    publisher_only = {"corpus": [{"documentId": "D", "publisher": "한국은행"}]}
    blank = {"corpus": [{"documentId": "D", "title": " ", "publisher": "한국은행"}]}
    for case in (title_only, publisher_only, blank):
        assert case_source_pairs(case, ["D"]) == []
        result = analyze_answer(GOOD, source_pairs=case_source_pairs(case, ["D"]))
        assert result.names_source_when_available is None

    # 둘 다 있으면 본문이 발행처와 제목을 모두 말해야 통과한다.
    pair = [("한국은행", "통화정책")]
    assert analyze_answer(GOOD, source_pairs=pair).names_source_when_available is False
    named = analyze_answer(NAMED, source_pairs=[("한국은행", "기준금리")])
    assert named.names_source_when_available


def test_admin_fields_are_detected():
    for leaked in (
        "자세한 내용은 https://example.org/rate 에 있어요.",
        "이 자료는 검수=approved 상태예요.",
        "URL=fixture 자료에 나와 있어요.",
        "검색방식은 hybrid예요.",
    ):
        answer = GOOD.replace("쉽게 말하면 나라 전체 이자의 출발점이에요.", leaked)
        assert not analyze_answer(answer).no_admin_fields, leaked


def test_exclamation_and_emoji_are_detected():
    loud = GOOD.replace("출발점이에요.", "출발점이에요!")
    assert not analyze_answer(loud).no_exclamation_or_emoji
    emoji = GOOD.replace("출발점이에요.", "출발점이에요 \U0001F600.")
    assert not analyze_answer(emoji).no_exclamation_or_emoji


def test_summarize_reports_source_name_rate_with_its_own_denominator():
    rows = [
        row(NAMED, citations=[{"document_id": "DOC-RATE", "chunk_id": "DOC-RATE:1"}]),
        # C3의 근거 이름(KDI, 통화정책)은 본문에 없다.
        row(GOOD, case_id="C3", citations=[{"document_id": "DOC-RATE"}]),
        row(GOOD, case_id="C2", citations=[{"document_id": "DOC-RATE"}]),
        # C4는 제목만 있어 분모에서 빠진다.
        row(GOOD, case_id="C4", citations=[{"document_id": "DOC-RATE"}]),
    ]
    case_c3 = {
        "caseId": "C3",
        "corpus": [
            {"documentId": "DOC-RATE", "title": "통화정책", "publisher": "KDI"}
        ],
    }
    summary = summarize(
        rows,
        {
            "C1": CASE_WITH_NAMES,
            "C2": {"caseId": "C2"},
            "C3": case_c3,
            "C4": {"corpus": [{"documentId": "DOC-RATE", "title": "기준금리"}]},
        },
    )
    # C2·C4는 발행처와 제목이 둘 다 있지 않아 분모에서 빠진다.
    assert summary["source_name_applicable_count"] == 2
    assert summary["names_source_when_available"] == 0.5
    assert summary["format"]["no_admin_fields"] == 1.0
    assert summary["format"]["no_exclamation_or_emoji"] == 1.0
    # 답변 원문은 요약에 들어가지 않는다.
    assert "출발점" not in json.dumps(summary, ensure_ascii=False)
