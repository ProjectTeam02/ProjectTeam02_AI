"""Synthetic fixture only (self-authored); not BOK/KDI data."""

from __future__ import annotations

import json

import pytest

from app.rag.grounding.citation_validator import CitationValidator
from app.rag.retrieval.types import RetrievedDocument
from scripts import prepare_synthetic_benchmark as prep

CASE = {
    "caseId": "SYN-T01",
    "question": "GDP가 뭐야?",
    "conceptCodeStatus": "SYNTHETIC_NOT_CANONICAL",
    "syntheticEvidence": [
        {
            "documentId": "SYN-EVID-T01",
            "chunkId": "SYN-EVID-T01/chunk-0000",
            "content": (
                "GDP는 일정 기간 한 나라 안에서 생산된 최종 재화와 "
                "서비스의 시장가치 합이다."
            ),
            "source": "synthetic",
            "approvalStatus": "synthetic",
        }
    ],
}
ANSWER = (
    "GDP는 일정 기간 한 나라 안에서 생산된 최종 재화와 서비스의 시장가치 합이에요. "
    "[출처: SYN-EVID-T01/chunk-0000]"
)


def _doc(chunk_id):
    item = CASE["syntheticEvidence"][0]
    return RetrievedDocument(
        content=item["content"], source="synthetic",
        document_id=item["documentId"], chunk_id=chunk_id,
    )


def test_root_cause_shortened_citation_with_old_and_fixed_ids():
    # 원인: 옛 chunk ID에 "/"가 있어 "[출처: 문서/청크]"를 옛 정규식이 읽지 못했다.
    # 인용 표기 읽기(S2)부터는 답변의 "SYN-EVID-T01/chunk-0000"이 그 청크 ID와
    # 글자 그대로 같으므로 청크 ID만 적은 인용으로 읽힌다. 고친 ID도 그대로 통과한다.
    validator = CitationValidator()
    old = validator.validate_and_build(ANSWER, [_doc("SYN-EVID-T01/chunk-0000")])
    new = validator.validate_and_build(ANSWER, [_doc("chunk-0000")])
    assert old.valid is True and old.grounded is True
    assert [c.chunk_id for c in old.citations] == ["SYN-EVID-T01/chunk-0000"]
    assert new.valid is True and new.grounded is True


def test_convert_case_strips_duplicated_prefix_and_keeps_synthetic_labels():
    fixed, changed = prep.convert_case(CASE, version="v1.1-test", emit_corpus=False)
    assert changed == 1
    assert fixed["syntheticEvidence"][0]["chunkId"] == "chunk-0000"
    assert fixed["syntheticEvidence"][0]["approvalStatus"] == "synthetic"
    assert fixed["conceptCodeStatus"] == "SYNTHETIC_NOT_CANONICAL"
    assert fixed["datasetVersion"] == "v1.1-test"
    assert "corpus" not in fixed
    # the input case is never mutated
    assert CASE["syntheticEvidence"][0]["chunkId"] == "SYN-EVID-T01/chunk-0000"


def test_emit_corpus_copies_fixed_evidence_for_the_comparison_runner():
    fixed, _ = prep.convert_case(CASE, version="v", emit_corpus=True)
    assert fixed["corpus"] == fixed["syntheticEvidence"]


def test_document_id_with_slash_is_rejected():
    item = {**CASE["syntheticEvidence"][0], "documentId": "A/B", "chunkId": "c"}
    bad = {**CASE, "syntheticEvidence": [item]}
    with pytest.raises(ValueError, match="without '/'"):
        prep.convert_case(bad, version="v", emit_corpus=False)


def test_main_writes_new_file_and_refuses_to_overwrite(tmp_path, capsys):
    source = tmp_path / "v1.jsonl"
    source.write_text(json.dumps(CASE, ensure_ascii=False) + "\n", encoding="utf-8")
    target = tmp_path / "v1_1.jsonl"
    assert prep.main([str(source), str(target), "--emit-corpus"]) == 0
    row = json.loads(target.read_text(encoding="utf-8"))
    assert row["corpus"][0]["chunkId"] == "chunk-0000"
    assert "fixed 1 chunk ID" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        prep.main([str(source), str(target)])            # existing output
    with pytest.raises(SystemExit):
        prep.main([str(source), str(source)])            # same as input
