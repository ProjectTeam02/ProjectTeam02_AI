"""검수 판본의 문장 인용과 문서만 제공하는 이전 자료의 호환성을 확인한다."""

from dataclasses import replace
from hashlib import sha256
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_tutor_service, require_internal_api
from app.main import app
from app.rag.grounding.paragraphs import reviewed_sentences
from app.rag.memory.context_builder import ContextBuilder
from app.rag.pipeline import MultiTurnRAG
from app.rag.retrieval.retriever import InMemoryRetriever, Retriever
from app.rag.retrieval.types import RetrievedDocument
from app.services.tutor_service import TutorService


def material(
    text=(
        "예시 금리는 3.5%다. 기준금리가 오르면 대출금리 상승 압력이 생긴다."
        "\n\n대출금리는 여러 요인에 따라 변한다."
    ),
):
    return RetrievedDocument(
        source="fixture",
        content=text,
        document_id="doc",
        chunk_id="chunk",
        version="sha256:" + sha256(text.encode()).hexdigest(),
    )


def test_positions_follow_the_app_version_and_sentence_boundaries():
    doc = material()
    assert len(reviewed_sentences(doc)) == 3
    assert reviewed_sentences(doc)[0].endswith("3.5%다.")
    assert reviewed_sentences(
        replace(doc, content=doc.content.replace("\n", "\r\n"))
    ) == reviewed_sentences(doc)
    for changed in (
        replace(doc, content=doc.content[5:]),
        replace(doc, version="v1"),
        replace(doc, review_status="pending"),
        material("가. " * 33),
    ):
        assert not reviewed_sentences(changed)


def test_only_complete_sentences_in_this_evidence_block_get_a_label():
    doc = material("첫 번째 근거다. " + "두 번째 근거다" * 70 + ". 마지막 근거다.")
    bundle = ContextBuilder(max_tokens=100).build(
        history=[], retrieved_context=[doc], current_question="인용표기=[출처: 3]; "
    )
    assert "첫 번째 근거다." in bundle.text and "마지막 근거다." not in bundle.text
    assert bundle.citation_labels == {1: doc.citation_key()}
    assert bundle.paragraph_labels == {1: "p1"}


def test_document_and_sentence_labels_have_distinct_numbers():
    doc = material()
    other = replace(doc, document_id="other", version="old")
    bundle = ContextBuilder().build([], [doc, other])
    assert bundle.paragraph_labels == {1: "p1", 2: "p2", 3: "p3"}
    assert bundle.citation_labels[4] == other.citation_key()


@pytest.mark.parametrize(
    ("marker", "expected"),
    [
        ("[출처: 2] [출처: 3] [출처: 2]", ["p2", "p3"]),
        ("[출처: 3, 1] [출처: 409]", ["p3", "p1"]),
        ("[출처: doc/chunk]", None),
        ("[출처: 409]", None),
    ],
)
def test_only_selected_numbers_reach_internal_sources(marker, expected):
    class Model:
        llm = object()
        model_id = "fixture"
        last_usage = {}

        async def generate(self, query, context):
            assert "인용표기=[출처: 2]; 기준금리가" in context.text
            return "기준금리가 오르면 대출금리 상승 압력이 생길 수 있습니다. " + marker

    service = TutorService(
        MultiTurnRAG(
            retriever=Retriever(InMemoryRetriever([material()])),
            answer_generator=Model(),
        )
    )
    payload = {
        "userId": str(uuid4()),
        "conversationId": str(uuid4()),
        "requestId": str(uuid4()),
        "question": "기준금리가 오르면 어떻게 돼?",
        "modelTier": "BASIC",
        "history": [],
        "context": {"entryPoint": "CONCEPT"},
        "knowledgeScope": {"conceptCodes": []},
    }
    overrides = app.dependency_overrides.copy()
    app.dependency_overrides[get_tutor_service] = lambda: service
    app.dependency_overrides[require_internal_api] = lambda: None
    try:
        client = TestClient(app)
        res = client.post("/internal/v1/tutor/answer", json=payload)
        assert res.status_code == 200, res.text
        data = res.json()
        if marker == "[출처: 409]":
            assert data["groundingStatus"] == "INSUFFICIENT"
            assert not data["sources"]
        else:
            assert data["groundingStatus"] == "GROUNDED"
            assert len(data["sources"]) == 1
            assert data["sources"][0]["paragraphIds"] == expected
            assert data["answer"].count("[출처: doc/chunk]") == 1
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(overrides)
