"""확인 질문에 대한 답·재설명 요청이 검색에서 직전 주제를 잃지 않는지 확인한다."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.rag.retrieval.query_rewriter import QueryRewriter

CHECK_QUESTION_HISTORY = [
    {"role": "user", "content": "기준금리가 뭐야?"},
    {
        "role": "assistant",
        "content": (
            "기준금리는 한국은행이 금융기관과 거래할 때 기준이 되는 정책금리예요.\n"
            "그래서 기준금리가 오르면 시중 대출금리와 예금금리도 따라 오르는 "
            "경향이 있어요.\n"
            "기준금리가 오르면 대출금리는 어떻게 될지 자기 말로 설명해 볼래요?\n"
            "[출처: doc-rate-001/chunk-001]"
        ),
    },
]
STATEMENT_HISTORY = [
    {"role": "user", "content": "기준금리가 뭐야?"},
    {
        "role": "assistant",
        "content": "기준금리는 정책금리예요.\n[출처: doc-rate-001/chunk-001]",
    },
]


class EchoLLM:
    """재작성 요청에 원문을 그대로 돌려주는 모의 모델."""

    def __init__(self, text: str | None = None):
        self.text = text
        self.prompts: list[str] = []

    async def acomplete(self, prompt: str):
        self.prompts.append(prompt)
        current = prompt.rsplit("현재 입력: ", 1)[-1]
        return SimpleNamespace(text=self.text or current, raw=None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message", ["대출금리도 같이 오를 것 같아요", "둘 다 오르는 거요"]
)
async def test_answer_to_check_question_keeps_previous_topic(message):
    rewriter = QueryRewriter()
    rewritten = await rewriter.rewrite(message, CHECK_QUESTION_HISTORY)
    assert rewriter.last_trace["reason"] == "answer_to_check_question"
    assert "기준금리" in rewritten
    assert message in rewritten


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    ["더 쉽게 설명해줘", "예시를 들어줘", "잘 모르겠어요", "다시 설명해 줄래요?"],
)
async def test_re_explanation_request_keeps_previous_topic(message):
    for history in (CHECK_QUESTION_HISTORY, STATEMENT_HISTORY):
        rewriter = QueryRewriter()
        rewritten = await rewriter.rewrite(message, history)
        assert rewriter.last_trace["reason"] == "re_explanation_request"
        assert "기준금리" in rewritten


@pytest.mark.asyncio
async def test_check_question_detected_through_citation_line():
    # v3 답변은 확인 질문 뒤에 출처 줄이 온다.
    assert QueryRewriter._ends_with_question(CHECK_QUESTION_HISTORY[1]["content"])
    assert not QueryRewriter._ends_with_question(STATEMENT_HISTORY[1]["content"])


@pytest.mark.asyncio
async def test_answer_like_message_after_statement_is_not_rewritten():
    message = "대출금리도 같이 오를 것 같아요"
    rewritten = await QueryRewriter().rewrite(message, STATEMENT_HISTORY)
    assert rewritten == message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message", ["환율이 뭐야?", "환율 예시를 들어줘", "주식은 언제 사야 해?"]
)
async def test_new_topic_after_check_question_is_not_polluted(message):
    rewriter = QueryRewriter()
    rewritten = await rewriter.rewrite(message, CHECK_QUESTION_HISTORY)
    assert rewritten == message
    assert rewriter.last_trace["reason"] == "standalone_query"


@pytest.mark.asyncio
async def test_new_topic_with_llm_does_not_call_llm_or_add_old_topic():
    llm = EchoLLM()
    rewritten = await QueryRewriter(llm=llm).rewrite(
        "환율이 뭐야?", CHECK_QUESTION_HISTORY
    )
    assert rewritten == "환율이 뭐야?"
    assert llm.prompts == []


@pytest.mark.asyncio
async def test_llm_echo_falls_back_to_deterministic_rewrite():
    llm = EchoLLM()
    rewriter = QueryRewriter(llm=llm)
    rewritten = await rewriter.rewrite("더 쉽게 설명해줘", CHECK_QUESTION_HISTORY)
    assert len(llm.prompts) == 1
    assert rewriter.last_trace["used_llm"] is False
    assert rewriter.last_trace["fallback"] is True
    assert "기준금리" in rewritten


@pytest.mark.asyncio
async def test_llm_rewrite_for_check_question_answer_uses_prompt_v2():
    llm = EchoLLM("기준금리가 오르면 대출금리는 어떻게 되나요?")
    rewriter = QueryRewriter(llm=llm)
    rewritten = await rewriter.rewrite(
        "대출금리도 같이 오를 것 같아요", CHECK_QUESTION_HISTORY
    )
    assert rewritten == "기준금리가 오르면 대출금리는 어떻게 되나요?"
    assert rewriter.last_trace["used_llm"] is True
    prompt = llm.prompts[0]
    assert "튜터의 직전 확인 질문에 대한 답" in prompt
    assert prompt.endswith("현재 입력: 대출금리도 같이 오를 것 같아요")


@pytest.mark.asyncio
async def test_multiline_or_too_long_llm_rewrite_is_rejected():
    for bad in ("기준금리\n대출금리", "기준금리" * 300):
        rewriter = QueryRewriter(llm=EchoLLM(bad))
        rewritten = await rewriter.rewrite("더 쉽게 설명해줘", CHECK_QUESTION_HISTORY)
        assert "\n" not in rewritten
        assert len(rewritten) <= 1000
        assert rewriter.last_trace["used_llm"] is False


@pytest.mark.asyncio
async def test_deterministic_topic_skips_previous_re_explanation_turns():
    history = [
        *CHECK_QUESTION_HISTORY,
        {"role": "user", "content": "더 쉽게 설명해줘"},
        {
            "role": "assistant",
            "content": "기준금리는 이자의 출발점이에요. 어떻게 될까요?\n[출처: d/c]",
        },
    ]
    rewritten = await QueryRewriter().rewrite("예시를 들어줘", history)
    assert "주제(기준금리가 뭐야)" in rewritten
