# 파일 역할: LlamaIndex 기반 RAG 검색·생성·메모리·인덱싱 기능을 제공합니다.
from __future__ import annotations

import asyncio
import re

from app.rag.memory.history_manager import ConversationHistory, HistoryMessage


class QueryRewriter:
    """Rewrite only context-dependent follow-up questions."""

    FOLLOW_UP_MARKERS = (
        "그건",
        "그게",
        "그것",
        "이건",
        "이게",
        "이것",
        "앞에서",
        "방금",
        "무슨 관계",
        "어떤 영향",
        "영향이 있어",
        "왜 그래",
    )
    LEADING_CONNECTORS = ("그럼", "그러면")
    GENERIC_FOLLOW_UP_WORDS = {
        "왜",
        "어떻게",
        "오르면",
        "내리면",
        "증가하면",
        "감소하면",
        "좋은",
        "나쁜",
        "거야",
        "돼",
    }

    # 다시 설명해 달라는 요청. 주제어가 없으면 직전 설명의 개념으로 검색해야 한다.
    RE_EXPLANATION_MARKERS = (
        "쉽게",
        "다시 설명",
        "다시 말해",
        "다른 말로",
        "예시",
        "예를 들어",
        "모르겠",
        "이해가 안",
        "이해 안",
        "이해가 잘 안",
        "헷갈",
        "무슨 말",
    )
    # 확인 질문에 대한 답이나 재설명 요청에서 주제어로 보지 않는 말.
    FILLER_WORDS = {
        "같아요",
        "같아",
        "같이",
        "같은",
        "생각해요",
        "생각",
        "아마",
        "그냥",
        "모르겠어요",
        "모르겠어",
        "모르겠네요",
        "몰라요",
        "다시",
        "쉽게",
        "설명해줘",
        "설명해",
        "설명해주세요",
        "예시",
        "예시를",
        "들어줘",
        "들어",
        "주세요",
        "줄래요",
        "줄래",
        "해줘",
        "해줄래요",
        "주실래요",
        "부탁해요",
        "줘요",
        "있어요",
        "없어요",
        "거예요",
        "거요",
        "맞아요",
        "아니요",
        "이해가",
        "이해",
        "헷갈려요",
        "헷갈려",
        "무슨",
        "말인지",
        "말이야",
        "둘다",
    }
    # 어절 끝에서 떼어 내는 조사·어미. 긴 것부터 비교한다.
    TRAILING_PARTICLES = (
        "에서는",
        "으로는",
        "이라서",
        "에서",
        "으로",
        "이랑",
        "하고",
        "까지",
        "부터",
        "보다",
        "처럼",
        "은",
        "는",
        "이",
        "가",
        "을",
        "를",
        "도",
        "만",
        "에",
        "와",
        "과",
        "랑",
        "의",
        "로",
        "요",
        "면",
    )
    _CITATION_PATTERN = re.compile(r"\[(?:출처|source)\s*:[^\]]*\]", re.IGNORECASE)

    def __init__(self, llm=None, timeout_seconds: float = 10.0):
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        self.llm = llm
        self.timeout_seconds = timeout_seconds
        self.last_usage: dict | None = None
        self.last_trace: dict[str, object] = {}

    async def rewrite(
        self,
        message: str,
        history: ConversationHistory | list[HistoryMessage] | list[dict],
    ) -> str:
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        messages = (
            history.messages if isinstance(history, ConversationHistory) else history
        )
        self.last_usage = None
        self.last_trace = {
            "original_query": message,
            "rewritten_query": message,
            "used_llm": False,
            "fallback": False,
            "reason": "no_history" if not messages else "standalone_query",
        }
        reason = self._rewrite_reason(message, messages) if messages else None
        if reason is None:
            return message

        self.last_trace["reason"] = reason

        if self.llm is not None:
            try:
                response = await asyncio.wait_for(
                    self.llm.acomplete(self._prompt(message, messages)),
                    self.timeout_seconds,
                )
                self.last_usage = self._extract_usage(response)
                text = getattr(response, "text", str(response)).strip()
                if self._valid_llm_rewrite(text, message):
                    self.last_trace.update(
                        {
                            "rewritten_query": text[:1000],
                            "used_llm": True,
                        }
                    )
                    return text[:1000]
            except Exception as exc:
                # Retrieval can safely continue with the original follow-up.
                self.last_trace.update({"fallback": True, "error": type(exc).__name__})
        rewritten = self._deterministic_rewrite(message, messages)
        self.last_trace.update({"rewritten_query": rewritten, "fallback": True})
        return rewritten

    @staticmethod
    def _valid_llm_rewrite(candidate: str, original: str) -> bool:
        if not candidate or len(candidate) > 1000:
            return False
        if "\n" in candidate or candidate.casefold() == original.strip().casefold():
            return False
        # A rewrite must remain a question-like search string, not an answer,
        # refusal, or a prompt-injection continuation.
        forbidden_prefixes = ("답변:", "모르겠", "죄송", "system:", "assistant:")
        return not candidate.casefold().startswith(forbidden_prefixes)

    @classmethod
    def _needs_rewrite(cls, message: str) -> bool:
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        normalized = message.strip()
        if any(marker in normalized for marker in cls.FOLLOW_UP_MARKERS):
            return True
        connector = next(
            (
                marker
                for marker in cls.LEADING_CONNECTORS
                if normalized.startswith(marker)
            ),
            None,
        )
        if connector is None:
            return False
        remainder = normalized[len(connector) :]
        tokens = re.findall(r"[A-Za-z][A-Za-z0-9-]*|[가-힣]{2,}", remainder)
        explicit_topic = any(
            token not in cls.GENERIC_FOLLOW_UP_WORDS for token in tokens
        )
        return not explicit_topic

    @classmethod
    def _rewrite_reason(
        cls, message: str, messages: list[HistoryMessage] | list[dict]
    ) -> str | None:
        """Return why the message needs history to be searched, or None."""
        if cls._needs_rewrite(message):
            return "context_dependent_follow_up"
        last_tutor = cls._last_tutor_message(messages)
        if not last_tutor:
            return None
        if cls._has_new_topic(message, messages):
            # 확인 질문 뒤라도 새 주제를 물으면 이전 주제와 섞지 않는다.
            return None
        if cls._is_re_explanation_request(message):
            return "re_explanation_request"
        if cls._ends_with_question(last_tutor):
            return "answer_to_check_question"
        return None

    @classmethod
    def _is_re_explanation_request(cls, message: str) -> bool:
        normalized = message.strip()
        return any(marker in normalized for marker in cls.RE_EXPLANATION_MARKERS)

    @classmethod
    def _last_tutor_message(cls, messages: list[HistoryMessage] | list[dict]) -> str:
        for item in reversed(messages):
            if cls._item_value(item, "role").lower() == "assistant":
                return cls._item_value(item, "content")
        return ""

    @classmethod
    def _ends_with_question(cls, tutor_message: str) -> bool:
        # v3 답변은 확인 질문 뒤에 출처 줄이 오므로 출처 표기를 떼고 판단한다.
        stripped = cls._CITATION_PATTERN.sub("", tutor_message).strip()
        return stripped.endswith(("?", "？"))

    @classmethod
    def _stem(cls, token: str) -> str:
        for particle in cls.TRAILING_PARTICLES:
            if token.endswith(particle) and len(token) - len(particle) >= 2:
                return token[: -len(particle)]
        return token

    @staticmethod
    def _drop_final_consonant(token: str) -> str:
        """Drop ㄴ/ㄹ/ㅁ/ㅂ 받침 of the last syllable: 오를→오르, 오른→오르."""
        last = token[-1]
        code = ord(last) - 0xAC00
        if not 0 <= code < 11172:
            return token
        if code % 28 not in {4, 8, 16, 17}:
            return token
        return token[:-1] + chr(0xAC00 + code - code % 28)

    @classmethod
    def _has_new_topic(
        cls, message: str, messages: list[HistoryMessage] | list[dict]
    ) -> bool:
        """Whether the message names a term absent from the recent conversation.

        A content word counts as known when its stem appears anywhere in the
        last few turns. Unknown words keep the message standalone, which is the
        same behaviour as before this rule existed.
        """
        recent_text = " ".join(
            cls._item_value(item, "content") for item in messages[-6:]
        ).casefold()
        tokens = re.findall(r"[A-Za-z][A-Za-z0-9-]*|[가-힣]{2,}", message)
        for token in tokens:
            if token in cls.FILLER_WORDS or token in cls.GENERIC_FOLLOW_UP_WORDS:
                continue
            stem = cls._stem(token)
            if stem in cls.FILLER_WORDS or stem in cls.GENERIC_FOLLOW_UP_WORDS:
                continue
            candidates = {stem, cls._drop_final_consonant(token)}
            if not any(
                len(candidate) >= 2 and candidate.casefold() in recent_text
                for candidate in candidates
            ):
                return True
        return False

    @staticmethod
    def _item_value(item: HistoryMessage | dict, key: str, default: str = "") -> str:
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        if isinstance(item, dict):
            return str(item.get(key, default))
        return str(getattr(item, key, default))

    @classmethod
    def _prompt(cls, message: str, messages: list[HistoryMessage] | list[dict]) -> str:
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        history_text = "\n".join(
            f"{cls._item_value(item, 'role', 'unknown')}: "
            f"{cls._item_value(item, 'content')}"
            for item in messages[-6:]
        )
        return (
            "이전 대화와 현재 입력을 바탕으로, 학습자료를 검색할 독립 질문을 "
            "한 문장으로 작성하세요.\n"
            "- 현재 입력에 지시어나 생략이 있으면 가리키는 개념을 이전 대화에서 "
            "찾아 넣습니다.\n"
            "- 현재 입력이 튜터의 직전 확인 질문에 대한 답이면, 그 확인 질문이 "
            "다루던 개념을 묻는 질문으로 씁니다. 학습자의 답이 맞는지는 "
            "판단하지 않습니다.\n"
            '- 현재 입력이 "더 쉽게", "다시", "모르겠어요", "예시를 들어 줘"처럼 '
            "다시 설명해 달라는 요청이면, 직전에 설명하던 개념을 묻는 질문으로 "
            "씁니다.\n"
            "새로운 의도나 사실을 추가하지 마세요. 질문 한 문장만 출력하세요.\n"
            f"이전 대화:\n{history_text}\n현재 입력: {message}"
        )

    @classmethod
    def _deterministic_rewrite(
        cls, message: str, messages: list[HistoryMessage] | list[dict]
    ) -> str:
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        previous_user_questions = [
            cls._item_value(item, "content")
            for item in messages
            if cls._item_value(item, "role").lower() == "user"
        ]
        summaries = [
            cls._item_value(item, "content")
            for item in messages
            if cls._item_value(item, "role").lower() == "summary"
        ]
        previous = next(
            (
                question
                for question in reversed(previous_user_questions)
                if not cls._needs_rewrite(question)
                and not cls._is_re_explanation_request(question)
            ),
            (
                previous_user_questions[-1]
                if previous_user_questions
                else summaries[-1]
                if summaries
                else ""
            ),
        )
        topic_tokens = re.findall(r"[A-Za-z][A-Za-z0-9-]*|[가-힣]{2,}", previous)
        topic = " ".join(topic_tokens[:8]).strip()
        if not topic:
            return message
        return f"이전 대화의 주제({topic})와 관련하여 다음 질문에 답하라: {message}"

    @staticmethod
    def _extract_usage(response) -> dict | None:
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        raw = getattr(response, "raw", None)
        usage = getattr(raw, "usage", None)
        if usage is None and isinstance(raw, dict):
            usage = raw.get("usage")
        if usage is None:
            return None
        if hasattr(usage, "model_dump"):
            return usage.model_dump()
        return dict(usage) if isinstance(usage, dict) else None
