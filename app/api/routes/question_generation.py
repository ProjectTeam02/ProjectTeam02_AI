# 파일 역할: HTTP API 계층의 의존성 또는 라우터를 정의합니다.
"""Compatibility import for the pre-v1 router path."""

from app.api.v1.routers.question_generation import (
    create_question_job,
    generate_questions,
    get_question_job,
    router,
)

__all__ = ["create_question_job", "generate_questions", "get_question_job", "router"]
