"""The pre-v1 question-generation router path stays a re-export shim."""

from __future__ import annotations

import app.api.routes.question_generation as shim
import app.api.v1.routers.question_generation as canonical
from app.main import app


def test_shim_reexports_the_canonical_router_objects():
    for name in shim.__all__:
        assert getattr(shim, name) is getattr(canonical, name)


def test_app_exposes_the_question_generation_paths():
    # Use the public OpenAPI schema: FastAPI wraps included routers internally.
    paths = [
        path
        for path in app.openapi()["paths"]
        if path.startswith("/internal/v1/questions")
    ]
    assert sorted(paths) == [
        "/internal/v1/questions/generate",
        "/internal/v1/questions/jobs",
        "/internal/v1/questions/jobs/{job_id}",
    ]
