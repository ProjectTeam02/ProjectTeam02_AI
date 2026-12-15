"""비교 실행기의 호출 수가 실제 HTTP 요청 수와 같은지 검사한다.

127.0.0.1의 가짜 서버만 쓰고 외부 호출이 없다.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from app.core.config import Settings
from app.model_comparison.catalog import MODEL_SPECS
from app.model_comparison.runner import ComparisonBudget, ModelComparisonRunner
from app.rag.indexing.llm_factory import LLMFactory
from tests.test_model_comparison import comparison_case


@pytest.fixture()
def failing_provider():
    """모든 요청에 500을 돌려주고 받은 요청 수를 센다."""
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length", 0)))
            requests.append(self.path)
            self.send_response(500)
            self.send_header("content-length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            del args

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1", requests
    server.shutdown()
    server.server_close()
    thread.join()


def live_settings(base_url: str | None = None) -> Settings:
    return Settings(
        _env_file=None,
        llm_provider="openrouter",
        llm_model=MODEL_SPECS[0].model_id,
        openrouter_api_key="sk-or-v1-fake",
        llm_base_url=base_url,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("retries", [0, 1])
async def test_every_http_request_is_counted(
    tmp_path: Path, failing_provider, retries: int
):
    base_url, requests = failing_provider
    budget = ComparisonBudget(max_retries=retries)
    output = tmp_path / "r.jsonl"
    await ModelComparisonRunner(
        settings=live_settings(base_url),
        model_specs=MODEL_SPECS[:1],
        budget=budget,
    ).run([comparison_case()], str(output), execute=True, run_location="test-box")

    (row,) = [json.loads(line) for line in output.read_text("utf-8").splitlines()]
    assert row["status"] == "error"
    # 파이프라인 하네스도 생성 단계를 다시 시도하지만, 그 호출은 여기에 세어진다.
    assert len(requests) == budget.calls
    assert row["conditions"]["retry_count"] == len(requests) - 1


def test_only_the_comparison_client_turns_off_its_own_retries():
    settings = live_settings()
    default = LLMFactory(settings).create().max_retries
    assert default > 0
    built = ModelComparisonRunner._build_live_llm(MODEL_SPECS[0], settings)
    assert built.max_retries == 0
    # 운영이 쓰는 LLMFactory의 값은 그대로다.
    assert LLMFactory(settings).create().max_retries == default
