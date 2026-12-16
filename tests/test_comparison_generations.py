"""생성 ID로 청구 비용과 시도 이력을 조회하는 명령 (외부 호출 없음)."""

from __future__ import annotations

import json

import httpx
import pytest

from app.model_comparison.openrouter_catalog import OpenRouterCatalogClient
from scripts import fetch_comparison_generations as script

DATA = {
    "id": "gen-1",
    "total_cost": 0.0015,
    "provider_name": "Alpha",
    "latency": 1250,
    "user_agent": "agent-marker",
    "external_user": "user-marker",
    "provider_responses": [
        {"provider_name": "Beta", "status": 429, "latency": 90, "id": "x"},
        {"provider_name": "Alpha", "status": 200, "latency": 1100, "id": "y"},
    ],
}


def result_row(generation_id, case_id="C1"):
    return {
        "case_id": case_id, "model_id": "m", "answer": "답변원문표식",
        "estimated_cost_usd": 0.001,
        "conditions": {
            "repetition": 2, "retry_count": 0, "generation_id": generation_id,
            "routing_mode": "AUTO",
        },
    }


@pytest.fixture()
def files(tmp_path):
    results, output = tmp_path / "run.jsonl", tmp_path / "generations.jsonl"
    rows = [result_row("gen-1"), result_row("gen-2", "C2"), result_row(None, "C3")]
    rows.append({"case_id": "old", "model_id": "m", "conditions": {"repetition": 1}})
    results.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    return results, output


def serve(monkeypatch, handler):
    requests: list[httpx.Request] = []

    def record(request):
        requests.append(request)
        return handler(request)

    def build(api_key):
        return OpenRouterCatalogClient(
            api_key=api_key,
            client=httpx.AsyncClient(
                base_url="https://test/api/v1", transport=httpx.MockTransport(record)
            ),
        )

    class Settings:
        openrouter_api_key = "key-marker"

    monkeypatch.setattr(script, "OpenRouterCatalogClient", build)
    monkeypatch.setattr(script, "get_settings", lambda: Settings)
    return requests


def test_default_only_counts(files, monkeypatch, capsys):
    results, output = files
    requests = serve(monkeypatch, lambda request: httpx.Response(500))
    assert script.main([str(results), "--output", str(output)]) == 0
    assert requests == [] and not output.exists()
    assert "2 generation(s) to look up" in capsys.readouterr().out


def test_lookup_keeps_billed_cost_and_attempts_apart(files, monkeypatch, capsys):
    results, output = files
    before = results.read_text("utf-8")

    def handler(request):
        if request.url.params["id"] == "gen-2":
            return httpx.Response(404, json={"error": {"code": 404}})
        return httpx.Response(200, json={"data": DATA})

    requests = serve(monkeypatch, handler)
    command = [str(results), "--output", str(output), "--execute"]
    assert script.main(command) == 1
    first, second = script.read_jsonl(output)
    assert first["billed_cost_usd"] == 0.0015
    assert "estimated_cost_usd" not in first
    assert first["provider_attempts"] == [
        {"provider_name": "Beta", "status": 429, "latency": 90, "is_byok": None},
        {"provider_name": "Alpha", "status": 200, "latency": 1100, "is_byok": None},
    ]
    assert first["case_id"] == "C1" and first["repetition"] == 2
    assert second["status"] == "error" and second["error"] == "HTTP_404"
    assert "billed_cost_usd" not in second
    assert requests[0].headers["authorization"] == "Bearer key-marker"
    # 결과 파일은 그대로이고, 새 파일과 화면에 답변·키·사용자 값이 없다.
    assert results.read_text("utf-8") == before
    text = output.read_text("utf-8") + "".join(capsys.readouterr())
    for secret in ("답변원문표식", "key-marker", "agent-marker", "user-marker"):
        assert secret not in text

    # 성공한 ID는 다시 조회하지 않는다.
    requests.clear()
    script.main(command)
    assert [request.url.params["id"] for request in requests] == ["gen-2"]


def test_missing_values_stay_null():
    record = script.generation_record({"generation_id": "g"}, {"data": {"id": "g"}})
    assert record["billed_cost_usd"] is None and record["provider_attempts"] is None


def test_rejected_key_stops_the_run(files, monkeypatch):
    results, output = files
    requests = serve(monkeypatch, lambda request: httpx.Response(401))
    assert script.main([str(results), "--output", str(output), "--execute"]) == 1
    assert len(requests) == 1


def test_output_must_not_be_a_result_file(files):
    results, _ = files
    with pytest.raises(SystemExit):
        script.main([str(results), "--output", str(results), "--execute"])


@pytest.mark.asyncio
async def test_catalog_requests_never_send_the_key():
    seen = []

    def handler(request):
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"data": []})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(
        base_url="https://test/api/v1", transport=transport
    ) as client:
        await OpenRouterCatalogClient(client=client, api_key="k").fetch(["a/b"])
    assert seen == [None]
