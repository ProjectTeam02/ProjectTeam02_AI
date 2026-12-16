# 튜터 모델 비교 실험

`app/model_comparison`은 기존 `MultiTurnRAG`, `ContextBuilder`,
`AnswerGenerator`, OpenRouter `LLMFactory`를 재사용해 동일한 경제·금융 튜터
입력을 5개 모델에 순차 실행하는 실험 하네스입니다.

## 후보 모델과 기능

`app/model_comparison/catalog.py`의 가격과 기능은 비교 실험의 기준값입니다.
실제 실행 시 `OpenRouterCatalogClient`가 OpenRouter `/models` 및 모델별 endpoint를
다시 조회하고, 조회 시각·모델 ID·provider·지원 파라미터를 결과에 함께 기록합니다.
기준값과 실측 catalog 가격은 서로 덮어쓰지 않습니다.

| 모델 ID | 비교 목적 | 텍스트 | 멀티턴 | 도구/구조화 출력 |
|---|---|---:|---:|---:|
| `google/gemini-3.1-flash-lite` | 저지연·저비용 | 지원 | 지원 | 지원 |
| `google/gemini-3-flash-preview` | 멀티턴·추론 | 지원 | 지원 | 지원 |
| `openai/gpt-5.4-mini` | 설명 정확성 | 지원 | 지원 | 지원 |
| `qwen/qwen3.5-flash-02-23` | 비용 효율 | 지원 | 지원 | 지원 |
| `anthropic/claude-haiku-4.5` | 교육적 설명 품질 | 지원 | 지원 | 지원 |

모든 요청은 OpenRouter의 OpenAI 호환 LLM 경계를 사용하며, 비교 실행에서는
구조화 출력이나 도구 호출을 사용하지 않고 동일한 텍스트 튜터 프롬프트만
사용합니다. 모델의 컨텍스트 길이와 가격은 `app/model_comparison/catalog.py`에
기록되어 있고, 가격으로 계산한 값은 provider가 반환한 토큰 usage가 있을 때만
결과에 저장됩니다.

## 입력 JSONL

한 행은 하나의 검수 시나리오입니다. `corpus`는 모델마다 동일하게 전달되는
승인 근거이며, 데이터셋이 준비되지 않은 상태에서 모델 품질 점수를 만들지 않기
위해 사람이 검수한 자료만 넣습니다.

```json
{
  "case_id": "ECON-001",
  "question": "기준금리가 오르면 대출금리는 어떻게 변할까?",
  "history": [
    {"role": "user", "content": "기준금리가 뭐야?"},
    {"role": "assistant", "content": "기준금리는 ..."}
  ],
  "learning_concept": "기준금리",
  "incorrect_answer": "기준금리가 오르면 대출금리가 항상 내려간다",
  "corpus": [
    {
      "document_id": "BOK-001",
      "chunk_id": "BOK-001:01",
      "source": "bok-reviewed",
      "title": "기준금리",
      "review_status": "approved",
      "content": "검수된 한국은행 설명 ..."
    }
  ],
  "personalized_context": null
}
```

## 합성 벤치마크 준비 (비Gold 운영 지표용)

로컬 합성 벤치마크 `data/evaluation/synthetic_tutor_benchmark_v1.jsonl`(Git 제외, `SYNTHETIC_NOT_CANONICAL`)은
청크 ID가 `문서ID/chunk-NNNN` 형태라 인용 `[출처: 문서ID/청크ID]`가 문서 ID를 두 번 포함합니다. 모델이 이를
줄여 쓰면 인용 검증에서 탈락합니다. 원본은 고치지 않고 새 버전을 만듭니다.

```bash
.venv/bin/python scripts/prepare_synthetic_benchmark.py \
  data/evaluation/synthetic_tutor_benchmark_v1.jsonl \
  data/evaluation/synthetic_tutor_benchmark_v1_1.jsonl --emit-corpus
```

`--emit-corpus`는 비교 실행기가 읽는 `corpus`를 함께 씁니다. 지연·비용·인용 형식 준수 같은 운영 지표 측정
(`--stage live_smoke`)에만 쓰며 Gold 평가나 모델 선정 근거가 아닙니다.

## 실행

기본 실행은 네트워크·API 키를 사용하지 않는 Mock 모드입니다.

```bash
# 100행 빈 템플릿 생성. 기존 파일은 덮어쓰지 않음
.venv/bin/python scripts/compare_tutor_models.py \
  --init-template data/evaluation/tutor_model_cases.jsonl --count 100

# 고정 근거를 채운 뒤 오프라인 경로 확인
.venv/bin/python scripts/compare_tutor_models.py \
  data/evaluation/tutor_model_cases.jsonl \
  --output reports/model_comparison/mock_results.jsonl
```

실제 유료 호출은 명시적으로 `--execute`를 붙인 경우에만 수행됩니다. 키는
환경변수에서만 읽고 결과 JSONL이나 로그에 남기지 않습니다.

API 키 없이 현재 모델 가용성·가격·지원 파라미터만 확인하려면 다음을 실행합니다.

```bash
.venv/bin/python scripts/refresh_openrouter_catalog.py
```

```bash
OPENROUTER_API_KEY=... .venv/bin/python scripts/compare_tutor_models.py \
  data/evaluation/tutor_model_cases.jsonl \
  --output reports/model_comparison/live_results.jsonl --execute \
  --run-location <실행 위치 이름표> \
  --max-calls 10 --max-cost-usd 1.0 --max-retries 1
```

`--max-calls`는 재시도까지 포함한 provider 시도 횟수입니다. LLM 클라이언트의 자체 재시도는 비교 실행기에서
끕니다. 남는 재시도는 `--max-retries`와 튜터 파이프라인의 단계 재시도(운영과 같음) 두 가지이고, 둘 다 이 횟수와
`retry_count`에 들어갑니다. 재시도마다 단계 타임아웃을 새로 적용합니다. `--max-retries 0`이어도 실패한 생성은 파이프라인이 다시 시도합니다. 비용 상한을 넘으면
추가 사례는 `blocked_budget`으로 기록합니다. 평가 중 모델을 다른 모델로
자동 교체하지 않으며, catalog에서 사용할 수 없는 모델은
`excluded_unavailable_model`로 남깁니다. GPT-5.4 Mini처럼 `temperature`를
지원하지 않는 모델에는 해당 파라미터를 전달하지 않습니다.

프로세스가 중단되면 같은 명령을 다시 실행하면 됩니다. 성공(`ok`, `mock`,
`smoke_ok`, `no_evidence`)한 동일 모드·동일 반복 순번의 `(case_id, model_id)` 행은
건너뛰고, 오류 행은 재시도합니다. 반복 순번이 없는 이전 결과 행은 순번 1로 봅니다. `--no-resume`를 사용하면 완료 행도 다시 실행합니다.

특정 모델만 소규모로 확인할 수도 있습니다.

```bash
.venv/bin/python scripts/compare_tutor_models.py \
  data/evaluation/tutor_model_cases.jsonl \
  --model openai/gpt-5.4-mini --model qwen/qwen3.5-flash-02-23 \
  --max-cases 5
```

### 운영 모델 기준선

`--include-production-baseline`을 주면 Settings의 튜터 모델(`TUTOR_LLM_MODEL`, 없으면 `LLM_MODEL`)을 비교 대상
맨 앞에 기준선으로 넣습니다. 모델 이름은 코드에 없고 Settings에서만 읽습니다.

- 기준선은 선정 후보가 아닙니다. 모델 선정 게이트(`app/evaluation/model_selection.py`)는 카탈로그 5개 모델만 봅니다.
- 카탈로그에 단가가 없으므로 비용은 live 실행에서 OpenRouter 카탈로그가 단가를 줄 때만 계산하고, 아니면 `null`입니다.
- 튜터 provider가 `openrouter`가 아니면 실행하지 않습니다(비교 실행기는 OpenRouter만 호출).
- 후보와 같은 모델이면 한 번만 실행합니다.
- 로컬 실행은 로컬 `.env`를 읽습니다. 운영과 같은 모델로 비교하려면 운영 SSM 값을 명시합니다.

```bash
TUTOR_LLM_PROVIDER=openrouter TUTOR_LLM_MODEL=<운영 SSM의 TUTOR_LLM_MODEL> \
  .venv/bin/python scripts/compare_tutor_models.py CASES.jsonl \
  --include-production-baseline --stage live_smoke --execute \
  --run-location <실행 위치 이름표> --max-cases 20 --max-cost-usd 0.5 --output reports/model_comparison/g2_<날짜>.jsonl
```

결과 행에는 모델 ID, 모드, 상태, 전체 지연시간, 입력 hash, prompt version,
grounding 상태, 인용 청크, provider usage, reasoning token(제공되는 경우),
계산 가능한 비용, 안전한 오류 유형/코드, 호출 조건(`conditions`, 아래 "응답 시간
측정 규칙")이 들어갑니다. 원문 프롬프트는 결과에 저장하지 않습니다.

`grounding`에는 운영 로그 `tutor_grounding`과 같은 보류 사유(`hold_reason`)와 인용 건수, 근거 수가 들어가고,
`output_truncated`는 답변이 출력 상한이나 글자 수 자르기에 닿았는지(`true`/`false`/`null`)입니다. 항목과 사유 값은
`docs/rag_pipeline.md` 6절에 있습니다. 이 두 항목이 생기기 전의 결과 파일에는 값이 없습니다.

답변 생성 호출의 시간도 따로 남깁니다(`app/model_comparison/timing.py`, 비교 실행기 전용).

| 항목 | 뜻 |
|---|---|
| `ttft_ms` | 생성 요청을 보낸 뒤 내용이 있는 첫 조각이 올 때까지(ms). 빈 조각과 추론 조각은 세지 않는다. 스트리밍으로 받을 수 없는 어댑터이면 `null` |
| `generation_ms` | 생성 요청을 보낸 뒤 마지막 조각까지(ms). `latency_ms`는 메모리 검색·검증·재시도까지 포함한 사례 하나의 시간이며 호출 간격(`--min-interval-ms`)을 기다린 시간은 뺀다. 임베딩과 DB 시간이 없으므로 튜터 전체 응답 시간이 아니다 |
| `output_tokens_per_second` | provider usage의 출력 토큰 수 ÷ 첫 조각 이후 시간. 요청 하나의 출력 속도이며 시스템 처리량이 아니다. usage가 없으면 `null`(추정하지 않음) |
| `tpot_ms` | (`generation_ms` − `ttft_ms`) ÷ (출력 토큰 수 − 1). 토큰 수는 provider usage만 쓴다. usage가 없거나, 토큰이 1개 이하이거나, 내용 조각이 1개뿐이거나, 추론 토큰이 있거나, 내용보다 먼저 추론 조각이 왔으면 `null`. 추론 조각이 왔는데 추론 토큰 수를 알려 주지 않아도 `null` |
| `first_reasoning_ms` | 내용보다 먼저 온 첫 추론 조각까지(ms). 없으면 `null`. 답이 끝날 때 오는 추론 서명 조각은 세지 않는다 |
| `content_chunk_count` | 내용이 있는 조각의 수 |
| `chunk_gap_median_ms`, `chunk_gap_p95_ms`, `chunk_gap_max_ms` | 내용이 있는 조각 사이 시간의 중간값, p95(nearest-rank), 최댓값. 조각이 2개 미만이면 `null` |

- 조각 하나에 토큰이 여러 개 들어올 수 있으므로 조각 간격은 토큰 간격이 아니다. 조각의 크기는 제공사마다 달라서 조각 간격으로
  모델의 속도 순위를 매기지 않는다.
- 추론 토큰은 출력 토큰 수에 들어가지만 첫 내용 조각 전에 만들어진다. 그대로 나누면 실제보다 빠르게 나오므로 `tpot_ms`를 비운다.
  `output_tokens_per_second`는 뜻을 바꾸지 않았으므로 추론 토큰이 있는 행에서는 실제보다 크게 나올 수 있다.
- LlamaIndex 어댑터는 첫 조각의 `content`가 `null`이면 그 조각을 넘기지 않는다. 이때 `first_reasoning_ms`는 다음 추론 조각의
  시각이 된다.
- 2026-12-16 이전 실행에서는 답 뒤의 추론 서명 조각도 추론으로 보아, 추론 토큰이 0인 Gemini 행의 `tpot_ms`가 비어 있고
  `first_reasoning_ms`에 답이 끝날 무렵의 시각이 들어 있다.
- 조각별 시각과 본문은 저장하지 않는다. `tpot_ms`부터 여섯 항목은 2026-12-16 이전 행에 없고, 아직 집계 표에 나오지 않는다.

생성은 스트리밍으로 받고(`stream_options.include_usage` 요청), 받은 조각을 합쳐 기존과 같은 답변 문자열·usage로
넘깁니다. 운영 경로(`AnswerGenerator`, 내부 API)는 스트리밍을 쓰지 않으며 바뀌지 않습니다. 모델 선정의
`liveOperations` 게이트는 `ttft_ms` 값이 `null`이 아닌 live 성공 행이 있어야 TTFT를 측정한 것으로 봅니다.

이 실행기는 모델별 응답을 생성하고 운영 로그를 남기는 단계까지 담당합니다.
정확성·grounding·오개념 진단·개인화·교수 전략 점수는 검수된 gold 필드와 별도
평가기를 연결한 뒤 산출해야 하며, 현재 구현은 점수를 임의로 만들지 않습니다.

## 응답 시간 측정 규칙

LLM 응답 시간은 어디서 호출했는지(개발 노트북인지, 운영과 같은 리전의 서버인지), 어떤 경유 방식과 API 제공자를
거쳤는지, 그 시각의 라우팅 상태에 따라 달라진다. 그래서 한 번 잰 완료 시간으로 모델이 빠르다·느리다고 말하지 않는다.

1. 응답 시간 수치는 **조건과 표본 수와 함께만** 적는다. 조건은 아래 `conditions` 항목이다. 조건이 하나라도 다른 실행은
   한 줄로 합치지 않는다.
2. 같은 사례를 모델마다 여러 번 실행한다(`--repeat N`). 실행 순서는 모델을 몰아서 돌리지 않고 사례마다 모든 모델을 한 번씩
   번갈아 돌리며, 사례·반복마다 시작 모델을 바꾼다. 특정 시간대의 지연이 한 모델에만 몰리지 않게 하기 위해서다.
3. 모델마다 그 실행의 첫 호출(연결 수립 포함)은 분포에서 빼고 따로 적는다.
4. 표본 수가 기준에 못 미치는 조합은 수치 옆에 "표본 부족"을 적는다. 기준 값은 집계할 때
   `--min-samples`로 받으며 기본값이 없다. 사용한 기준 값을 결과와 함께 적는다.
5. 중간값의 순서로 순위를 매기지 않는다. 빠르고 느림은 조건이 같은 조합끼리 짝 비교로만 판정한다(아래 "보고서와 판정").
6. 응답 시간과 비용을 추정해서 채우지 않는다. 응답에 없는 값은 `null`이다.
7. 재시도가 있었던 행(`retry_count` > 0)은 분포에서 빼고 건수를 따로 적는다. 행에 남은 시간이 첫 시도의 것이 아니기 때문이다.
8. 첫 시도가 타임아웃으로 끝난 호출은 버리지 않고 "타임아웃 값 이상"인 표본으로 넣는다. 재시도가 성공했어도 같다. 백분위가
   그 표본에 걸리면 숫자 대신 "20,000 이상"처럼 적는다. 429·5xx 같은 오류는 분포에 넣지 않고 오류율로 센다.
9. 호출 간격 대기는 `latency_ms`와 단계 타임아웃에 들어가지 않는다.

2026-12-15 이전 실행은 LLM 클라이언트의 자체 재시도(실패 시 최대 3회)가 켜져 있었다. 그 재시도는 `retry_count`와 호출
수에 남지 않았고, 있었다면 대기 시간이 응답 시간에 포함됐다. 이전 결과에서 실제로 일어났는지는 확인할 수 없다.

2026-12-15에 규칙 7~9를 적용하기 전에는 `--min-interval-ms`를 준 실행의 `latency_ms`에 대기 시간이 들어갔고, 간격이 단계
타임아웃보다 길면 정상 호출도 타임아웃으로 기록될 수 있었다. 간격 값은 결과 행에 남지 않는다. `generation_ms`와 `ttft_ms`는
영향을 받지 않았다.

### 라우팅 방식: PINNED와 AUTO

| 방식 | 요청 | 답하는 질문 |
|---|---|---|
| `AUTO` (기본) | `provider` 객체를 보내지 않는다. 지금 운영과 같다 | 운영처럼 썼을 때의 속도와 안정성 |
| `PINNED` (`--pin 모델ID=제공사슬러그`) | `only`에 제공사 하나, `allow_fallbacks=false`, `require_parameters=true` | 제공사를 고정했을 때 어떤 모델+제공사 조합이 빠른가 |

```bash
# 슬러그는 카탈로그의 providers[].tag 값이다. 키가 필요 없고 모델을 부르지 않는다
.venv/bin/python scripts/refresh_openrouter_catalog.py --model <모델ID> --output /tmp/catalog.json

# 실제 호출은 승인 뒤에만. --pin을 준 조합만 실행한다. 같은 모델을 여러 제공사로 줄 수 있다
.venv/bin/python scripts/compare_tutor_models.py CASES.jsonl --stage live_smoke --execute \
  --pin <모델ID>=<슬러그> --pin <모델ID>=<다른 슬러그> \
  --run-location <실행 위치 이름표> --max-cases K --max-calls <상한> --max-cost-usd <상한> --output <파일>
```

- 제공사 이름을 코드에 적지 않는다. 슬러그가 카탈로그의 엔드포인트 하나와 정확히 맞지 않거나, 리전·양자화가 다른 엔드포인트까지
  함께 가리키면 호출 전에 거부하고 쓸 수 있는 슬러그를 보여 준다.
- 404가 오면 그 조합은 `excluded_condition_not_met`(조건 불충족)으로 적고 더 부르지 않는다. 다른 제공사로 바꾸거나 파라미터를
  빼지 않는다.
- PINNED에서 응답한 제공자가 카탈로그의 표시 이름과 다르거나 값이 없으면 집계에서 빼고 건수를 적는다. 답을 받기 전에 실패했거나
  타임아웃된 호출은 제공자 값이 없어도 남긴다. 그 요청은 고정한 제공사로만 갈 수 있기 때문이다.
- 표시 이름에는 리전과 서비스 등급이 나오지 않는다. 이름이 맞아도 그 둘까지 확인한 것은 아니다.
- 비용은 고정한 엔드포인트의 단가로 계산한다.
- PINNED와 AUTO는 한 줄로 합치거나 함께 순위를 매기지 않는다. 문제은행 비교와 개인화 컨텍스트 비교는 AUTO로만 실행한다.

### 결과 행의 호출 조건 (`schema_version` 3)

| 항목 (`conditions.*`) | 뜻 | 값이 없을 때 |
|---|---|---|
| `run_location` | 실행한 사람이 `--run-location`으로 준 이름표(예: `dev-laptop-seoul`, `ec2-ap-northeast-2`). 추측해서 채우지 않는다. `--execute`에서는 필수 | 모의 실행에서 생략하면 `null` |
| `started_at` | 그 행의 실행 시작 시각(UTC, ISO 8601) | — |
| `route` | 경유 방식. 생성기를 만든 Settings의 provider 값(live는 `openrouter`, 모의 실행은 `mock`) | — |
| `requested_model_id` | 요청한 모델 ID | — |
| `response_model` | provider 응답이 돌려준 모델 값 | 응답에 없거나 호출이 없으면 `null` |
| `response_provider` | provider 응답이 돌려준 제공자 값(OpenRouter의 `provider`) | 응답에 없거나 호출이 없으면 `null` |
| `repetition` | 반복 순번(1부터) | 이전 행은 1로 본다 |
| `first_call_for_model` | 그 실행에서 이 모델의 첫 생성 호출인지 | 생성 호출이 없으면(`no_evidence`, 오류 전 차단) `null` |
| `retry_count` | 성공 또는 최종 실패까지의 재시도 횟수 | 생성 호출이 없으면 `null` |
| `streamed` | 스트리밍으로 받았는지 | 생성 호출이 없으면 `null` |
| `timeout_ms` | 시도 하나를 끊는 타임아웃(단계 타임아웃과 LLM 타임아웃 중 짧은 값) | 생성 호출이 없거나 2026-12-15 이전 행이면 `null` 또는 항목 없음 |
| `first_attempt_outcome` | 첫 시도의 결과: `ok`, `timeout`, `error` | 위와 같음 |
| `first_attempt_ttft_ms`, `first_attempt_provider` | 첫 시도의 첫 조각 시간과 응답한 제공자 | 조각을 받기 전에 끝났으면 `null` |
| `routing_mode` | `PINNED` 또는 `AUTO` | 버전 2 이하의 행에는 없음. 집계에서 다른 행과 합치지 않는다 |
| `requested_provider`, `requested_provider_name` | 고정한 제공사의 슬러그와 카탈로그의 표시 이름 | AUTO이면 `null`. 모의 실행은 카탈로그를 읽지 않아 이름이 `null` |
| `generation_id` | OpenRouter의 생성 ID. 나중에 청구 비용과 시도 이력을 조회할 때 쓴다 | 응답에 없거나 호출이 없으면 `null` |
| `cached_input_tokens`, `cache_write_tokens` | 프롬프트 캐시에서 읽은·캐시에 쓴 입력 토큰 수 | 응답에 없으면 `null`. 0과 다르다 |
| `finish_reason` | 생성이 끝난 이유 | 응답에 없으면 `null` |
| `cache_mode` | `RECORD`(운영 프롬프트 그대로) 또는 `AVOID`(앞에 임의 값을 넣음) | 2026-12-16 이전 행에는 없음 |
| `plan_sha256`, `time_block` | 실험 계획 파일의 해시와 시간대 묶음 이름 | 계획 없이 실행했으면 `null` |

프롬프트 버전(`prompt_version`)과 입력·출력 토큰 수(`usage.input_tokens`, `usage.output_tokens`)는 기존 항목을 그대로 쓴다.

### 반복 실행과 집계

```bash
# 실제 호출은 승인 뒤에만. 호출 수 = 모델 수 × 사례 수 × N (재시도 별도)
OPENROUTER_API_KEY=... .venv/bin/python scripts/compare_tutor_models.py CASES.jsonl \
  --stage live_smoke --execute --repeat N --run-location <실행 위치 이름표> \
  --max-cases K --max-calls <상한> --max-cost-usd <상한> \
  --output reports/model_comparison/<실행 이름>.jsonl

# 외부 호출 없음. 표본 기준 값은 직접 정해서 준다
.venv/bin/python scripts/summarize_comparison_latency.py \
  reports/model_comparison/<실행 이름>.jsonl --min-samples <기준> \
  [--mode live_smoke]
```

반복 순번과 고정한 제공사는 완료 판단 키에 들어간다. 같은 출력 파일에 `--repeat 3`으로 이어 실행하면 이미 끝난 순번 1·2는 건너뛰고
순번 3만 실행한다. 실행 위치나 경유 방식을 바꾼 실행은 출력 파일을 따로 쓴다(같은 파일에 쓰면 완료된 행으로 보고 건너뛴다).

집계(`app/model_comparison/latency_summary.py`)는 조건 조합(요청 모델, 경유 방식, 라우팅 방식, 고정한 제공사, 캐시 방식, 응답한 제공자, 실행 위치, 스트리밍,
프롬프트 버전)마다 표본 수, 생성 시간·첫 토큰 시간·전체 시간의 중간값·p95·최소·최대, 초당 출력 토큰 중간값을 낸다.
백분위는 nearest-rank(p95 = 작은 쪽부터 `ceil(0.95 × n)`번째 값)다. 호출 조건이 없는 이전 행은 "조건 미기록"으로 따로
보인다. 오류·예산 차단 행은 분포에 넣지 않고 상태별 건수로만 적는다.

- 타임아웃 표본에 걸린 통계는 JSON에서 값이 `null`이고 하한이 `at_least`에 있다.
- 안정성 표는 첫 호출과 재시도한 호출까지 세고, 호출 수를 분모로 타임아웃율·오류율·재시도율을 낸다. 타임아웃은 첫 시도나 마지막
  시도가 타임아웃인 호출이고, 오류는 그 밖의 이유로 최종 실패한 호출이다. 재시도로 회복된 오류는 재시도에만 들어간다.
- 타임아웃된 호출은 제공자를 모르는 경우가 많다. 추측해서 나누지 않고 따로 한 줄로 두며, 같은 모델의 다른 줄에는 "제공자 모르는
  타임아웃 있음"을 붙인다.
- 타임아웃 값이 남지 않은 이전 행은 건수만 세고 "타임아웃 값 미기록"을 붙인다.
- 실패한 행을 이어 실행하면 실패한 호출과 다시 부른 호출을 각각 하나로 센다.

### 실험 계획 파일로 반복 측정하기

본 실험은 `scripts/run_latency_experiment.py`로 한다. 모델 조합, 사례, 반복 수, 시간대 묶음, 상한, 판정 기준을 실행 전에 계획
파일(JSON)에 고정한다. 계획 파일에는 사례 ID만 있고 질문이나 답변은 없다.

```bash
# 1. 초안. 사람이 정할 값(실행 위치, 호출·비용 상한, 최소 의미 차이)은 주지 않으면 null로 남는다
.venv/bin/python scripts/run_latency_experiment.py draft CASES.jsonl --name <이름> \
  --combination <모델ID>=<제공사 슬러그> --combination <모델ID>=<제공사 슬러그> \
  --block morning=3 --block evening=3 --cases-per-size 3 \
  --primary-metric generation_ms --output <계획>.json

# 2. 검사. 총 호출 수, 예상 비용, 사례별 입력 길이, 남은 행을 보여 준다. 외부 호출 없음
.venv/bin/python scripts/run_latency_experiment.py check <계획>.json \
  --usage-from reports/model_comparison/<이전 실행>.jsonl

# 3. 시간대 묶음을 하나씩 실행한다. --execute가 없으면 모의 실행이다. 실제 호출은 승인 뒤에만
.venv/bin/python scripts/run_latency_experiment.py run <계획>.json --block morning \
  --output reports/model_comparison/<실행 이름>.jsonl [--execute]
```

- **조합:** 슬러그를 주면 모든 조합이 PINNED, 주지 않으면 모두 AUTO다. 한 계획에 섞을 수 없다.
- **사례:** 모의 실행으로 모델까지 가는 사례만 남기고 입력이 짧은 것, 중간, 긴 것을 같은 수로 고른다. 가장 긴 입력과 짧은 입력의
  비율을 함께 보여 준다. 글자 수는 실제 프롬프트의 길이이고, 토큰 수는 이전 실행에서 provider가 보고한 값만 쓴다.
- **시간대 묶음:** 한 번에 한 묶음만, 적힌 순서대로 실행한다. 반복 순번은 묶음을 이어서 센다(`morning` 1~3, `evening` 4~6).
  묶음마다 조합별 첫 호출이 분포에서 빠진다. 다른 시간대에 실행하는 것은 사람이 지킨다. 마지막 행의 시각을 보여 준다.
- **멈추는 조건:** 계획 파일이 실행 중에 바뀌면 다음 호출 전에 멈춘다. 다른 계획의 행이 있는 출력 파일, 바뀐 사례 파일, 다른 프롬프트
  버전, 계획의 커밋과 다른 코드(`app`, `scripts`, `requirements.txt`)도 거부한다.
- **실패한 호출은 결과다.** 위의 일반 이어 하기와 달리 오류나 타임아웃으로 끝난 호출을 다시 부르지 않는다. 상한에 막혀 보내지 못한
  행만 남은 것으로 센다.
- **상한:** 호출 수와 비용은 계획 전체에 걸쳐 센다. 단가를 모르는 조합이 있으면 실제 실행을 거부한다.
- **예상 비용:** 이전 실행에서 보고된 토큰 수 × 정가다. 하나라도 모르면 `unknown`이다. 재시도와 캐시 할인은 넣지 않는다.

결과 행에는 `plan_sha256`, `time_block`, `cache_mode`가 더 남는다.

### 프롬프트 캐시

같은 입력을 반복하면 제공사의 프롬프트 캐시에 걸릴 수 있다. 튜터 프롬프트는 앞부분의 규칙이 모든 사례에서 같으므로 다른 사례끼리도
걸릴 수 있다. 기본(`RECORD`)은 막지 않고 기록하며, 집계는 `cached_input_tokens`가 0인 행, 0보다 큰 행, 값이 없는 행(캐시 여부
모름)을 나눠 보여 준다. 타임아웃된 호출은 usage가 없어 늘 "모름"이다.

`draft --avoid-cache`는 프롬프트 맨 앞에 호출마다 다른 짧은 값을 넣어 캐시를 피한다(`AVOID`). 운영 프롬프트는 바뀌지 않지만 모델이
받는 입력은 달라지므로 `RECORD` 행과 합치지 않는다.

### 보고서와 판정

```bash
# 외부 호출 없음. 계획 파일의 주 지표와 최소 의미 차이를 그대로 쓴다
.venv/bin/python scripts/report_latency_experiment.py reports/model_comparison/<실행>.jsonl \
  --plan <계획>.json --min-pairs <기준> [--baseline <운영 모델ID>] --output-dir <폴더>
```

`report.md`, `report.json`, 그래프 PNG를 만든다. 집계만 있고 질문, 답변, 사례 ID, 행 단위 값은 없다. 그래프의 분포에는 호출별 시간이
점으로 나온다. 계획으로 실행한 결과는 그 계획 파일이 없으면 거부하므로, 결과를 본 뒤에 기준을 바꿀 수 없다. 계획 없이 실행한
결과는 `--min-difference-ms`를 직접 준다.

| 판정 | 조건 |
|---|---|
| `빠름` / `느림` | 차이의 95% 구간이 0을 포함하지 않고, Holm 보정한 p가 0.05 미만이고, 차이가 최소 의미 차이 이상 |
| `구분되지 않음` | 그 밖의 경우. 속도가 같다는 뜻은 아니다 |
| `판단할 수 없음` | 짝이 `--min-pairs`보다 적음, (시간대, 사례) 단위가 10개 미만, 단위 수로는 보정을 통과할 수 없음, 조건 불충족 |

- **짝:** 같은 사례, 같은 반복 순번의 두 호출이다. 차이의 **중간값**을 본다. 한쪽만 타임아웃이면 타임아웃 값으로 계산하므로 차이가
  실제보다 작게 나온다. 둘 다 타임아웃이면 뺀다.
- **구간:** (시간대 묶음, 사례) 단위로 다시 뽑는 부트스트랩이다. 시드를 고정한다.
- **p:** 같은 단위로 부호를 뒤집는 순위 검정이다. 부트스트랩으로 p를 내면 합성 데이터에서 속도가 같은 5개 조합 가운데 하나라도
  "빠름/느림"으로 나오는 경우가 10~20%였고, 이 검정은 0~7%였다(목표 5%, 단위 10~27개, 설정마다 150회 반복).
- **검출력:** 단위가 적으면 실제 차이도 놓친다. 같은 합성 데이터에서 25% 차이를 찾은 비율은 단위 10개에서 약 50%, 18개(짝 54개)에서
  약 80%, 27개(짝 81개)에서 약 93%였다. 실제 데이터의 변동이 다르면 달라진다.
- **구간과 p가 엇갈리면** "짝마다 방향이 일정하지 않음"으로 적는다. 보통은 빠르지만 가끔 매우 느린 조합이 그렇다.
- **순위:** 더 빠르다고 판정된 조합 수 + 1이다. 서로 구분되지 않는 조합은 같은 순위지만, 제3의 조합과의 판정이 다르면 순위가 갈릴
  수 있다.
- **백분위:** P95는 20건, P99는 100건부터 적는다. 백분위가 최댓값과 같아지지 않는 최소한이며 안정적이라는 뜻이 아니다.
- **타임아웃에 걸린 값**은 "이상"을 붙인다. 표준편차는 타임아웃이 하나라도 있으면 비운다.
- **AUTO의 조합은 모델 하나다.** 응답한 제공자가 여럿이어도 한 조합으로 보고, 가장 많이 응답한 제공자가 아닌 응답의 비율을 적는다.
- 표본이 20건 미만인 조합은 그래프에 그리지 않는다. 시간대 묶음이 하나뿐이면 시간대 그래프를 만들지 않는다.

### 조건이 남아 있지 않은 이전 수치

아래 기록의 응답 시간 수치는 지우지 않는다. 다만 다음 조건이 결과 행에 없으므로 이 규칙의 비교 근거로 쓰지 않는다.

| 기록 | 남아 있는 조건 | 남아 있지 않은 조건 |
|---|---|---|
| 프롬프트 버전 예비 비교 (2026-12-01)의 "지연 p50 / p95" | 모델, 프롬프트 버전, 사례 수 | 실행 위치, 응답한 제공자, 반복(사례당 1회), 첫 호출 제외 여부. 생성 23건 기준 |
| 생성 속도 예비 비교 (G2, 2026-12-02)의 첫 토큰·생성 시간·출력 토큰/초 | 모델, 프롬프트 버전, 실행 시각, 실행 위치(문서에만 "개발 노트북(서울)"), 첫 호출 제외 | 결과 행의 실행 위치, 응답한 제공자, 반복(사례당 1회). 모델마다 표본 6건 |
| 출력 길이 점검 (G3, 2026-12-02)의 토큰당 생성 시간·첫 토큰 비중 | G2와 같음(G2 결과 재집계) | G2와 같음 |
| G2 절의 "운영 측정(2.6~3.9초)" | 운영 쪽 측정이라는 것 | 측정 출처, 표본 수, 분포, 실행 조건 |
| `docs/proposals/verified_answer_reuse_g5.md`와 `docs/proposals/tutor_progress_status_g4.md`의 "운영 측정 2.6~3.9초" | 운영 쪽 생성 시간이라는 것 | 위 G2 절의 수치와 같음 |
| `docs/BOK_KNOWLEDGE_BASE.md`의 검색 전용 "cold start 약 1.55 s, warm average 약 49.9 ms" (LLM 응답 시간이 아님) | PostgreSQL·pgvector 버전, 임베딩 종류, 사례 수. 사례별 시간은 `docs/bok_evaluation_results.json` | 실행 위치, 실행 시각, 반복 횟수. 본문에 중간값·최소·최대 없음 |

## 형식 준수 지표 (LLM 없음)

`scripts/format_compliance_report.py`는 결과 JSONL을 `(prompt_version, model_id)`별로
묶어 건수와 비율만 출력합니다(`app/evaluation/format_compliance.py`). 보류 판정은
`grounding_status`로 하고, 형식 지표의 분모는 보류되지 않은 답변입니다. 프롬프트
버전이 다르면 `--output`을 따로 써야 합니다. 결과 저장소는 `(case_id, model_id, mode, 반복 순번)`으로
완료를 판단하므로 같은 파일에 이어 쓰면 새 버전 실행이 건너뛰어집니다.

지표는 출처 줄 위치, 확인 질문 1개, 문장 수 4~7, 마크다운 없음, 내부 식별자 비노출에 더해 관리용 항목 없음(URL, `검수=` 같은 라벨, 검색방식)과 느낌표·이모지 없음까지 7개입니다(`all_format_checks_rate`는 7개 모두 충족한 비율). 출처 이름 언급(`names_source_when_available`)은 v3.1 프롬프트 규칙과 같게, 인용한 문서에 발행처와 제목이 **둘 다** 있는 답변만 분모로 따로 세고(`source_name_applicable_count`), 본문이 그 발행처와 제목을 둘 다 말해야 통과로 봅니다. 하나라도 없으면 프롬프트가 "학습자료에는"이라고만 쓰게 하므로 해당 없음입니다. 이름은 사례 파일의 근거에서만 가져오고 만들어 내지 않습니다.

```bash
.venv/bin/python scripts/format_compliance_report.py RESULTS_V2.jsonl RESULTS_V3.jsonl \
  --cases data/evaluation/synthetic_tutor_benchmark_v1_1.jsonl
```

요약에는 `hold_reason_counts`(오류가 아닌 행의 보류 사유별 건수, 통과는 `NONE`, 사유가 없는 옛 행은 `UNRECORDED`)와
`output_truncated_count`도 들어갑니다.

## 프롬프트 버전 예비 비교 (2026-12-01, 비Gold)

- 조건: `google/gemini-3.1-flash-lite`, `synthetic_tutor_benchmark_v1_1` 50건(합성 근거),
  `--stage live_smoke`. v2는 main(`tutor-v2-personalized-context`, 기존 질의 재작성),
  v3는 T1~T4 적용 브랜치(`tutor-v3-teaching-moves`).
- Gold 상태: 미승인. 60점 루브릭 점수는 NOT_EVALUATED. 아래는 운영·형식 지표뿐이다.
- 이 표는 지표가 5개였을 때 계산했다. 7개 기준 수치와 섞지 않는다.
- 50건 중 27건은 두 버전 모두 근거 검색 결과가 없어(`no_evidence`) 생성 전에 보류됐다.

| 지표 | v2 | v3 |
|---|---:|---:|
| 근거가 검색된 사례 | 23 | 23 |
| 그중 전달(GROUNDED) | 4 | 22 |
| 전체 보류율(50건 기준) | 0.92 | 0.56 |
| 형식 5개 항목 모두 충족(전달된 답변 기준) | 0.00 | 0.95 |
| 출처 줄이 마지막 줄 | 1.00 | 1.00 |
| 확인 질문 1개(출처 줄 직전) | 0.50 | 0.95 |
| 문장 수 4~7 | 0.50 | 1.00 |
| 마크다운 없음 | 0.00 | 1.00 |
| 내부 식별자 비노출 | 1.00 | 1.00 |
| 문장 수 중앙값 | 13 | 5 |
| 평균 입력 토큰(재작성 포함, 생성된 행) | 560 | 1,787 |
| 평균 출력 토큰 | 374 | 173 |
| 지연 p50 / p95 (ms) | 2,443 / 2,866 | 1,558 / 1,819 |
| 추정 비용 합계 (USD, 카탈로그 단가) | 0.0336 | 0.0347 |

주의(2026-12-02): 이 비교를 실행할 때 비교 실행기에는 근거가 검색되지 않은 행(`no_evidence`, 버전마다 27건)에
앞 사례의 usage와 비용이 그대로 기록되는 버그가 있었다. 그래서 위 표의 "추정 비용 합계"는 실제보다 크다.
"평균 입력 토큰"은 생성된 행만 셌으므로 영향이 없다. 생성된 행만의 비용은 결과 파일이 남아 있지 않아 다시 계산하지
못했다. 버그는 이후 수정했다.

v2는 전달된 답변이 4건뿐이라 v2 형식 비율의 표본이 작다. 비용은 카탈로그 단가로 계산한
추정치이며 실제 청구액이 아니다. 근거가 검색된 23건에서 v2가 19건을 보류한 원인(출처 누락 또는
겹침 부족)은 결과 행에 남지 않아 확인하지 못했다.

## 생성 속도 예비 비교 (G2, 2026-12-02, 비Gold)

- 조건: 프롬프트 `tutor-v3.1-teaching-moves`, 합성 벤치마크 `synthetic_tutor_benchmark_v1_1` 앞 20건,
  `--stage live_smoke`, `--include-production-baseline`(운영 기준선 `openai/gpt-4o-mini`, 운영 배포 로그 기준).
- 실행: 2026-12-01 16:25~16:27 UTC, 개발 노트북(서울)에서 OpenRouter 호출. 운영 EC2와 네트워크 경로가 다르다.
- Gold 상태: 미승인. 품질 점수는 NOT_EVALUATED. 아래는 속도·비용·형식 지표뿐이다.
- 20건 중 13건은 모든 모델에서 근거가 검색되지 않아(`no_evidence`) 생성 전에 보류됐다. 모델마다 생성된 요청은 7건이고,
  표의 시간 값은 그중 첫 호출(연결 수립 포함)을 뺀 **6건**의 값이다. 표본이 작아 순위는 방향만 본다.
- 1건 비용은 생성된 요청 7건의 비용 평균이다(카탈로그 단가 기준 추정, 실제 청구액 아님).

| 모델 | 첫 토큰 p50 / p95 (ms) | 생성 p50 / p95 (ms) | 출력 토큰/초 | 평균 출력 토큰 | 1건 비용 (USD) | 생성 후 보류 | 형식 7개 충족 | 문장 수 중앙값 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `openai/gpt-4o-mini` (운영 기준선) | 1,034 / 1,491 | 3,929 / 5,123 | 69 | 219 | 0.00044 | 0/7 | 0.50 | 8 |
| `openai/gpt-5.4-mini` | 801 / 836 | 1,481 / 1,616 | 245 | 173 | 0.00236 | 0/7 | 1.00 | 5 |
| `google/gemini-3.1-flash-lite` | 879 / 1,324 | 1,650 / 1,808 | 248 | 170 | 0.00077 | 0/7 | 1.00 | 5 |
| `google/gemini-3-flash-preview` | 1,130 / 1,471 | 2,095 / 3,202 | 149 | 191 | 0.00158 | 0/7 | 1.00 | 6 |
| `anthropic/claude-haiku-4.5` | 1,043 / 1,394 | 2,611 / 3,145 | 214 | 343 | 0.00542 | 1/7 | 0.80 | 5 |
| `qwen/qwen3.5-flash-02-23` | 555 / 757 | 4,100 / 4,722 | 189 | 700 | 0.00031 | 7/7 | — | — |

- 출력 토큰 수는 스트리밍의 마지막 조각 usage로 받았다. 추론 토큰을 따로 보고한 모델은 없었다.
- 운영 기준선의 생성 시간(p50 3.9초)은 운영 측정(2.6~3.9초)과 같은 범위이고, 출력 속도가 후보의 1/2~1/3 수준이다.
- `qwen/qwen3.5-flash-02-23`은 모든 생성 답변이 `llm_max_output_tokens`(700) 상한에 닿았고 전부 보류됐다.
- 생성된 요청 7건의 사례 ID는 모든 모델에서 같다.

## 출력 길이 점검 (G3, 2026-12-02, 비Gold)

위 G2 결과를 다시 집계했다. 외부 호출은 없다. 출력 토큰은 생성된 7건, 시간 관계는 첫 호출을 뺀 6건,
문장 수는 근거 검증을 통과해 전달된 답만 셌다(`app/evaluation/format_compliance.py`의 문장 분리).

| 모델 | 출력 토큰 p50 (최소~최대) | 문장 수 범위 | 7문장 초과 | 토큰당 생성 시간 | 생성 시간 중 첫 토큰 비중 p50 |
|---|---|---|---:|---:|---:|
| `openai/gpt-4o-mini` (운영 기준선) | 211 (138~253) | 5~8 | 3/7 | 17.4ms (r=0.79) | 0.26 |
| `openai/gpt-5.4-mini` | 176 (153~181) | 5 | 0/7 | 7.7ms (r=0.81) | 0.53 |
| `google/gemini-3.1-flash-lite` | 170 (152~197) | 4~6 | 0/7 | 4.2ms (r=0.35) | 0.54 |
| `google/gemini-3-flash-preview` | 191 (164~216) | 5~6 | 0/7 | (6건 회귀가 불안정) | 0.48 |
| `anthropic/claude-haiku-4.5` | 349 (269~455) | 4~6 | 0/6 | 3.3ms (r=0.87) | 0.41 |
| `qwen/qwen3.5-flash-02-23` | 700 (7건 모두 상한) | 전달 0건 | — | — | 0.14 |

- 토큰당 생성 시간은 출력 토큰 수와 `generation_ms`의 단순 회귀 기울기다. r은 상관계수다. 표본이 6건이라 방향만 본다.
- 운영 기준선은 생성 시간 p50 3.9초 중 첫 토큰 뒤 출력에 3.1초를 쓴다. 출력 토큰은 후보보다 20% 정도 많을 뿐이고,
  토큰당 시간이 후보의 2~5배다. 7문장 이내 후보 수준(약 170토큰)으로 줄어도 줄어드는 시간은 약 0.7초로 추정된다.
- 운영 기준선의 7문장 초과는 출력 상한(`llm_max_output_tokens` 700) 때문이 아니다(최대 253토큰). 같은 프롬프트에서
  다른 후보 4개는 모두 4~7문장을 지켰다.
- 출력 상한을 낮추면 답이 출처 줄 전에 잘려 근거 검증에서 보류될 수 있다. `qwen/qwen3.5-flash-02-23`은 7건 모두 상한에
  닿아 전부 보류됐다(추론 토큰은 따로 보고되지 않았다).
- `anthropic/claude-haiku-4.5`는 문장 수와 글자 수(p50 295자)가 다른 후보와 비슷한데 출력 토큰이 많다. 같은 한국어
  글자를 더 많은 토큰으로 세는 것으로 보이며, 시간보다 비용에 영향이 있다.
- 이 점검에서는 프롬프트 문구와 출력 상한을 바꾸지 않았다. 바꾸려면 전후 비교를 붙인 별도 PR로 한다.

## 인용 프롬프트 비교 (v3.1 vs v3.2, 2026-12-05, 비Gold)

이슈 #76(답을 만들고도 인용 검증에서 보류) 대응으로 바꾼 답변 프롬프트를 운영 기준선과 후보 하나에서 비교했다.

- 조건: 합성 벤치마크 `synthetic_tutor_benchmark_v1_1` 50건, `--stage live_smoke --max-cases 50`,
  `--include-production-baseline`(운영 기준선 `openai/gpt-4o-mini`) `--model google/gemini-3.1-flash-lite`,
  `--max-calls 60 --max-cost-usd 0.30 --max-retries 1`(버전마다).
- 코드: v3.1은 PR #77(보류 사유 기록)과 #80(비교 결과에 보류 사유 기록)을 합친 코드, 프롬프트 `tutor-v3.1-teaching-moves`.
  v3.2는 #82(번호 인용표기 `[출처: N]`과 서버 ID 매핑)와 #81(없는 번호·ID 인용만 버림)에 #80을 합친 코드,
  프롬프트 `tutor-v3.2-citation-label`. 실행 시점에 네 PR 모두 main에 병합되지 않았다.
- 버전마다 출력 파일을 따로 썼다. 결과 파일에는 답변 원문이 있어 레포에 올리지 않았다.
- Gold 상태: 미승인. 품질 점수는 NOT_EVALUATED. 아래는 보류·형식·비용 지표뿐이다.
- 50건 중 27건은 두 버전 모두 근거가 검색되지 않아(`no_evidence`) 생성 전에 보류됐다. 아래 표는 생성된 23건 기준이다.
- 비용은 카탈로그 단가로 계산한 추정치다: v3.1 $0.0292, v3.2 $0.0288(두 모델 합). 오류 0건, 출력 상한에 닿은 답 0건.

| 모델 | 버전 | GROUNDED | 보류 사유 (`hold_reason`) | 형식 7개 모두 충족 | 출력 토큰 p50 |
|---|---|---:|---|---:|---:|
| `openai/gpt-4o-mini` (운영 기준선) | v3.1 | 19/23 | `CITATION_MISSING` 3, `OVERLAP_INSUFFICIENT` 1 | 0.58 | 211 |
| `openai/gpt-4o-mini` (운영 기준선) | v3.2 | 18/23 | `OVERLAP_INSUFFICIENT` 4, `CITATION_MISSING` 1 | 0.56 | 190 |
| `google/gemini-3.1-flash-lite` | v3.1 | 22/23 | `OVERLAP_INSUFFICIENT` 1 | 1.00 | 200 |
| `google/gemini-3.1-flash-lite` | v3.2 | 23/23 | 없음 | 0.91 | 171 |

- 두 버전 모두 `CITATION_UNKNOWN_ID`(검색 결과에 없는 ID)가 0건이다. 이 벤치마크의 청크 ID는 `chunk-0000`처럼 짧아서,
  운영의 긴 ID(`문서ID:해시12자:순번`)를 옮겨 적다 틀리는 경우를 재현하지 못한다. 번호 인용표기의 주된 효과는 이 실행으로
  판단할 수 없고, 운영 배포 뒤 `tutor_grounding` 로그로 확인한다.
- 운영 기준선의 출처 누락은 3건에서 1건으로 줄었고, 겹침 부족은 1건에서 4건으로 늘었다. 늘어난 겹침 부족 4건 중 3건은
  `multiturn_personalized`, 1건은 `misconception_diagnosis` 사례이며, 네 건 모두 출처 표기 1개가 읽혀 근거와 일치했다.
  보류된 답은 결과 행에 보류 문구로 남아 모델 원문을 볼 수 없으므로, 프롬프트 때문인지 표본 변동인지 가르지 못했다.
- GROUNDED 합계는 두 버전 모두 41/46이다. 모델·버전당 23건이라 방향만 본다.
- `--stage live_smoke`는 `--max-cases`를 주지 않으면 1건만 실행한다. 이 비교의 첫 v3.1 실행이 그렇게 1건에서 끝나서
  `--max-cases 50`으로 다시 실행했다(완료된 1건은 이어받기로 건너뜀).
