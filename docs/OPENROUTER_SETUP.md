# OpenRouter LLM·Embedding 설정

## 기본 설정

프로젝트 루트에 `.env`를 직접 만들고 실제 키를 로컬 파일에만 입력한다.
`.env`와 `.env.example`은 모두 `.gitignore`에 포함되어 있으며 키를 소스나
문서에 저장하지 않는다.

```dotenv
OPENROUTER_API_KEY=sk-or-v1-<local-secret>
LLM_PROVIDER=openrouter
LLM_MODEL=openai/gpt-5.6-sol
LLM_BASE_URL=https://openrouter.ai/api/v1
EMBEDDING_PROVIDER=openrouter
EMBEDDING_MODEL=openai/text-embedding-3-small
EMBEDDING_BASE_URL=https://openrouter.ai/api/v1
EMBEDDING_DIMENSION=1536
LLM_TIMEOUT_SECONDS=30
LLM_MAX_OUTPUT_TOKENS=700
```

OpenAI 공식 Provider를 선택하려면 `LLM_PROVIDER=openai` 또는
`EMBEDDING_PROVIDER=openai`로 바꾸고 해당 Provider의 `OPENAI_API_KEY`를 별도로
설정한다. Provider 간 키를 자동으로 대체하지 않는다.

## 구현 동작

- `LLMFactory`는 LlamaIndex `OpenAI` 어댑터에 OpenRouter base URL과
  `OPENROUTER_API_KEY`를 전달한다.
- `EmbeddingModelFactory`는 OpenRouter의 OpenAI 호환 embeddings endpoint를
  사용한다. LlamaIndex 0.14의 내부 enum 검사를 통과시키면서 API 요청에는
  `openai/text-embedding-3-small` 전체 모델 ID를 보존한다.
- 응답 벡터의 길이가 `EMBEDDING_DIMENSION`과 다르면
  `ConfigurationError`를 발생시켜 pgvector 저장을 중단한다. 더미 벡터로
  대체하지 않는다.
- API 키가 없거나 OpenRouter 모델 ID가 `provider/model` 형식이 아니면 Factory
  생성 단계에서 설정 오류를 반환한다.

OpenRouter 공식 [Embedding API 문서](https://openrouter.ai/docs/api/api-reference/embeddings/create-embeddings)와
[Text Embedding 3 Small 모델 문서](https://openrouter.ai/openai/text-embedding-3-small/providers)에
따르면 `openai/text-embedding-3-small`은 `POST /api/v1/embeddings`에서
`dimensions: 1536`으로 요청할 수 있다. LLM은 OpenAI 호환 API base URL을
사용한다. 실제 연결은 키·네트워크·계정 크레딧이 필요하므로 기본 pytest에서는
호출하지 않는다.

## 라우팅과 캐시 (2026-12-16 공식 문서 확인)

운영 요청은 `provider` 객체를 보내지 않으므로 OpenRouter의 기본 라우팅을 따른다. 제공사 고정은 모델 비교 실행기에만 있다
([model_comparison.md](model_comparison.md)의 "PINNED와 AUTO").

| 확인한 동작 | 비교 측정에 주는 영향 |
|---|---|
| 기본 라우팅은 실질 가격, 처리 속도, 첫 토큰 시간, 429 빈도, 오류율로 제공사를 고르고 상위 제공사들 사이에서 가중 무작위로 나눈다 | AUTO의 제공사 구성은 시간에 따라 달라진다 |
| 프롬프트 캐시가 쓰이면 같은 대화의 다음 요청을 같은 제공사로 보낸다(사용이 없으면 60분 뒤 해제). 대화는 첫 메시지들의 해시로 구분한다 | AUTO에서 같은 사례를 반복하면 매번 새로 고르지 않을 수 있다 |
| `only`의 기본 슬러그는 그 제공사의 모든 리전·변형과 맞는다. `flex`·`fast` 같은 서비스 등급은 슬러그에 적어야 선택된다 | 리전이 여럿이면 구체적인 슬러그로 고정한다 |
| `allow_fallbacks=false`이고 조건에 맞는 엔드포인트가 없으면 404다. 계정의 허용 제공사 설정도 함께 적용된다 | 404는 조건 불충족으로 적는다 |
| `require_parameters=true`이면 요청한 파라미터를 모두 지원하는 엔드포인트로만 보낸다 | 카탈로그에 `max_tokens`가 없는 엔드포인트는 쓰지 못할 수 있다 |
| usage는 항상 응답에 들어 있고 `stream_options.include_usage`는 효과가 없다 | 비교 실행기는 이 값을 계속 보낸다. 고정 요청에서 문제가 없는지는 실제 호출로 확인해야 한다 |
| `usage.prompt_tokens_details`에 `cached_tokens`와 `cache_write_tokens`가 있다. 쓰기 토큰은 일부 모델만 돌려준다 | 없는 값은 `null`로 둔다 |

출처: [Provider Routing](https://openrouter.ai/docs/guides/routing/provider-selection),
[Service Tiers](https://openrouter.ai/docs/guides/features/service-tiers),
[Prompt Caching](https://openrouter.ai/docs/guides/best-practices/prompt-caching),
[Usage Accounting](https://openrouter.ai/docs/cookbook/administration/usage-accounting)

## 테스트

```bash
.venv/bin/python -m pytest -q tests/test_openrouter_config.py
.venv/bin/python -m ruff check app tests
```

실제 API 확인이 필요할 때만 로컬 `.env`에 키를 넣고, 소량의 단일 요청으로
별도 통합 테스트를 실행한다. 대량 임베딩 인덱싱은 자동으로 실행하지 않는다.

## 생성 조회: 실제 청구 비용과 제공사 시도 이력

모델 비교가 끝난 뒤 결과 행의 생성 ID로 OpenRouter의 `GET /api/v1/generation`을 조회할 수 있다. 모델을 부르지 않지만 API 키가
필요하다([공식 문서](https://openrouter.ai/docs/api/api-reference/generations/get-generation), 2026-12-16 확인).

```bash
# 조회할 건수만 확인 (외부 호출 없음)
.venv/bin/python scripts/fetch_comparison_generations.py reports/model_comparison/<실행>.jsonl \
  --output reports/model_comparison/<실행>_generations.jsonl
# 실제 조회는 승인 뒤에만. 측정 중에는 실행하지 않는다
.venv/bin/python scripts/fetch_comparison_generations.py reports/model_comparison/<실행>.jsonl \
  --output reports/model_comparison/<실행>_generations.jsonl --execute
```

- `billed_cost_usd`는 OpenRouter가 청구한 비용(`total_cost`)이다. 결과 행의 `estimated_cost_usd`(카탈로그 단가로 계산한 값)와
  섞지 않도록 별도 파일에 둔다.
- `provider_attempts`는 제공사별 시도(이름, 상태 코드, 시간)다. 응답에 없으면 `null`이다.
- 조회에 성공한 ID는 다시 조회하지 않는다. 401·403·429가 오면 멈추며, 같은 명령으로 이어서 실행한다.
- 생성 ID가 없는 행(스키마 버전 2 이하, 응답을 받지 못한 호출)은 조회할 수 없다. 재시도한 행은 마지막 시도의 ID만 있다.
