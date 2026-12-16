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
