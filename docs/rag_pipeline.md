# Multi-turn RAG 파이프라인

## 처리 순서

```mermaid
sequenceDiagram
    participant N as Node.js
    participant T as TutorService
    participant M as HistoryManager
    participant Q as QueryRewriter
    participant R as Retriever
    participant V as pgvector + PostgreSQL FTS
    participant G as AnswerGenerator
    participant C as CitationValidator

    N->>T: question + conversationId + history/summary
    T->>M: from_external(history, summary, bounds)
    M-->>T: bounded ConversationHistory
    T->>Q: rewrite(question, history)
    Q-->>T: standalone query
    T->>R: retrieve(query, concept/stage/scope)
    R->>V: exact term and/or vector retrieval
    V-->>R: RetrievedDocument list
    R-->>T: merged, deduplicated documents
    T->>G: generate(question, context)
    G-->>T: answer with citation markers
    T->>C: validate_and_build(answer, documents)
    C-->>T: grounding + citations
    T-->>N: answer, sources, usage, groundingStatus
```

## 1. 입력과 대화 기억

내부 요청은 `InternalTutorRequest`로 검증됩니다. `conversationId`, `userId`, `requestId`는 Node.js가 생성한 UUID이고, `history`는 sequence가 증가하는 `USER`/`ASSISTANT` 항목입니다. summary가 있으면 `summaryUntilSeq`와 함께 전달해야 합니다.

`HistoryManager.from_external()`은 다음을 적용합니다.

- summary 이전 sequence를 제외해 같은 내용을 중복 전송하지 않음
- 최대 message 수와 추정 token 수로 context를 제한
- summary를 별도 `summary` message로 앞에 추가
- 현재 요청을 저장하지 않음

레거시 `/api/tutor/chat`에서는 `InMemoryConversationRepository`를 통해 생성한 conversation에 생성 성공 후 user/assistant turn을 함께 저장합니다. 내부 Node.js 경로에서는 이 저장을 수행하지 않습니다.

## 2. Query rewriting

`app/rag/retrieval/query_rewriter.py`의 `QueryRewriter`는 모든 질문을 무조건 바꾸지 않습니다. 이전 대화가 있고 다음 중 하나일 때만 rewrite를 시도하며, 이유는 trace의 `reason`에 남습니다.

- `context_dependent_follow_up`: `그게`, `그럼`, `어떤 영향` 같은 후속 질문 marker
- `re_explanation_request`: "더 쉽게", "다시 설명", "예시", "모르겠어요" 같은 재설명 요청
- `answer_to_check_question`: 직전 튜터 말이 확인 질문으로 끝남(`[출처: …]` 표기를 떼고 판단)

뒤의 두 경우는 현재 입력에 최근 대화에 없는 단어(새 주제어)가 있으면 적용하지 않습니다. 조사와 ㄴ/ㄹ/ㅁ/ㅂ 받침을 떼어 비교하고, 요청·맞장구 표현은 주제어로 보지 않습니다. 확인 질문 뒤에 "환율이 뭐야?"처럼 새 주제를 물으면 이전 주제와 섞지 않습니다. 반대로 대화에 없던 동사 활용형이 들어간 답(예: "내려갈 것 같아요")은 보수적으로 원문 그대로 검색합니다.

- LLM이 있으면 독립 질문 prompt(확인 질문에 대한 답·재설명 요청 처리 포함)를 호출. 이 두 경우가 추가되어 재작성 LLM 호출이 걸리는 턴이 늘어납니다
- LLM 호출 실패/timeout이면 deterministic하게 이전 user question의 주제와 현재 질문을 결합
- rewrite가 필요하지 않으면 원문을 그대로 사용

## 3. Ingestion과 indexing

입력은 자동 네트워크 수집이 아니라 검토된 로컬 파일입니다.

1. `rag/ingestion/document_loader.py`가 `.md`/`.txt`를 읽고 공백을 보수적으로 정리합니다.
2. `rag/ingestion/bok_terms_loader.py`가 BOK source JSON과 RAG JSONL의 ID/필드/hash/검토 상태를 비교합니다.
3. `rag/indexing/indexer.py`가 승인 문서만 `IngestDocument`로 정규화합니다.
4. 본문 SHA-256 및 repository hash로 중복 입력을 건너뜁니다.
5. LlamaIndex `SentenceSplitter`로 chunk를 생성하고 안정적인 `document_id:content_hash:index` chunk ID를 부여합니다.
6. `IndexManager`가 `EmbeddingModelFactory`와 `VectorStoreFactory`로 LlamaIndex `VectorStoreIndex`/`PGVectorStore`를 구성합니다.
7. vector insert 성공 뒤 `RAGDocumentRepository`가 문서/청크 메타데이터를 저장합니다.

기존 collection의 embedding provider/model/dimension이 설정과 다르면 `IndexConfigurationError`를 발생시켜 조용한 index 오염을 막습니다.

## 4. Retrieval

`Retriever`는 backend인 `LlamaIndexRetriever`에 다음 정책을 적용합니다.

- 승인 문서만 검색
- concept/stage/concept-code가 있으면 scoped evidence를 우선 검색하고,
  명시적으로 `knowledge_scope=global`인 승인 문서만 Global Knowledge fallback으로 허용
- BOK 용어 catalog가 있으면 exact 결과를 vector 결과와 citation key로 병합
- 설정이 켜져 있으면 기존 PostgreSQL RAG 테이블의 `to_tsvector`/`ts_rank_cd`
  sparse 결과를 dense/exact와 RRF로 병합
- optional lexical reranker는 실험용이며 cross-encoder로 간주하지 않음
- 관련 용어를 설정된 수만큼 추가 검색
- 승인 상태를 최종 재검증하고 `(document_id, chunk_id)` 기준으로 중복을 제거한 뒤
  최종 결과를 top-k로 제한

LlamaIndex adapter는 `PGVectorStore` 검색 결과의 metadata를 `RetrievedDocument`로 변환합니다. PostgreSQL sparse adapter는 동일한 `rag_documents`/`rag_document_chunks`를 조회하며 별도 검색 인프라를 추가하지 않습니다. sparse 오류는 dense 경로로 제한적으로 fallback하고, dense/index 설정 오류는 `RetrievalError`로 감쌉니다.

## 5. Context와 generation

`ContextBuilder`는 현재 질문, rewrite 결과, 제한된 history, 검색 문서, learning concept/stage/concept를 하나의 prompt context로 만듭니다. Backend `verifiedContext`가 `VERIFIED`이고 `title`이 있으면 `[현재 학습 상태]`에 `학습 개념 이름=`을 추가합니다(`shortDefinition`은 넣지 않음). `AnswerGenerator`는 provider LLM을 호출하고 usage/timeout을 기록합니다.

답변 프롬프트 버전은 `TUTOR_PROMPT_VERSION = "tutor-v3.3-definition-consistency"`이며 규칙 본문은 `app/rag/generation/answer_generator.py`의 `TUTOR_PROMPT_RULES`에 있습니다. 규칙 본문이 앞, `질문:`과 `컨텍스트:`가 뒤에 오는 구조입니다. 문구를 바꾸면 버전을 올리고, 버전이 다른 모델 비교 결과는 같은 출력 파일에 섞지 않습니다(결과 저장소는 `(case_id, model_id, mode, 반복 순번)`으로 완료를 판단합니다).

v3가 요구하는 답변 구성은 다음과 같습니다.

- 4~7문장, 평문(마크다운 기호·표 없음), 해요체. 첫 문장에서 바로 답한다.
- 질문 유형별 설명 틀: 뜻은 정의→일상 말 풀이, 차이는 같은 기준으로 나란히 비교, 이유·영향은 원인→전달 경로→결과, 적용은 일상 상황에 학습자료 조건 대입. `교수 전략 참고` 줄이 있으면 그 지침이 우선한다.
- 핵심 문장은 학습자료의 용어와 표현을 살려 쓴다. grounding 검증이 답변 단어와 근거 단어의 일치 비율을 보기 때문이다.
- 첫 문장과 예시의 결론을 같은 정의로 대조한다. 근거 블록에 남은 문서가 기회비용과 포기한 대안을 함께 다루면 하나만 선택할 수 있는 상황에서 포기한 최선의 대안을 기준으로 설명하도록 안내한다(v3.3).
- 성격: 꼼꼼하고 차분한 선배. 아는 것과 모르는 것을 구분하고, 느낌표·이모지·유행어를 쓰지 않는다(v3.1).
- 근거는 발행처와 제목을 본문에서 한 번 이름으로 짚는다("(발행처) 자료의 '(제목)' 항목에는"). 값이 `(없음)`이면 "학습자료에는"이라고만 쓴다. URL·버전·검수·검색방식 같은 관리용 항목은 옮기지 않는다(v3.1).
- 학습자료로 확인되지 않는 부분은 그렇다고 구분해서 말한다. 투자 판단은 대신하지 않고 판단 기준이 되는 개념을 가르친다.
- 출처 줄 바로 앞에 확인 질문 하나(예/아니오 질문 제외), 마지막 줄에 사용한 자료의 인용표기 `[출처: 번호]`를 그대로 옮긴다. 여러 자료는 표기를 하나씩, 한 칸 띄워 적고 번호를 지어내거나 문서ID·청크ID·자료 이름으로 바꾸지 않는다(v3.2). 서버가 번호를 실제 ID로 바꿔 내보낸다.
- 내부 코드와 ID는 답변에 쓰지 않는다(v3.2부터 출처 줄도 예외가 아님).
- 학습자가 확인 질문에 답하면 맞은 부분→어긋난 부분→다음 단계 순으로, "더 쉽게"·"모르겠어요"에는 설명 방식을 바꿔 답한다.

근거 블록(`ContextBuilder._docs_text`)은 문서마다 첫 항목으로 `인용표기=[출처: N]`을 둡니다(v3.2). N은 블록에 실리는 순서대로 1부터입니다. 기존 항목(`문서ID=`, `청크ID=`, 제목, 발행처 등)과 블록 제목, `context_max_tokens`, 섹션 우선순위는 그대로입니다. 인용표기가 본문보다 앞에 있어 컨텍스트가 예산에 맞춰 잘려도 본문이 남은 문서는 인용표기가 온전합니다. `ContextBuilder.build()`는 잘린 뒤 실제로 텍스트에 남은 번호만 `ContextBundle.citation_labels`(번호 → 문서 ID, 청크 ID)에 담습니다. 이 대응은 요청마다 새로 만들고 저장하지 않습니다.

`[이전 대화]`에 싣는 튜터의 이전 답에서는 출처 표기를 뗍니다. 이전 턴의 번호·ID는 이번 요청의 근거와 맞지 않을 수 있기 때문입니다. 학습자 말과 `HistoryManager`·`QueryRewriter`가 쓰는 이력 원본은 바꾸지 않습니다.

계약 테스트는 `tests/test_tutor_prompt_v3.py`에 있습니다. v3 구성의 고정 답변이 `Settings` 기본 `grounding_min_overlap`에서 통과하고, 자료 표현이 없거나 출처 줄이 없는 답변은 보류되는지 확고, 프롬프트가 가리키는 근거 블록 항목(제목, 발행처, 관리용 항목)이 실제 블록에 있는지, 발행처와 제목을 짚은 답변도 같은 임계값에서 통과하는지 확인합니다.

문서가 하나도 없으면 LLM이 추측하지 않고 자료 부족 응답을 반환합니다. 문서가 있어도 citation identity 또는 lexical groundedness 검증에 실패하면 안전한 보류 응답을 반환합니다. `LLM_PROVIDER=offline|none`이면 검색된 첫 문서를 이용하는 테스트용 offline 답변 경로가 사용될 수 있습니다.

각 stage는 `ExecutionHarness`가 bounded timeout/retry와 safe stage event를 기록합니다. 이벤트에는 사용자 질문이나 provider secret을 포함하지 않습니다.

## 6. Citation과 grounding

LLM 답변의 출처 표기(`출처:` 또는 `source:`)를 `app/rag/grounding/citation_markers.py`가 읽습니다. 검증기, 파이프라인의 보류 시 표기 제거, 이전 대화의 표기 제거가 이 정의 하나를 씁니다.

- 번호 표기 `[출처: N]`: N이 이 요청의 근거 블록에 실제로 실린 번호(`ContextBundle.citation_labels`)일 때만 그 근거로 읽음. 대응은 승인 필터를 통과한 이 요청의 검색 결과로만 만듦
- 긴 표기 `[출처: 문서ID/청크ID]`: 검색된 근거의 (문서 ID, 청크 ID)와 글자 그대로 같을 때만 읽음. 대소문자 무시·앞부분 일치·비슷한 ID 찾기는 하지 않음
- 일치한 인용 없이 없는 번호나 ID만 있으면 답 전체를 보류(`sources=[]`)
- 일치한 인용이 1개 이상이면 없는 번호·ID의 인용만 버리고(본문에서 그 표기를 지움) 남은 인용으로 판정. 겹침도 남은 인용의 근거만으로 계산하고 `sources`에는 남은 인용만 실림. 남은 인용 가운데 승인 상태가 아닌 것이 있으면 보류
- 승인 상태가 아닌 청크의 인용은 유효하지 않음
- citation이 실제 답변과 근거 문서의 token overlap 기준을 넘는지 확인. 겹침은 출처 표기를 뗀 본문과 인용한 승인 근거 사이에서 계산
- 통과한 답변은 읽힌 표기를 표준 형태 `[출처: 문서ID/청크ID]`로 바꿔 내보냄. 인용 하나에 표기 하나, 사이는 한 칸, 같은 근거는 처음 한 번만. 표기를 감싼 `**`와 `인용표기=`도 표기의 일부로 바뀌고, 괄호 표기 바로 뒤의 마침표와 그 밖의 본문은 그대로. 읽힌 인용이 없는 표기(예: 자료 이름만 적은 괄호)는 바꾸지 않음. 모델이 고르지 않은 근거를 더하지 않음
- 단어가 충분히 겹쳐도 기회비용을 선택한 대안의 가치나 포기한 대안들의 합으로 단정하는 일부 표현이 인용한 학습자료와 충돌하면 기존 보류 응답을 반환한다. 모델을 추가로 호출하지 않는다. `tests/test_tutor_opportunity_cost.py`는 포기한 두 활동이 각각 7점과 3점인 사례에서 올바른 7점 예시 앞에 모순된 정의가 붙는 경우를 재현한다.
- 이 검사는 특정 표현에 한정된다. 모든 문장의 의미나 예시의 계산 결과를 검증하지 않는다.

최종 응답은 내부 API에서 `groundingStatus`, `sources`, `usage`로 반환됩니다. citation이 유효하지 않으면 `sources=[]`, `grounded=false`가 될 수 있습니다.

읽는 형태와 읽지 않는 형태는 다음과 같습니다(D=문서 ID, C=청크 ID). 표 전체는 `tests/test_citation_markers.py`의 `FORMS`에 있습니다.

| 읽음 | 예 |
|---|---|
| 번호 | `[출처: 1]`, `[출처: 1번]`, `(출처: 1)`, `출처: 1.`, `[출처：1]`, `인용표기=[출처: 1]`, `**[출처: 1]**` |
| 긴 표기 | `[출처: D/C]`, `[source: D/C]`, `(출처: D/C)`, `출처: D/C.`, `[출처: D / C]`, `[출처：D/C]`, `[출처: 문서ID=D/청크ID=C]`, 콜론 뒤 줄바꿈 |
| 한 표기 안 여러 인용 | `[출처: 1, 2]`, `[출처: 1; 2]`, `[출처: 1 2]`, `[출처: D/C, D2/C2]`, `[출처: 1, D2/C2]` |

| 읽지 않음 (보류) | 사유 |
|---|---|
| 출처 표기 없음 | `CITATION_MISSING` |
| `[출처: D]`, `[출처: C]`, `[출처: 문서ID=D; 청크ID=C]`, 자료 이름만, URL만 | `CITATION_UNREADABLE` |
| 근거 블록에 없는 번호(예산 때문에 잘린 근거의 번호 포함), 글자가 하나라도 다른 ID, 지어낸 ID만 있음 | `CITATION_UNKNOWN_ID` (맞는 인용과 섞여 있으면 그것만 버림) |
| 승인 상태가 아닌 청크 | `CITATION_NOT_APPROVED` |

숫자만 있는 토큰(뒤의 `번` 포함)은 번호로, 영문·숫자가 있고 `/` 또는 `:`가 들어간 토큰은 ID처럼 보는 것으로 하고, 일치하지 않으면 없는 ID로 셉니다(근거 블록에 없는 번호는 `citation_unknown_document_count`로 셈). 그래서 `[출처: 한국은행 2026]`처럼 숫자만인 단어가 섞인 이름은 `CITATION_UNKNOWN_ID`가 됩니다(어느 쪽이든 보류). 문서 ID에 `/`나 공백이 있어도(`document_loader`는 상대 경로를 문서 ID로 씀) 글자 그대로 같으면 읽습니다.

### 보류 사유 로그 (`tutor_grounding`)

내부 튜터 요청이 완료되면(`groundingStatus`가 정해지면) `tutor_latency` 다음에 아래 한 줄을 남깁니다. 값은 메시지 안의 JSON이며 응답 스키마에는 나가지 않습니다. 생성 실패·timeout으로 오류 응답이 나간 요청은 `tutor_latency`의 `failure_code`로 봅니다.

```text
tutor_grounding {"event":"tutor_grounding","request_id":"…","grounding_status":"INSUFFICIENT","hold_reason":"CITATION_UNKNOWN_ID",…}
```

| 항목 | 뜻 |
|---|---|
| `request_id`, `grounding_status` | 요청 ID, 응답의 `groundingStatus` |
| `hold_reason` | 아래 사유 코드 하나 |
| `citation_marker_count` | 답변의 출처 표기(`출처:`/`source:`, 전각 콜론 포함) 수 |
| `citation_parsed_count` | 문서ID/청크ID로 읽은 인용 수 |
| `citation_matched_count` | 검색 결과의 (문서 ID, 청크 ID)와 일치한 인용 수 |
| `citation_unknown_document_count` | 문서 ID부터 검색 결과에 없는 인용 수 |
| `citation_unknown_chunk_count` | 문서 ID는 검색 결과에 있는데 청크 ID가 다른 인용 수 |
| `citation_dropped_count` | 일치한 인용이 함께 있어 버린 없는 번호·ID 인용 수 |
| `verified_context` | `verified` / `not_verified` / `absent` |
| `allowed_document_count` | VERIFIED일 때 허용된 문서 ID 수(그 밖에는 0) |
| `evidence_document_count`, `evidence_chunk_count` | 최종 근거의 문서 수, 청크 수 |
| `top_dense_score` | 다른 검색 결과와 합치기 전, 밀집 검색 결과의 가장 높은 유사도. `retrieval_min_score` 이상인 승인 청크만 대상이라 결과가 없으면 `null`. 응답의 `relevanceScore`는 희소 검색과 합치면 순위 점수로 바뀌므로 이 값과 다름 |
| `dense_count`, `sparse_count`, `exact_count` | 합치기 전 밀집·희소·용어 일치 검색의 결과 수. 희소 검색이 실패하면 `sparse_count`는 `null`, 희소 검색을 쓰지 않는 설정이면 0. 관련 용어 추가 검색은 세지 않음 |
| `rewrite_fallback` | 후속 질문 재작성에 LLM 결과를 쓰지 못해 규칙으로 만든 질문을 썼으면 `true`. 재작성이 필요 없었으면 `false` |
| `citations_within_allowed` | VERIFIED 범위가 있을 때 최종 인용 문서가 모두 `sourceDocumentIds` 안이면 `true`(인용 0개도 `true`), 하나라도 밖이면 `false`, 범위가 없으면 `null` |
| `output_truncated` | provider 종료 사유가 길이 제한이었거나 `llm_max_output_tokens * 5` 글자 자르기가 실제로 잘랐으면 `true`, 아니면 `false`, provider가 종료 사유를 주지 않았거나 생성 단계를 건너뛰었으면 `null` |
| `prompt_version`, `model_id` | 답변 프롬프트 버전, 실제 응답한 모델 ID |

`top_dense_score`부터 `rewrite_fallback`까지 다섯 항목은 검색이 막혔거나(`RETRIEVAL_BLOCKED`) 실행되지 않은 요청이면 모두 `null`입니다. 검색 뒤 개념 범위나 허용 문서로 한 번 더 거르므로, 건수가 있어도 `NO_EVIDENCE`일 수 있습니다. 이 값들은 기록만 하며 판정에는 쓰지 않습니다.

`hold_reason`은 처음 해당하는 하나입니다.

| 값 | 뜻 |
|---|---|
| `RETRIEVAL_BLOCKED` | `verifiedContext`가 VERIFIED가 아니거나 `sourceDocumentIds`가 비어 검색하지 않음 |
| `NO_EVIDENCE` | 검색했지만 승인 근거가 0건 |
| `CITATION_MISSING` | 답변에 출처 표기가 없음 |
| `CITATION_UNREADABLE` | 표기는 있는데 문서ID/청크ID로 읽힌 것이 없음 |
| `CITATION_UNKNOWN_ID` | 읽은 번호·ID가 모두 검색 결과에 없음(일치한 인용이 함께 있으면 없는 것만 버리고 계속 판정) |
| `CITATION_NOT_APPROVED` | 인용한 청크의 `review_status`가 승인 값이 아님 |
| `OVERLAP_INSUFFICIENT` | ID는 맞지만 답변과 인용 근거의 겹침이 `grounding_min_overlap`에 못 미침 |
| `OPPORTUNITY_COST_CONFLICT` | 기회비용의 비교 대상 또는 합산에 관한 단정이 승인된 인용 근거와 충돌함 |
| `NONE` | 통과(GROUNDED) |

질문, 답변, 대화 이력, 모델이 답변에 쓴 ID 문자열은 남기지 않습니다. `scripts/summarize_tutor_latency.py`는 `event=tutor_latency`인 줄만 읽으므로 이 줄이 섞여도 결과가 같습니다.

## 7. 문제 생성 워크플로우

`app/question_generation/service.py`가 승인 근거만으로 QG를 호출하고, 코드
검증 후 별도 QV 호출을 수행한다. `jobs.py`는 `requestId` 멱등성과 실행 상태를
관리하며, 모든 문항이 QG·QV를 통과한 경우에만 `PENDING_REVIEW` 결과를
노출한다. `generator.py`의 `prepare_question_generation()`은 blueprint와
근거를 사전 점검하는 호환 헬퍼로 남아 있다.

- 근거가 없으면 `FAILED/INSUFFICIENT_EVIDENCE`
- QV가 `REVISE`하면 최초 생성 이후 설정된 횟수만큼만 QG 수정 후 재검증
- `REJECT`, 코드 검증 실패, 수량 불일치, 중복은 문항을 공개하지 않음
- 채점·보상·최종 게시 상태는 Node.js/검수 시스템 책임

### 단계별 시간 로그 (`question_latency`)

문제 생성 한 번이 끝날 때마다 성공, 실패, 중단과 상관없이 아래 한 줄을 남깁니다. 값은 메시지 안의 JSON이며 응답 스키마에는 나가지 않습니다.

```text
question_latency {"event":"question_latency","request_id":"…","status":"completed","end_to_end_ms":…,"qg_ms":…,"qv_rounds_ms":[[…,…],[…]],…}
```

| 항목 | 뜻 |
|---|---|
| `request_id` | 작업 API의 `requestId`. 직접 호출 API에는 요청 ID가 없어 `null` |
| `status`, `failure_code` | `completed` 또는 `failed`, 실패 코드. 중단되면 예외 이름(예: `CancelledError`) |
| `end_to_end_ms` | 근거 조회부터 결과가 정해질 때까지. 작업 등록과 저장 시간은 들어가지 않음 |
| `evidence_lookup_ms`, `existing_lookup_ms` | 승인 근거 조회, 기존 문항 조회 |
| `qg_ms` | 최초 문항 생성 LLM 호출과 응답 해석 |
| `code_validation_ms` | 코드 검증. 수정한 문항의 재검증도 더함 |
| `qv_ms`, `revision_ms` | 내용 검증(QV) LLM 호출과 수정 LLM 호출의 합계 |
| `qv_rounds_ms`, `revision_rounds_ms` | 회차별 호출 시간 목록. `[[1회차 문항별], [2회차 문항별]]` |
| `stage_statuses` | 단계별 마지막 상태 |
| `question_count`, `model_id`, `prompt_versions` | 요청한 문항 수, 설정된 모델 ID, QG·QV 프롬프트 버전 |

실행되지 않은 단계는 0이 아니라 항목이 없습니다. 상태 값은 다음과 같습니다.

| 상태 | 뜻 |
|---|---|
| `ok` | 정상 |
| `timeout`, `error` | LLM 요청이나 조회의 시간 초과, 그 밖의 실패 |
| `invalid_response` | 응답이 JSON이나 정해진 형식이 아님 |
| `cancelled` | 실행이 중단됨 |
| `insufficient` | 승인 근거가 0건 (`evidence_lookup_ms`) |
| `declined` | 모델이 스스로 오류 코드를 돌려줌 (`qg_ms`) |
| `rejected` | 코드 검증 실패 (`code_validation_ms`), QV의 `REJECT` (`qv_ms`) |
| `answer_mismatch`, `revision_limit` | QV가 푼 답이 다름, 수정 횟수를 다 씀 (`qv_ms`) |

문항, 정답, 해설, 근거, 주제, 검증 의견, 오류 설명은 남기지 않습니다.

```bash
# 외부 호출 없음. 복사해 온 staging 로그를 읽는다
.venv/bin/python scripts/summarize_question_latency.py question.log --label <로그 출처> [--min-samples N]
```

집계는 모델, 프롬프트 버전, 요청한 문항 수가 같은 실행끼리 묶습니다. 전체 시간은 성공과 실패를 나누고, QV와 수정은 회차별로 호출 하나의 시간 분포도 냅니다. p99는 표본이 100건 이상일 때만 냅니다(튜터 집계 `scripts/summarize_tutor_latency.py`도 같음).
