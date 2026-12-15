# Internal Tutor API Contract

## Endpoint and authentication

`POST /internal/v1/tutor/answer`

React Native나 일반 외부 클라이언트가 직접 호출하지 않는다. Node.js Backend가
`X-Internal-API-Key: ${INTERNAL_API_TOKEN}` 또는 `Authorization: Bearer
${INTERNAL_API_TOKEN}` 헤더를 사용한다. 토큰이 비어 있거나 일치하지 않으면 `401`이다.
`INTERNAL_API_TOKEN`은 운영 환경에서 반드시 주입한다.

## Request

`requestId`, `conversationId`, `userId`는 UUID 문자열이다. 학습 문맥 ID는 백엔드의
기존 식별자 형식을 보존하는 문자열이다. `conversationId`는 새 대화라도 Node.js가
먼저 생성해서 전달해야 한다. FastAPI는 ID를 생성하지 않는다.

```json
{
  "requestId": "aafb8e7b-1e15-428e-8a7d-e746c4aa9c04",
  "conversationId": "60fa8bac-b124-49bc-b8e0-393b611bc34b",
  "userId": "e66e192d-fcae-4575-9c7c-3d2b83f4b5ab",
  "question": "그럼 그게 오르면 대출금리는 어떻게 돼?",
  "modelTier": "BASIC",
  "history": [
    {"sequenceNo": 1, "role": "USER", "content": "기준금리가 뭐야?"},
    {"sequenceNo": 2, "role": "ASSISTANT", "content": "중앙은행의 정책금리야."}
  ],
  "summary": null,
  "summaryUntilSeq": null,
  "context": {
    "entryPoint": "CONCEPT",
    "topicId": null,
    "stageId": null,
    "conceptId": null,
    "conceptCode": null,
    "questionId": null,
    "attemptId": null
  },
  "knowledgeScope": {"conceptCodes": []},
  "personalizedContext": null,
  "verifiedContext": null
}
```

`history`는 sequence가 오름차순이어야 하며 최대 50개다. `summary`를 보내면
`summaryUntilSeq`도 함께 보내야 한다. 요약 이전의 메시지는 중복 컨텍스트로 보내지
않고, 토큰 예산 내에서 최근 메시지만 사용한다.

`personalizedContext`는 선택적 AI 확장 필드다. 현재 AI 서버는 다음 구조를 검증한다.

```json
{
  "learnerProfile": {
    "conceptCode": "ECON_RATE",
    "accuracyRate": 0.7,
    "recentIncorrectCount": 2,
    "estimatedMastery": 0.55,
    "weaknessScore": 0.45,
    "lastStudiedAt": "2026-11-17T09:00:00Z",
    "currentStageId": "stage-1"
  },
  "misconceptionHypotheses": [],
  "diagnosisEvidence": [],
  "recentAssessments": [],
  "teachingStrategy": null,
  "conceptGraphContext": {
    "currentConceptCode": "ECON_RATE",
    "prerequisiteConcepts": [
      {
        "conceptCode": "ECON_MONEY",
        "relationshipType": "PREREQUISITE",
        "relationReviewStatus": "approved",
        "depth": 1
      }
    ],
    "relatedConcepts": [],
    "learnerConceptMastery": {"ECON_MONEY": 0.8}
  }
}
```

이 확장은 기존 요청을 깨뜨리지 않도록 선택 사항이며, 누락되면 기존 Multi-turn
RAG 흐름을 사용한다. `accuracyRate`, 숙련도, `weaknessScore`는 Backend가 사용자
소유 학습 기록에서 0~1로 계산한다. AI 서버는 이를 저장하거나 점수·숙련도를
확정하지 않는다. 개념 관계는 `relationReviewStatus`가 승인 상태로 명시된
경우만 Context에 포함한다.

`verifiedContext`는 Backend가 검수·라이선스·선수 관계를 확인한 결과다. 상태가
`VERIFIED`이면 `sourceDocumentIds`에 포함된 문서만 검색하고, 그 외 상태이면
AI는 생성하지 않고 근거 부족 응답을 반환한다. AI 서버는 이 상태를 승인으로
승격하지 않는다. `VERIFIED`일 때 `title`은 답변 Context의 `[현재 학습 상태]`에
`학습 개념 이름=`으로만 실린다. `shortDefinition`은 인용할 수 있는 근거가 아니므로
답변 Context에 넣지 않는다.

`eligibleQuestionCandidates`는 Backend가 DB와 사용자 응시 상태를 검증한 선택적
후보 목록이다. 최대 10개이며 각 항목은 `questionId`, `conceptCode`, `stageId`,
`attemptId`를 가진다. AI 서버는 이 목록 밖의 문항 ID를 선택하지 않는다. 현재
지원되는 후보는 진행 중인 일반 Stage의 현재 문항이며, 독립 문항 풀이 API가
없으므로 응시하지 않은 문항은 후보로 전달하지 않는다.

```json
"eligibleQuestionCandidates": [
  {
    "questionId": "question-uuid",
    "conceptCode": "ECON_RATE",
    "stageId": "stage-uuid",
    "attemptId": "attempt-uuid"
  }
]
```

Backend는 `GET /api/v1/tutor/personalization`에서 현재 취약도, 미확정 오개념
가설, 교수 전략, 승인된 재평가 문항 후보를 반환한다. 기존 복습 답안 API가
재평가 결과를 저장하며, 다음 Tutor 요청에서 Context를 다시 계산한다.

## Response (`200`)

```json
{
  "requestId": "aafb8e7b-1e15-428e-8a7d-e746c4aa9c04",
  "answer": "기준금리가 오르면 ...",
  "rewrittenQuery": "기준금리가 상승할 때 대출금리에 미치는 영향",
  "groundingStatus": "GROUNDED",
  "historyFromSeq": 1,
  "sources": [
    {
      "documentId": "bok800-154",
      "documentVersion": "2026",
      "chunkId": "bok800-154:abc123:0",
      "paragraphIds": null,
      "titleSnapshot": "기준금리",
      "conceptCode": null,
      "rank": 1,
      "relevanceScore": 1.0
    }
  ],
  "usage": {
    "modelId": "gpt-4o-mini",
    "embeddingModelId": "text-embedding-3-small",
    "inputTokens": 320,
    "outputTokens": 84,
    "latencyMs": 620,
    "cacheHit": false,
    "retrievalStrategy": "HYBRID_EXACT_VECTOR",
    "estimatedCost": null,
    "currency": null
  },
  "tutoringMeta": {
    "schemaVersion": "1.0",
    "conceptCode": "ECON_RATE",
    "diagnosis": {
      "misconceptionType": "UNCERTAIN",
      "confidence": 0.0,
      "evidenceQuestionIds": [],
      "needsFollowup": true,
      "reasoningSummary": "확정할 수 있는 근거가 부족해 추가 확인이 필요합니다."
    },
    "strategy": {
      "strategyId": "DIAGNOSTIC_CHECK_V1",
      "strategyVersion": "1.0"
    }
  },
  "proposedAction": {
    "type": "SOLVE_QUESTION",
    "conceptCode": "ECON_RATE",
    "questionId": "question-uuid",
    "stageId": "stage-uuid",
    "attemptId": "attempt-uuid",
    "reason": "Backend가 현재 응시 가능한 문항으로 검증한 후보입니다.",
    "priority": "LOW"
  }
}
```

`tutoringMeta`와 `proposedAction`은 선택 필드다. 오개념은 확정 판정이 아니라
가설이며, 관찰 2회 미만 또는 question-level 근거가 없으면 `UNCERTAIN`으로
반환한다. `evidenceQuestionIds`는 Backend가 전달한 실제 근거 ID만 포함한다.
행동 조합은 다음과 같다: `SOLVE_QUESTION`은 후보의 문항·Stage·attempt ID가
필요하고, `START_STAGE`는 Stage ID만, `REVIEW_CONCEPT`는 개념 코드만,
`CONTINUE_LEARNING`은 Stage 또는 attempt ID를 요구한다. `NONE`은 식별자를
포함하지 않는다.

`groundingStatus`는 `GROUNDED` 또는 `INSUFFICIENT`다. `relevanceScore`는 검색
어댑터가 0~1 유사도 점수로 제공한 경우만 반환하며, 거리값이나 범위를 모르는 값은
`null`이다. provider가 usage를 반환하지 않은 테스트/로컬 실행에서는 토큰과 모델 ID가
`null`일 수 있다. 가격표가 설정되지 않았으므로 비용은 기본적으로 `null`이다.

## Errors

| HTTP | 상황 |
| --- | --- |
| 401 | 내부 토큰 누락/불일치 |
| 422 | UUID, Enum, History sequence, 필수 필드 검증 실패 |
| 503 | LLM 설정, pgvector 검색, 생성 실패 |
| 504 | 내부 요청 또는 LLM timeout |

필드별 길이·UUID·상태값 규칙, 출처 검수상태(`reviewStatus`/`licenseReviewStatus`)
적용 기준, Backend 오류 매핑과 버전 정책은 [contract.md](contract.md)(v1.0)가 기준이다.

오류 응답에는 사용자 질문이나 내부 토큰을 포함하지 않는다. `requestId`는 유효한
요청 DTO까지 파싱된 경우에만 애플리케이션 로그의 추적 키로 사용한다.

## curl smoke test

```bash
curl -X POST http://localhost:8000/internal/v1/tutor/answer \
  -H 'Content-Type: application/json' \
  -H "X-Internal-API-Key: ${INTERNAL_API_TOKEN}" \
  -d '{
    "requestId":"aafb8e7b-1e15-428e-8a7d-e746c4aa9c04",
    "conversationId":"60fa8bac-b124-49bc-b8e0-393b611bc34b",
    "userId":"e66e192d-fcae-4575-9c7c-3d2b83f4b5ab",
    "question":"기준금리가 뭐야?",
    "modelTier":"BASIC",
    "history":[],
    "context":null,
    "knowledgeScope":{"conceptCodes":[]}
  }'
```

실제 LLM/DB 없는 테스트에서는 `get_tutor_service`를 Fake pipeline으로 override한다.
운영 설정에서 LLM 키가 없을 때 내부 API가 오프라인 답변을 성공 응답으로 위장하지
않고 `503`을 반환하는지 확인한다.

## Compatibility

검수본과 본문 전체가 일치하고 모델이 문장별 번호를 인용하면 `sources[].paragraphIds`에
해당 문서 버전의 문장 ID를 보낸다. 예를 들어 세 번째와 네 번째 문장은
`["p3", "p4"]`이다. 위치를 특정할 수 없으면 `null`을 반환한다.
기존 문서·청크 키와 출처 표기는 유지한다. 본문과 청크를 추가로 보내지 않는다.

기존 `POST /api/tutor/chat`은 삭제하지 않았다. 이 endpoint의 snake_case DTO와
프로세스 내 History는 기존 클라이언트/테스트 호환용이며, Node.js ERD 저장 경로에는
사용하지 않는다.
