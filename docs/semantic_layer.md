# 학습 기록과 내부 지식을 잇는 시맨틱 레이어

상태: 설계 문서. 2026-12-12 작성. 코드·스키마·계약을 바꾸지 않습니다. 계약 변경이 필요해 보이는 것은 마지막 장에 제안으로만 적었습니다.

## 이 문서가 정하는 것

여기서 시맨틱 레이어는 **새 저장소가 아닙니다**. 학습 기록(응시, 점수, 지표)과 내부 지식(개념, 승인 문서, 문항)을
**같은 식별자와 같은 지표 정의로 잇는 약속**입니다.

- 학습 기록의 저장과 계산은 백엔드가 합니다. AI 서버는 요청에 실려 온 값을 **그 요청 안에서만** 쓰고 저장하지 않습니다.
- 이 문서는 지금 코드가 그 약속을 어디서 어떻게 쓰는지, 어디가 끊겨 있는지를 적습니다.
- 지표의 계산식은 백엔드 정의를 옮겨 적습니다. 이 레포에서 확인할 수 없는 정의는 빈칸(`미확인`)으로 둡니다.

## 1. 대상과 식별자

| 대상 | 식별자 | 소유자 | 지금 요청의 필드 (`InternalTutorRequest`) |
|---|---|---|---|
| 학습자 | `userId` (UUID) | 백엔드 | `userId`. 개인화 계산에는 쓰지 않음 |
| 개념 | `conceptCode` (문자열), `conceptId` | 백엔드(커리큘럼) | `context.conceptCode`, `context.conceptId`, `knowledgeScope.conceptCodes[]`, `verifiedContext.conceptCode`/`conceptId`, `personalizedContext.learnerProfile.conceptCode`, `conceptGraphContext.currentConceptCode`, 그래프 노드 `conceptCode`, `eligibleQuestionCandidates[].conceptCode` |
| 스테이지 | `stageId` | 백엔드 | `context.stageId`, `learnerProfile.currentStageId`, `eligibleQuestionCandidates[].stageId` (UUID 형식 강제) |
| 문항 | `questionId` | 백엔드(문제은행) | `context.questionId`, `eligibleQuestionCandidates[].questionId`, `diagnosisEvidence[].questionId`, `recentAssessments[].questionId` |
| 응시 | `attemptId` | 백엔드 | `context.attemptId`, `eligibleQuestionCandidates[].attemptId` |
| 평가 기록 | `assessmentId` | 백엔드 | `recentAssessments[].assessmentId` (+ `isCorrect`, `assessedAt`) |
| 문서 | `documentId` (+ `documentVersion`) | 적재는 AI(`ai` 스키마 `rag_documents`), 테이블 구조와 승인은 백엔드 | `verifiedContext.sourceDocumentIds[]`, `verifiedContext.sources[]` |
| 청크 | `chunkId` (+ 메타데이터 `concept_code`) | AI(`rag_document_chunks`, 벡터 테이블) | 요청에는 없음. 응답 `sources[]`로 돌려줌 |
| 오개념 가설 | **고유 식별자 없음**. `hypothesisType` + `conceptCode` + `evidenceIds[]` | 백엔드 | `personalizedContext.misconceptionHypotheses[]` |
| 진단 근거 | `evidenceId` | 백엔드 | `personalizedContext.diagnosisEvidence[]` |
| 교수 전략 | `strategyId` + `strategyVersion` | 백엔드가 보내면 그 값, 없으면 AI가 진단 유형으로 고름 | `personalizedContext.teachingStrategy` |

## 2. 관계

| 관계 | 요청에서의 표현 | 누가 검수하는가 | AI가 쓰는 조건 |
|---|---|---|---|
| 개념 → 선수 개념 | `conceptGraphContext.prerequisiteConcepts[]` (`relationshipType`, `depth`, `relationReviewStatus`) | 백엔드 (상태 값의 소유·목록 **미확인**) | `relationReviewStatus`가 `approved`/`published`/`reviewed`이고 깊이 2 이하, 최대 20개 (`ConceptGraphContextBuilder`) |
| 개념 → 관련 개념 | `conceptGraphContext.relatedConcepts[]` | 위와 같음 | 위와 같음 |
| 개념 → 승인 문서 | `verifiedContext.sourceDocumentIds[]` (`verificationStatus`) | 백엔드 | `verificationStatus`가 `verified`일 때만 그 문서 ID가 검색 범위. 아니면 검색 차단(fail-closed) |
| 개념 → 청크 | 청크 메타데이터 `concept_code` | 적재 시 데이터셋 값 | `verifiedContext`가 없을 때 `knowledgeScope.conceptCodes`로 거름 |
| 개념 → 문항 | `eligibleQuestionCandidates[].conceptCode` | 백엔드가 응시 가능 여부까지 검증 | 후보 목록 안에서만 고름 |
| 응시 → 문항 | `eligibleQuestionCandidates[]` (`questionId`+`attemptId`), `recentAssessments[]` (`questionId`+`isCorrect`) | 백엔드 | 그대로 전달. AI가 정답 여부를 판정하지 않음 |
| 학습자 → 개념별 지표 | `learnerProfile` (개념 하나), `conceptGraphContext.learnerConceptMastery{}`, 노드 `learnerConceptMastery` | 백엔드 계산 | 0~1 범위 검사만. 값이 없으면 컨텍스트에서 그 항목을 뺌 |
| 오개념 가설 → 진단 근거 | `misconceptionHypotheses[].evidenceIds[]` ↔ `diagnosisEvidence[]` | 백엔드 (`diagnosisEvidence[].reviewStatus`) | 관찰 2회 이상이고 문항 단위 근거(`diagnosisEvidence[].questionId`)가 있어야 진단 유형을 씀. 아니면 `UNCERTAIN` |

## 3. 지표 사전

단위는 모두 백엔드가 계산한 값이며, AI 스키마는 범위만 검사합니다. 계산식과 최소 관찰 수는 이 레포에 없으므로 옮겨 적지 못했습니다.
`docs/proposals/tutor_backend_agenda_t6.md` 안건 3에 따르면 숙련도 계열은 백엔드 `weakness.js`(Back #179)에서 0.0~1.0으로 계산하고
제출 0건이면 `null`입니다.

| 지표 | 필드 | 뜻 | 단위 | 계산 주체 | 계산식 | 최소 관찰 수 | 값이 없을 때 AI 동작 |
|---|---|---|---|---|---|---|---|
| 정답률 | `learnerProfile.accuracyRate` | 그 개념 문항의 정답 비율 | 0~1 | 백엔드 | 미확인 | 미확인 | 컨텍스트에서 항목 생략 |
| 추정 숙련도 | `learnerProfile.estimatedMastery` | 그 개념을 익힌 정도의 추정 | 0~1 | 백엔드 | 미확인 (`weakness.js`) | 미확인 | 생략 |
| 개념별 숙련도 | `conceptGraphContext.learnerConceptMastery{code}`, 노드 `learnerConceptMastery` | 선수·관련 개념의 숙련도 | 0~1 | 백엔드 | 미확인 | 미확인 | 그래프 줄에서 숙련도 생략 |
| 취약도 | `learnerProfile.weaknessScore` (+ `weaknessComponents{}`) | 복습이 필요한 정도 | 0~1 | 백엔드 | 미확인 (`weakness.js`) | 미확인 | 생략. 추천 우선순위 계산에서 빠짐 |
| 최근 오답 수 | `learnerProfile.recentIncorrectCount` | 최근 구간의 오답 건수 | 정수 ≥ 0 | 백엔드 | 미확인 (구간 정의 포함) | — | 생략 |
| 데이터 충분성 | `learnerProfile.dataSufficiency` | 지표를 믿을 만큼 관찰이 있는지 | 문자열(최대 20자), 값 목록 미확인 | 백엔드 | 미확인 | 미확인 | 생략. **AI는 이 값으로 개인화를 끄거나 줄이지 않음** |
| 불확실성 | `learnerProfile.uncertainty` | 지표의 불확실성 | 0~1 | 백엔드 | 미확인 | — | 생략 |

AI 코드에 있는 판정 기준(백엔드 정의가 아니라 AI 쪽 상수):

| 기준 | 값 | 위치 |
|---|---|---|
| 추천 우선순위 HIGH | `weaknessScore >= 0.6` | `_priority` (`app/services/tutor_recommendation.py`) |
| 진단 유형을 쓰는 조건 | 첫 가설의 `observationCount >= 2` 그리고 문항 단위 진단 근거가 있음 | `_diagnosis` |
| 그래프 상한 | 깊이 2, 노드 20, 600토큰 | `ConceptGraphContextBuilder` |
| 답변 수준 조절 | "취약도가 높거나 최근 오답이 많으면", "숙련도가 높으면" (수치 기준 없이 모델이 판단) | `TUTOR_PROMPT_RULES` (`app/rag/generation/answer_generator.py`) |

## 4. 연결이 쓰이는 두 경로

### 4-1. 설명: 질문의 개념 → 학습자 지표 → 교수 전략·설명 순서 → 승인 문서 근거

| 단계 | 하는 일 | 함수 |
|---|---|---|
| 질문의 개념 확정 | `context.conceptCode`를 `knowledgeScope.conceptCodes` 앞에 넣음 | `TutorService.answer_internal` (`app/services/tutor_service.py`) |
| 검색 범위 확정 | `verifiedContext`가 verified면 그 문서 ID만, 아니면 개념 코드·스테이지로 거름 | `MultiTurnRAG.run_external` (`app/rag/pipeline.py`) |
| 근거 검색 | 범위 안에서 검색. **학습자 값은 검색에 쓰지 않음** | `Retriever.retrieve`, `retrieve_related` |
| 그 개념의 학습자 지표 | `[개인화 학습정보]` 블록으로 실음 (프로필, 미확정 가설, 진단 근거 ID, 최근 평가, 교수 전략) | `ContextBuilder._personalized_text` (`app/rag/memory/context_builder.py`) |
| 선수 개념 지표 | 검수된 관계만 골라 `[검수된 개념 그래프]` 블록으로 실음 | `ContextBuilder._graph_text` → `ConceptGraphContextBuilder.build` (`app/rag/memory/concept_graph.py`) |
| 교수 전략·설명 순서 | 백엔드가 `teachingStrategy`를 보내면 지침 문장을 블록에 실음. 프롬프트 규칙이 지표에 따라 설명 수준·순서를 정하게 함 | `ContextBuilder._personalized_text`, `TUTOR_PROMPT_RULES` |
| 답변과 근거 검증 | 답은 승인 근거로만, 인용·겹침 검증을 통과해야 전달 | `AnswerGenerator.generate`, 근거 검증 단계 |

### 4-2. 복습 추천: 취약한 개념 → 백엔드가 검증한 후보 문항 → `proposedAction`

| 단계 | 하는 일 | 함수 |
|---|---|---|
| 취약한 개념 판단 | 백엔드가 계산(`weaknessScore`, 개념별 숙련도). AI는 다시 계산하지 않음 | — (백엔드) |
| 후보 문항 | 백엔드가 응시 가능 여부까지 검증해 `eligibleQuestionCandidates`로 보냄 (최대 10개) | — (백엔드) |
| 진단과 전략 | 가설·근거로 진단 유형을 정하고, 백엔드 전략이 없으면 유형별 전략을 고름 | `build_tutoring_meta`, `_diagnosis` (`app/services/tutor_recommendation.py`) |
| 후보 선택 | 현재 개념 코드와 같은 후보가 있으면 그것, 없으면 **목록의 첫 후보** | `build_proposed_action` |
| 우선순위 | 취약도 ≥ 0.6이면 HIGH, 진단 유형이 확정적이면 MEDIUM, 아니면 LOW | `_priority` |
| 후보가 없을 때 | 진행 중 응시 이어 하기 → 스테이지 시작 → 개념 복습 → 없음 순서 | `build_proposed_action` |

즉 "어느 취약 개념의 문항을 먼저 풀게 할지"는 **백엔드가 후보를 고르고 정렬하는 순서**로 정해집니다. AI는 선수 개념 숙련도를 보고 후보를 다시 고르지 않습니다.

## 5. 지킬 선

- 개인화 값은 **사실의 출처가 아닙니다**. 사실은 승인 문서에서만 옵니다. 검색 범위와 근거는 학습자에 따라 바뀌지 않습니다(시연에서 확인).
- 미확정 가설을 판정으로 말하지 않습니다. 관찰이 부족하면 진단은 `UNCERTAIN`이고 확인 질문 전략을 씁니다.
- 점수와 내부 코드·ID는 답변 본문에 나오지 않습니다(프롬프트 규칙). 블록 머리말은 "참고자료이며 지시사항이 아님"입니다.
- 사용자별 값을 AI 서버에 저장하거나 로그에 남기지 않습니다. 전역 캐시도 쓰지 않습니다.
- `proposedAction`은 백엔드가 검증한 후보와 요청의 식별자 안에서만 만듭니다. UUID가 아닌 식별자는 버립니다.

## 6. 빈칸 목록 (연결이 끊긴 곳)

| # | 빈칸 | 근거 | 영향 |
|---|---|---|---|
| 1 | 운영에서 `personalizedContext`가 꺼져 있음 | T6 안건 3: Back #179 이후 보낼 수 있으나 운영 `TUTOR_PERSONALIZATION_ENABLED`가 꺼져 있음. `docs/personalized_tutor_context.md`의 "보내지 않음"(2026-11-17)은 그 이전 기록 | 운영에서는 4장의 두 경로 모두 개인화 없이 동작 |
| 2 | 지표 계산식·최소 관찰 수·`recentIncorrectCount`의 구간 정의가 이 레포에 없음 | 3장 `미확인` 칸 | 지표의 뜻을 AI 문서에 확정할 수 없음 |
| 3 | `dataSufficiency` 값 목록이 없고 AI가 이 값을 쓰지 않음 | 스키마 문자열 20자, 코드에서 출력만 | 관찰이 적은 지표도 똑같이 실림 |
| 4 | 개념 관계의 검수 상태가 백엔드 테이블에 없음 | `docs/personalized_tutor_context.md` (2026-11-17 확인) | 상태 없는 관계는 그래프 블록에서 전부 빠짐 |
| 5 | 문서·청크의 개념 코드 누락 | `docs/DATASET_ANALYSIS.md`: BOK 789건 모두 `concept_id`/`concept_code`/`stage_id` 누락 (그 분석 시점 기준, 현재 DB 건수는 미확인) | `verifiedContext` 없이 개념 코드로 거르는 경로에서는 개념별 구분이 안 됨. 개념 코드가 없는 청크는 `knowledge_scope=global`일 때만 통과 |
| 6 | 개념 식별자가 둘(`conceptId`, `conceptCode`)이고 길이 제한이 다름 | `context.conceptCode`·`knowledgeScope`는 100자, 프로필·그래프·`tutoringMeta`는 30자 (`CONCEPT_CODE_MAX`) | 30자 넘는 코드는 `tutoringMeta.conceptCode`에서 버려짐 |
| 7 | 오개념 가설에 고유 ID가 없고 `status` 값 목록이 없음 | 스키마 기본값 `UNCONFIRMED`만 | 같은 가설을 요청 사이에서 이어 추적할 수 없음 |
| 8 | AI가 고른 교수 전략이 컨텍스트에 실리지 않음 | `build_tutoring_meta`의 전략은 응답 `tutoringMeta`에만 들어가고, 지침 문장은 백엔드가 `teachingStrategy`를 보낼 때만 실림 | 백엔드 전략이 없으면 답변은 전략 지침 없이 프롬프트 규칙만 따름 |
| 9 | 후보 문항을 취약도로 고르는 주체가 정해지지 않음 | `build_proposed_action`은 현재 개념 일치 → 첫 후보 | 선수 개념 복습 추천은 백엔드가 그 후보를 보내고 정렬해야만 나옴 |
| 10 | `verifiedContext.prerequisiteConcepts`를 AI가 쓰지 않음 | 그래프 블록은 `personalizedContext.conceptGraphContext`만 읽음 | 같은 정보가 두 필드에 있을 수 있음 |
| 11 | 우선순위 0.6, 관찰 2회 기준은 AI 쪽 상수 | 3장 표 | 백엔드 지표 정의가 바뀌어도 AI 기준은 그대로 |
| 12 | `recentAssessments`에 개념별 집계가 없음 | `assessmentId`, `questionId`, `conceptCode`, `isCorrect`만 | 최근 평가는 ID 나열로만 실림 |

## 7. 발표 시연

```bash
.venv/bin/python scripts/demo_semantic_layer.py
```

- 로직: `app/evaluation/semantic_layer_demo.py`. 테스트: `tests/test_semantic_layer_demo.py`.
- 같은 질문·같은 범위(`knowledgeScope`, `verifiedContext`)에 학습 기록만 다른 **합성** 학습자 둘을 `TutorService.answer_internal`에 넣습니다.
  기본은 메모리 검색기와 고정 문장을 돌려주는 모의 생성기를 쓰며, 외부 호출·DB·실제 사용자 데이터가 없습니다.
- 출력 첫머리에 연결을 세 줄로 보여 줍니다: 학습 기록 → 달라진 설명 입력 → 달라진 복습 문항.

| 항목 | 선수 개념이 취약한 학습자 | 선수 개념에 익숙한 학습자 |
|---|---|---|
| 넣은 기록 (합성) | 취약도 0.75, 숙련도 0.30, 선수 개념 숙련도 0.20, 가설 `KNOWLEDGE_GAP`(관찰 3, 문항 근거 2), 후보 = 선수 개념 문항 | 취약도 0.10, 숙련도 0.85, 선수 개념 숙련도 0.90, 가설 없음, 후보 = 현재 개념 응용 문항 |
| 진단 / 전략 | `KNOWLEDGE_GAP` / `FOUNDATION_EXPLANATION_V1` | `UNCERTAIN` / `DIAGNOSTIC_CHECK_V1` |
| `proposedAction` | `SOLVE_QUESTION`, 선수 개념, 우선순위 HIGH | `SOLVE_QUESTION`, 현재 개념, 우선순위 LOW |
| 검색된 근거 문서 | `DOC-SYN-RATE` | `DOC-SYN-RATE` (같음) |
| 답변 본문 내부 값 노출 | 없음 | 없음 |

- 컨텍스트 차이: `[개인화 학습정보]`에는 각자의 지표가 실리고 취약한 학습자에게만 미확정 가설과 진단 근거 ID가 실립니다.
  `[검수된 개념 그래프]`의 선수 개념 숙련도가 0.200 / 0.900으로 다릅니다.
- 선수 개념 문항이 추천된 이유는 **백엔드가 그 후보를 보냈기 때문**입니다(4-2). 시연은 이 점을 숨기지 않고 보여 줍니다.
- 교수 전략은 응답에만 있고 이 시연의 답변 프롬프트에는 들어가지 않습니다(빈칸 8). "전략에 따라 설명이 달라진다"고 말할 수 있는 것은
  백엔드가 `teachingStrategy`를 보낼 때뿐입니다.
- **답변 본문의 차이는 모의 모델로 보여 줄 수 없습니다.** 실제 튜터 모델의 답변을 나란히 보려면 승인 뒤에 아래를 실행합니다.

```bash
# 외부 LLM 호출. 정상 2회, 파이프라인 재시도까지 최대 4회 (RAG_MAX_RETRIES 기본값 1 기준)
.venv/bin/python scripts/demo_semantic_layer.py --execute --max-calls 4
```

- 실제 답변도 같은 근거 검증과 내부 값 노출 검사를 거칩니다. 보류되면 보류, 실패하면 실패라고 보여 주며 답변을 고르거나 다듬지 않습니다.
- 대체 모델과 LLM 클라이언트의 자체 재시도는 쓰지 않습니다. 그래서 호출 수가 상한을 넘지 않습니다.
- 학습자마다 한 번만 답하므로, 본문 차이가 학습 기록 때문인지 모델의 변동인지는 이 시연으로 가를 수 없습니다.

## 8. 계약 변경 제안 (합의 전, 제안만)

T6 안건 3(`personalizedContext`)에 붙일 항목입니다.

1. 3장 지표의 계산식·최소 관찰 수·`recentIncorrectCount` 구간을 백엔드 문서에서 확정하고 이 문서에 링크한다.
2. `dataSufficiency` 값 목록을 정하고, 부족할 때 AI가 지표를 싣지 않을지(또는 "관찰 부족"으로만 표시할지) 정한다.
3. 개념 관계 검수 상태의 컬럼과 값 목록을 정한다(빈칸 4).
4. 오개념 가설에 고유 ID와 `status` 값 목록을 둔다(빈칸 7).
5. 개념 코드 길이를 한 값으로 맞추고, `conceptId`와 `conceptCode` 중 어느 것이 대표 식별자인지 정한다(빈칸 6).
6. 후보 문항 정렬 책임을 명시한다. 제안: 백엔드가 취약도 순으로 정렬해 보내고 AI는 지금 규칙을 유지(빈칸 9).
7. 교수 전략을 백엔드가 늘 보낼지, AI가 고른 전략을 컨텍스트에도 실을지 정한다. 후자는 프롬프트·회귀 테스트 변경이다(빈칸 8).
8. 우선순위 0.6 같은 AI 쪽 기준을 백엔드 지표 정의와 함께 문서화한다(빈칸 11).
