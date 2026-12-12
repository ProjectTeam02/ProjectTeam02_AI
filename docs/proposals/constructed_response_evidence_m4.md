# 서술형 문항의 출처와 근거 제안서 (M4)

상태: **제안만, 미합의, 구현하지 않음**. 2026-12-12 작성.
서술형은 문항 형식·응답 필드·채점이 바뀌는 계약 변경입니다. 백엔드와 합의하기 전에는 `app/schemas`,
`app/question_generation/prompts.py`, `docs/api_specification.md`, 계약 테스트를 바꾸지 않습니다.
채점과 점수 확정은 백엔드 책임이고, AI 서버는 지금처럼 `PENDING_REVIEW` 초안까지만 만듭니다.

## 왜

4지선다는 정답이 인덱스 하나라 "정답이 맞는가"를 보기 하나로 확인할 수 있습니다. 서술형은 정답이 문장이라,
모범답안과 채점 기준의 요소마다 "이 내용이 승인 원문의 어느 구간에서 왔는지"가 붙어 있지 않으면 검수자도
학습자도 답의 출처를 확인할 수 없습니다.

## 지금 상태 (코드 기준, 2026-12-12)

| 항목 | 현재 | 위치 |
|---|---|---|
| 요청의 문항 형식 필드 | 없음. 요청은 `topic`, `chapterId`, `difficulty`, `questionCount`, `learningObjectives`뿐 | `GenerationRequest` (`app/schemas/question_generation.py`) |
| 문항 형식 | 4지선다로 고정 (`choices` 정확히 4개, `correctAnswerIndex` 0~3) | `GeneratedQuestion` |
| `questionType` | 응답 문항에만 있고 값은 `CONCEPT`/`COMPARISON`/`SCENARIO`/`APPLICATION`. **내용 범주**이지 형식이 아님 | `QuestionType` |
| 출처 | 문항 단위 `sourceIds` 목록. 정답·해설의 어느 문장이 원문의 어느 구간에 기대는지는 기록하지 않음 | `GeneratedQuestion.source_ids` |
| 코드 검증 | `sourceIds`가 입력 근거에 있는지만 확인. 구간 대조 없음 | `validate_question` (`app/question_generation/service.py`) |
| 근거 소스 메타데이터 | `source_id`, `document_id`, `document_version`, `content`, `review_status`, `publisher`, `as_of_date`. **자료 제목 필드 없음** | `EvidenceSource` |
| 결과의 출처 | `evidenceReferences`: `sourceId`, `documentId`, `documentVersion` (내부 식별자뿐) | `EvidenceReference` |

## 1. 서술형 초안의 필드 정의

### 1-1. 필드

| 필드 | 형식 | 필수 | 뜻 |
|---|---|---|---|
| `responseFormat` | `"CONSTRUCTED_RESPONSE"` | 예 | 문항 형식. 4지선다는 `"MULTIPLE_CHOICE"` (아래 5장) |
| `questionType` | 기존 값 그대로 | 예 | 내용 범주. 형식과 섞지 않음 |
| `question` | 문자열 | 예 | 문항 |
| `modelAnswer` | 문자열 | 예 | 모범답안 |
| `modelAnswerEvidence` | 근거 목록 (1개 이상) | 예 | 모범답안 전체가 기대는 원문 구간 |
| `explanation` | 문자열 | 예 | 해설 |
| `rubric` | 채점 요소 목록 (1개 이상) | 예 | 채점 기준 |
| `rubric[].criterionId` | 문자열 (`C1`, `C2`, …) | 예 | 문항 안에서 유일 |
| `rubric[].description` | 문자열 | 예 | 답안에 있어야 할 내용 |
| `rubric[].points` | 정수 ≥ 1 | 예 | 배점. 합계·척도는 백엔드가 정함(아래 물을 것) |
| `rubric[].evidence` | 근거 목록 (1개 이상) | 예 | 이 요소의 근거. **비어 있으면 요소를 만들지 않음** |
| `evidence[].sourceId` | 문자열 | 예 | 입력 근거의 `source_id` |
| `evidence[].quote` | 문자열 | 예 | 원문 구간. 승인 원문에 글자 그대로 있어야 함 |
| `evidence[].start`, `evidence[].end` | 정수 | 아니오 (코드가 채움) | 원문 안의 문자 위치. 모델이 내지 않고 코드 검증이 대조하며 기록 |
| `learningObjective` | 문자열 | 예 | 요청한 학습 목표 중 하나 (기존 규칙) |
| `sourceIds` | 목록 | 예 | 모든 `evidence[].sourceId`의 합집합 (기존 필드와 호환) |

근거를 댈 수 없는 채점 요소는 만들지 않습니다. 요청한 문항 수를 근거 있는 요소로 채울 수 없으면 일부만 내지 않고
기존 실패 형식(`error: "INSUFFICIENT_EVIDENCE"`)으로 끝냅니다.

### 1-2. 예시 JSON (합성 예시, 실제 문항·원문 아님)

```json
{
  "responseFormat": "CONSTRUCTED_RESPONSE",
  "questionType": "CONCEPT",
  "question": "합성 예시 문항: 개념 X가 무엇인지 두 가지 측면에서 설명하시오.",
  "modelAnswer": "합성 예시 모범답안: 개념 X는 A이며, B라는 특징이 있다.",
  "modelAnswerEvidence": [
    {"sourceId": "SRC-EXAMPLE-1", "quote": "개념 X는 A이다."}
  ],
  "explanation": "합성 예시 해설: A와 B를 모두 언급해야 한다.",
  "rubric": [
    {
      "criterionId": "C1",
      "description": "개념 X를 A로 정의한다",
      "points": 2,
      "evidence": [{"sourceId": "SRC-EXAMPLE-1", "quote": "개념 X는 A이다."}]
    },
    {
      "criterionId": "C2",
      "description": "B라는 특징을 언급한다",
      "points": 1,
      "evidence": [{"sourceId": "SRC-EXAMPLE-2", "quote": "X의 특징은 B이다."}]
    }
  ],
  "learningObjective": "개념 X를 설명한다",
  "sourceIds": ["SRC-EXAMPLE-1", "SRC-EXAMPLE-2"]
}
```

## 2. 검증

순서는 지금과 같습니다: QG → 코드 검증 → QV → `PENDING_REVIEW`. 어느 단계에서든 실패하면 기존처럼
`executionStatus=FAILED`와 `failureStep`/`failureCode`를 남기고 문항을 내보내지 않습니다.

### 2-1. 코드 검증 (LLM 없음)

| 검사 | 실패 시 |
|---|---|
| `evidence[].sourceId`가 이번 요청의 승인 근거(`_approved_evidence`를 통과한 것)에 있음 | 문항 거부 |
| `evidence[].quote`가 그 `sourceId`의 원문 `content`에 **글자 그대로** 있음 | 문항 거부 |
| 모든 채점 요소에 근거가 1개 이상 | 문항 거부 |
| `modelAnswerEvidence`가 1개 이상 | 문항 거부 |
| `criterionId` 유일, `points` ≥ 1 | 문항 거부 |
| `sourceIds` = 근거 `sourceId`의 합집합 | 문항 거부 |
| 기존 검사(학습 목표, 중복 문항) | 기존대로 |

"글자 그대로"의 정의는 합의가 필요합니다. 제안은 **공백 접기만 허용**입니다(연속 공백·줄바꿈을 공백 하나로).
같은 정규화를 쓰는 함수가 이미 있습니다(`app/dataset_pipeline/gold_review.py`의 `evidence_matches`. 다만 이 함수는
대소문자도 접으므로 문항 검증에서는 대소문자 접기를 뺀 별도 함수가 맞습니다). 맞춤법 교정, 부분 일치, 의미 유사도
매칭은 하지 않습니다. 일치하면 원문 안의 `start`/`end`를 코드가 기록합니다. 구간 길이에 하한(예: 너무 짧아
어디에나 있는 구간 거부)을 둘지도 정해야 합니다.

### 2-2. QV

QV 입력에 문항, 모범답안, 채점 요소, 각 요소의 근거 구간, 승인 원문을 줍니다. 판정 값(`APPROVE`/`REVISE`/`REJECT`)은
그대로 두고 다음을 확인하게 합니다.

- 모범답안의 주장과 채점 요소의 내용이 각자 붙은 근거 구간으로 **뒷받침되는지** (구간이 원문에 있다는 것은 코드가
  이미 확인했으므로, QV는 "그 구간이 그 주장을 말하는지"를 봄)
- 채점 요소끼리 겹치거나 모순되지 않는지, 요소를 모두 채운 답이 모범답안과 맞는지
- 문항이 요소들로 채점 가능한지(요구하는 내용이 문항에 드러나는지), 학습 목표·난이도에 맞는지

4지선다의 `independentAnswerIndex`에 해당하는 독립 풀이가 서술형에는 없습니다. 대신 QV가 근거만 보고 채점 요소를
따로 뽑은 뒤 생성자의 요소와 비교하는 방식을 선택안으로 둡니다. 출력 필드가 늘어나므로 함께 합의합니다.

### 2-3. 사람 검수

초안은 `PENDING_REVIEW`입니다. 자동 승인하지 않습니다. 검수 화면(백엔드)에는 채점 요소마다 근거 구간을 원문 안에서
강조해 보여 주는 것을 제안합니다(`start`/`end` 사용). 검수 항목: 모범답안이 맞는가, 요소가 빠짐없고 겹치지 않는가,
근거 구간이 그 요소를 뒷받침하는가, 배점이 알맞은가.

## 3. 학습자에게 보이는 출처

내부 ID(`sourceId`, `documentId`) 대신 **발행처와 자료 제목**을 보입니다.

- 지금 `EvidenceSource`에는 `publisher`만 있고 제목이 없습니다. 근거 공급자(`JsonlEvidenceProvider`, 이후 DB 공급자)가
  `title`을 함께 읽어야 합니다. 테이블은 백엔드 소유이므로 어느 컬럼에서 읽을지 합의가 필요합니다.
- 제안: `evidenceReferences[]`에 선택 필드 `publisher`, `title`을 더합니다. 값이 없으면 `null`이고, AI가 만들어 내지
  않습니다. 학습자 화면은 둘 다 있을 때만 "발행처 · 제목"을, 아니면 "학습자료"라고만 표시합니다(튜터 v3.1 출처 규칙과 같은 원칙).
- 근거 구간 원문(`quote`)을 학습자에게 보일지는 저작권·라이선스 상태에 달려 있습니다. 라이선스 검수가 끝난 자료만 보이도록
  백엔드가 거르는 것을 제안합니다.

## 4. 채점 뒤 피드백 문장

선택안입니다. 기본 제안은 **1단계에서는 AI가 피드백 문장을 만들지 않는 것**입니다. 백엔드가 채점 요소별 충족 여부를 보여 주는
것만으로도 "어디서 왔는지"는 전달됩니다.

AI가 피드백을 만든다면:
- 입력: 문항, 채점 요소, 근거 구간, 백엔드가 정한 요소별 충족 여부, 학습자 답안
- 출력 문장도 근거 인용을 붙이고, 2-1과 같은 코드 대조와 튜터의 근거 검증(grounding)을 거칩니다
- **AI 서버는 점수를 확정하지 않습니다.** 점수·충족 여부는 백엔드 값만 씁니다. AI가 낸 충족 판정을 점수로 쓰지 않습니다
- 학습자 답안은 로그에 남기지 않습니다

## 5. 기존 4지선다 요청을 깨지 않는 방법

- 요청에 **선택 필드** `responseFormat`을 더합니다. 값은 `MULTIPLE_CHOICE`(기본, 생략 시) | `CONSTRUCTED_RESPONSE`.
  지금 요청은 필드가 없으므로 그대로 4지선다로 처리됩니다.
- `questionType` 값 목록에 형식을 섞지 않습니다(이미 내용 범주로 쓰이고 있음).
- 응답 문항에도 `responseFormat`을 싣고, 4지선다 필드(`choices`, `correctAnswerIndex`)와 서술형 필드(`modelAnswer`, `rubric`)는
  형식에 따라 한쪽만 채웁니다. 백엔드 DTO가 모르는 필드를 거부하는지 먼저 확인해야 합니다.
- 프롬프트는 형식별로 나누고 버전을 따로 붙입니다(예: 4지선다 `qg-v1` 유지, 서술형 `qg-cr-v1`, `qv-cr-v1`).
  4지선다 회귀 테스트는 바뀌지 않아야 합니다.

### 선택안: 4지선다 해설에 근거 구간 붙이기

같은 `evidence[]` 구조를 4지선다의 `explanation`에 붙일 수 있습니다(`explanationEvidence`). 코드 대조(2-1)를 그대로 쓰고,
QV는 해설이 그 구간으로 뒷받침되는지를 봅니다. 서술형보다 변경이 작아 먼저 해 볼 수 있지만, 응답 필드가 늘어나는 계약 변경이므로
이 단계에서는 구현하지 않습니다.

## 백엔드에 물을 것

1. 서술형을 도입할지, 도입 시점. 문항은행 테이블이 서술형(모범답안, 채점 요소, 근거 구간)을 저장할 수 있는지
2. `responseFormat` 필드 이름과 값, 요청·응답 DTO가 모르는 필드를 거부하는지
3. 배점 척도(요소별 정수 배점인지, 총점 고정인지)와 채점 주체(사람 채점, 규칙 채점, AI 보조 여부)
4. 자료 제목을 어느 테이블·컬럼에서 읽는지, `evidenceReferences`에 `publisher`/`title`을 실어도 되는지
5. 근거 구간 원문을 학습자에게 보여도 되는 라이선스 조건
6. "글자 그대로"의 정규화 범위(공백 접기만 허용하는 제안)와 구간 최소 길이
7. 채점 뒤 피드백 문장을 AI가 만들 필요가 있는지

## 합의 후 반영 순서

1. `docs/api_specification.md`에 합의한 필드를 적는다
2. `app/schemas/question_generation.py`와 계약 테스트 (4지선다 요청이 그대로 통과하는 테스트 포함)
3. `app/question_generation/prompts.py`에 서술형 프롬프트를 버전과 함께 추가하고 회귀 테스트를 함께 넣는다
4. 코드 검증(2-1)과 모의 LLM 테스트(구간 불일치, 근거 없는 요소, 없는 `sourceId` 각각 거부)

튜터 답변의 출처 표기는 이 제안서의 범위가 아닙니다.
