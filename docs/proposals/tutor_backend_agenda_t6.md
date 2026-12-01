# 튜터 백엔드 계약 안건 제안서 (T6)

상태: **제안, 미합의**. 2026-12-01 작성, 같은 날 안건 순서 개정.
이 문서는 합의를 위한 제안입니다. 합의 전에는 `docs/contract.md`, `docs/TUTOR_INTERNAL_API_CONTRACT.md`,
`docs/api_specification.md`, `app/schemas/`를 바꾸지 않습니다. 합의가 끝나면 계약 문서 → 스키마 → 계약 테스트
→ ContextBuilder → 답변 프롬프트 순서로 반영하고, 새 필드는 모두 선택 필드로 추가해 기존 요청이 깨지지 않게 합니다.

확인 기준: AI `main`, Back `main` `d2efe2d`(2026-11-30). 응답 계약 v1.0의 필드명·상태값·오류 코드는 바꾸지 않습니다.

## 요약

| # | 안건 | 결정할 것 | 막고 있는 작업 |
|---|---|---|---|
| **먼저 합의** | | | |
| 1 | 문항 복습 맥락 | 채점이 끝난 문항의 본문·선택지·학습자 답·정답을 보낼지 | "오답에서 출발" |
| 2 | 출처 표시 | 앱이 `[출처: …]` 줄과 마크다운을 어떻게 그리는지, `sources[]`에 발행처를 추가할지 | 내부 ID 노출, 출처 이름 |
| **함께 물을 것** | | | |
| 3 | `personalizedContext` | 운영에서 보내기 시작할 시점, 필수 필드, 숙련도 단위 | T7 |
| 4 | `entryPoint` 값 목록 | AI 스키마도 Back enum 5개로 제한할지 | 진입 경로별 답변 차이 |
| 5 | 개념·스테이지 표시 이름 | `verifiedContext.title` 외에 이름을 따로 보낼지 | T4 보완 |
| 6 | 학습 내용 없는 턴 | 인사·감사에 보류 문구가 나가는 문제 처리 | F3 |
| 7 | 다음 행동 버튼과 확인 질문 | 화면에서 둘을 어떻게 배치할지 | T8 |

1·2는 다른 학습 앱과 차이가 가장 큰 두 가지라 먼저 합의를 요청합니다.

## 1. 문항 복습 맥락 (선택 필드)

오답 직후 설명은 다른 학습 앱이 기본으로 제공하는 기능입니다. 이 필드가 없으면 튜터는 학습자가 무엇을 틀렸는지 모릅니다.

현재 내부 API(`InternalTutorRequest`)에는 학습자가 고른 오답을 실을 필드가 없습니다(`incorrect_answer`는 호환용
`/api/tutor/chat`에만 있음). `learningContext.questionId`·`attemptId`는 받지만 프롬프트에 쓰지 않습니다.

제안 필드: `reviewContext` (선택)

| 필드 | 타입 | 설명 |
|---|---|---|
| `questionId` | UUID | `learningContext.questionId`와 같아야 함 |
| `attemptId` | UUID | 채점이 끝난 응시 |
| `stem` | string, ≤ 1000자 | 문항 본문 |
| `choices` | 4개, 각 ≤ 300자 | 선택지 |
| `selectedChoiceIndex` | 0~3 | 학습자가 고른 답 |
| `correctChoiceIndex` | 0~3 | 정답 |

```json
{
  "reviewContext": {
    "questionId": "6f1c…",
    "attemptId": "a42e…",
    "stem": "(문항 본문)",
    "choices": ["(선택지 1)", "(선택지 2)", "(선택지 3)", "(선택지 4)"],
    "selectedChoiceIndex": 2,
    "correctChoiceIndex": 0
  }
}
```

- 보내는 조건: 해당 응시가 **채점 완료**이고 질문자가 응시 소유자일 때만. 진행 중인 응시에는 보내지 않습니다(정답 유출).
- 로그·저장: AI 서버는 저장하지 않고 로그에 남기지 않습니다. `tutor_latency` 로그에는 필드 존재 여부(boolean)만 남깁니다.
- 답변에서의 쓰임: 문항 문장은 설명의 맥락일 뿐 사실의 출처가 아닙니다. 답변은 여전히 검증된 학습자료를 인용해야 하고,
  인용 검증 대상에 문항 문장은 들어가지 않습니다. 합의되면 답변 프롬프트의 "학습자가 선택한 오답" 항목을
  `[복습 중인 문항]` 규칙으로 바꿉니다.

## 2. 출처 줄과 마크다운 표시

답변 본문 마지막 줄은 `[출처: 문서ID/청크ID]`이고, 응답의 `sources`에도 같은 근거가 구조화돼 들어갑니다.
v3 프롬프트는 마크다운을 쓰지 않습니다.

확인 요청: 앱이 본문의 `[출처: …]` 줄을 그대로 보여 주는지(내부 ID가 학습자에게 보이는지), 마크다운을 렌더링하는지.
제안: 앱은 본문에서 `[출처: …]` 줄을 떼고 `sources`로 출처 칩을 그립니다. AI 응답 형식은 바꾸지 않습니다.

추가 질문: 응답 `sources[]`에는 `titleSnapshot`(제목)은 있지만 발행처가 없습니다. 근거 블록에는 발행처가 이미 들어 있으므로(`발행처=`), `sources[]`에 선택 필드 `publisher`(≤ 100자)를 추가해 앱이 "한국은행 · 기준금리"처럼 읽을 수 있는 출처를 그릴 수 있게 할지 정해야 합니다. 추가하면 응답 계약에 선택 필드가 하나 늘어납니다. Back은 AI 응답 `sources[]`에서 아는 필드만 골라 쓰고 모르는 필드는 버리므로(`src/modules/tutor/dto/aiInternalResponse.dto.js`), AI가 먼저 보내도 깨지지는 않습니다. 앱에 보이려면 Back DTO, `tutor.ai_message_sources` 저장, 앱 응답 DTO에 필드를 더해야 합니다. 답변 프롬프트 v3.1은 본문에서도 발행처와 제목을 한 번 이름으로 짚습니다.

## 3. `personalizedContext`

- Back #179 이후 Back은 `personalizedContext`를 만들어 보낼 수 있습니다. 운영 `TUTOR_PERSONALIZATION_ENABLED`는 꺼져 있습니다.
- AI는 받으면 `[개인화 학습정보]` 블록으로 Context에 싣습니다(`docs/personalized_tutor_context.md`).

결정할 것:
1. 운영에서 켜는 시점과 순서. 제안: 운영 E2E 통과 → 개인화 켬 → 1주 관찰
2. 필수 필드. 제안: `learnerProfile`만 필수, 가설·근거·교수 전략은 선택
3. 숙련도 단위. 제안: 0.0~1.0 실수, 제출 0건이면 `null` (Back #179 `weakness.js`와 같음). 백분율은 쓰지 않음
4. 로그·저장: AI는 저장하지 않습니다. 점수·코드는 답변 본문에 쓰지 않습니다(답변 프롬프트 v3 규칙).

## 4. `entryPoint` 값 목록

- Back DB enum `tutor.ai_entry_point`: `NAV`, `CONCEPT`, `QUIZ`, `RESULT`, `REVIEW`
- AI 스키마: `learningContext.entryPoint`는 50자 이하 문자열이고 값 검사가 없습니다.

제안: AI도 같은 다섯 값으로 제한합니다(모르는 값은 422). 값을 추가할 때는 Back enum과 AI 스키마를 같은 PR 묶음으로 바꿉니다.
로그에는 값만 남깁니다. 진입 경로별로 답변을 다르게 할지는 이 안건과 별도로 정합니다.

## 5. 개념·스테이지 표시 이름

T4(#62)는 `verifiedContext.status=VERIFIED`일 때 `verifiedContext.title`을 `학습 개념 이름=`으로 싣습니다.
근거 검증이 꺼져 있으면 이름이 오지 않습니다.

제안: `learningContext`에 `conceptTitle`, `stageTitle`(선택, 각 ≤ 100자)을 추가합니다. Back이 공개(PUBLISHED) 상태를 확인한
이름만 보냅니다. 이름은 수준·순서를 정하는 데만 쓰고 사실의 출처로 인용하지 않습니다.

```json
{ "learningContext": { "conceptId": "…", "conceptTitle": "기준금리", "stageTitle": "금리의 기초" } }
```

## 6. 학습 내용이 없는 턴

인사·감사처럼 출처를 달 수 없는 턴도 인용 검증을 통과하지 못해 보류 문구가 나갑니다(F3).
`groundingStatus`의 의미(GROUNDED = 승인 근거로 답변)는 바꾸지 않는다는 전제에서 선택지는 다음과 같습니다.

- (가) Back이 학습 내용 없는 짧은 입력을 AI로 보내지 않고 고정 문구로 응답 (AI 변경 없음)
- (나) 앱이 보류 응답을 보류 UI로 그리고 "다시 묻기" 안내 (보류 문구 개선 T3와 함께)
- (다) AI가 "학습 내용 없음"을 별도 상태로 돌려줌 → 응답 계약 변경이라 v1.0 범위 밖

제안: (가) + (나). (다)는 하지 않습니다.

## 7. 다음 행동 버튼과 확인 질문

v3 답변은 본문 끝(출처 줄 앞)에 확인 질문을 하나 둡니다. 응답의 `proposedAction`은 Back이 검증한 후보 안에서
"문제 풀기" 같은 다음 행동을 고릅니다. 둘이 한 화면에 같이 나오면 학습자가 무엇에 답해야 할지 헷갈릴 수 있습니다.

결정할 것: 화면 배치. 제안: 다음 행동이 문제 풀기이면 본문은 확인 질문을 새로 내지 않고 "앱의 문제로 확인해 보세요"로
안내합니다(T8). 응답 스키마와 `proposedAction` 선택 로직은 바꾸지 않습니다.
