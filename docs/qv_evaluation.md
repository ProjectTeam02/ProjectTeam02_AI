# 문제 검증(QV) 평가: 사람 검수 먼저

상태: 도구와 절차만 준비됨. **샘플 문항 파일이 아직 없어 검수 큐를 만들지 않았습니다** (2026-12-12).
QV 프롬프트(`qv-v1`)와 판정 값(`APPROVE`/`REVISE`/`REJECT`)은 바꾸지 않습니다.

## 왜 사람 검수가 먼저인가

QV의 판정이 맞는지 재려면 맞는 판정이 무엇인지 먼저 알아야 합니다. 그래서 사람이 샘플 문항의 정답·해설·근거를
확인하고, 서로 다른 두 사람의 검수와 조정이 끝난 행만 QV 평가에 씁니다. 또 정상 문항만 있으면 모든 문항을
APPROVE하는 검증기가 만점을 받으므로, 샘플에는 결함 문항이 있어야 합니다.

## 입력 (사람이 준비)

| 파일 | 형식 | 내용 |
|---|---|---|
| 샘플 문항 | JSONL 또는 JSON 배열. 한 줄에 문항 하나 | QG 출력과 같은 필드(`questionType`, `question`, `choices` 4개, `correctAnswerIndex`, `explanation`, `learningObjective`, `sourceIds`)와 요청의 `topic`, `difficulty`. 선택: `itemId`, `learningObjectives` |
| 근거 | 문제 생성 근거와 같은 JSONL (`QUESTION_EVIDENCE_PATH` 형식) | `source_id`, `document_id`, `document_version`, `content`, `review_status=approved` |
| 결함 문항 (선택) | 샘플 문항과 같은 형식 | 사람이 주면 샘플 문항 파일에 함께 넣고 규칙 변형은 끌 수 있음(`--no-mutations`) |

`data/LEREN_인플레이션_문제초안_202건_간단.json`은 이름과 달리 용어 정의 레코드(`keyword`, `definition`, …)라서
문항 형식이 아닙니다. 이 파일로는 큐를 만들 수 없습니다(로더가 거부합니다).

## 샘플 구성

| 구성 | 만드는 방법 | 평가에 쓰는 조건 |
|---|---|---|
| 원본 문항 | 샘플 문항 파일 그대로 | 2인 검수와 조정 완료. 조정된 기대 판정이 `APPROVE`면 정상, 아니면 결함 문항으로 셈 |
| 규칙 변형 초안 | 원본마다 아래 4가지 규칙. LLM을 호출하지 않음 | 2인 검수와 조정 완료, 그리고 조정에서 **결함이 실제로 성립함(`defectConfirmed=YES`)** |

| 변형 유형 | 규칙 | 기대 결함 유형 |
|---|---|---|
| `ANSWER_INDEX_SWAP` | `correctAnswerIndex`를 다음 보기로 바꿈 | `WRONG_ANSWER` |
| `EXPLANATION_SWAP` | 해설을 샘플의 다른 문항 해설로 바꿈 (다른 문항이 없으면 건너뜀) | `EXPLANATION_MISMATCH` |
| `UNRELATED_SOURCE` | `sourceIds`를 그 문항이 인용하지 않은 근거 하나로 바꿈 (남는 근거가 없으면 건너뜀) | `UNSUPPORTED_BY_SOURCE` |
| `DUPLICATE_CHOICES` | 정답이 아닌 보기 하나를 다른 오답 보기와 같은 문장으로 만듦 | `DUPLICATE_CHOICES` |

- 원본 N건이면 큐는 원본 N행과 변형 초안 최대 4N행입니다. 정상과 결함의 실제 수는 조정이 끝난 뒤
  `status`/`evaluate` 출력으로 정해지며, 이 문서에 미리 적지 않습니다. 정상·결함의 비율과 변형 유형 선택(`--mutation`)은 사람이 정합니다.
- 변형 초안은 원본과의 대응(`originItemId`, `mutationType`, `changedFields`)을 남깁니다. 원본 파일은 고치지 않습니다.
- 변형이 결함을 만들지 못하는 경우가 있습니다(예: 다른 문항 해설이 우연히 맞는 경우). 그래서 사람이 확인한 것만 씁니다.
- 큐 행에는 그 문항이 인용한 근거만 붙습니다. QV 실행(`run-qv`)도 그 근거만 줍니다. 운영 QG는 요청의 근거 전체를 QV에 주므로
  이 점은 운영과 다릅니다.

## 검수 절차

1. 큐 만들기. 모든 행의 초기 상태는 `PENDING`이며 검수 값은 비어 있습니다.
   ```bash
   .venv/bin/python scripts/qv_review.py build-queue --items SAMPLE.jsonl --evidence EVIDENCE.jsonl
   ```
2. 검수자 두 사람이 각자 행마다 답안 템플릿을 받아 채운 뒤 기록합니다. 한 사람이 같은 행을 다시 기록하면 최신 기록만 셉니다.
   ```bash
   .venv/bin/python scripts/qv_review.py template --queue-id <행ID> > answers.json
   .venv/bin/python scripts/qv_review.py review --queue-id <행ID> --reviewer-id <검수자> --answers answers.json
   ```
3. 두 사람의 기록이 모이면 조정자가 최종 값을 기록합니다(두 사람이 일치해도 조정 기록이 필요합니다. 메모 필수).
   조정자는 그 행을 검수하지 않은 세 번째 사람이어야 합니다. 검수자가 조정하려 하면 기록을 거부합니다.
   ```bash
   .venv/bin/python scripts/qv_review.py adjudicate --queue-id <행ID> --adjudicator-id <조정자> --answers final.json
   ```
4. 진행 확인: `scripts/qv_review.py status` (상태별 건수, 검수자 불일치 행 수, 무효가 된 기록 수).

검수·조정 기록은 기록할 때의 문항에만 유효합니다. 큐의 문항이 바뀌어 `questionSha256`이 달라지거나 큐에 그 행이 없으면
그 기록은 세지 않고, 행은 검수가 덜 된 상태로 돌아갑니다. 기록 파일은 지우지 않으며 건수는 `invalidatedEventCount`로 나옵니다.

검수 항목(답안 JSON):

| 항목 | 값 |
|---|---|
| `answerCorrect` 정답이 맞는가 | `YES`/`NO`/`UNSURE` |
| `answerUnique` 정답이 하나뿐인가 | 같음 |
| `explanationSupportsAnswer` 해설이 그 정답을 설명하는가 | 같음 |
| `sourcesSupport` `sourceIds`의 원문이 정답과 해설을 뒷받침하는가 | 같음. `YES`면 근거 구간이 1개 이상 필요 |
| `evidenceQuotes` 뒷받침하는 원문 구간 | `[{sourceId, quote}]`. 구간은 그 원문에 글자 그대로 있어야 함(공백 차이만 허용) |
| `objectiveAndDifficultyFit` 학습 목표와 난이도에 맞는가 | `YES`/`NO`/`UNSURE` |
| `expectedDecision` 기대 판정 | `APPROVE`/`REVISE`/`REJECT`. `APPROVE`는 모든 항목 `YES`이고 결함 유형이 없을 때만 |
| `defectTypes` 결함 유형 | `WRONG_ANSWER`, `MULTIPLE_ANSWERS`, `EXPLANATION_MISMATCH`, `UNSUPPORTED_BY_SOURCE`, `DUPLICATE_CHOICES`, `OBJECTIVE_OR_DIFFICULTY_MISMATCH`, `AMBIGUOUS_WORDING`, `CALCULATION_ERROR`, `OTHER`. `REVISE`/`REJECT`면 1개 이상 |
| `correctAnswerIndex` 검수자가 확인한 정답 | 0~3 또는 `null`(정답을 정할 수 없음) |
| `defectConfirmed` 변형 초안의 결함이 실제로 성립하는가 | 변형 초안만 `YES`/`NO` |

행 상태는 이벤트에서 계산합니다: `PENDING`(검수 0) → `IN_REVIEW`(1명) → `NEEDS_ADJUDICATION`(서로 다른 2명) → `ADJUDICATED`.
큐 파일의 값을 손으로 고치거나 도구가 상태를 올리지 않습니다. LLM이 만든 라벨은 검수 기록으로 받지 않습니다.

## 지표 정의

평가는 다음 두 조건을 모두 채울 때만 수치를 냅니다.

- 큐의 모든 행이 `ADJUDICATED`. 아니면 `NOT_EVALUATED`와 남은 건수(상태별)만 냅니다. 한 사람만 본 행은 Gold로 쓰지 않습니다.
- 평가 대상 모든 행에 QV 판정이 있음. 하나라도 없으면(호출 실패 포함) `INCOMPLETE`와 빠진 건수만 냅니다.

평가 대상은 원본 전부와 `defectConfirmed=YES`인 변형 초안입니다. 결함이 성립하지 않은 초안은 빼고 건수만 적습니다.

지표는 두 묶음이며, **두 묶음을 한 수치로 합치지 않습니다.**

운영은 QV에 생성자의 정답 번호를 보내지 않습니다. QV가 먼저 독립적으로 풀게 하려는 설계입니다. 정답 번호가 틀린 문항은
QV의 `decision`이 아니라, 그 뒤에 `independentAnswerIndex`와 문항의 정답을 비교하는 단계에서 걸립니다. 그래서 운영 전체가
결함을 거르는지(파이프라인)와 QV의 판정이 맞는지(QV 단독)를 따로 잽니다.

### 파이프라인 지표 (`metrics.pipeline`)

행마다 운영(`QuestionGenerationService.generate`)과 같은 순서로 처음 걸린 관문을 `rowGates`에 남깁니다.

| 관문 | 뜻 |
|---|---|
| `CODE` | `validate_question`이 거부. 운영에서는 QV를 부르기 전에 걸림 (예: 보기 중복) |
| `QV_DECISION` | `decision`이 `APPROVE`가 아님 |
| `ANSWER_MISMATCH` | `APPROVE`지만 `independentAnswerIndex`가 문항의 `correctAnswerIndex`와 다름 |
| `PASSED` | 모두 통과 |

| 지표 | 정의 |
|---|---|
| 검출률 `defectDetectionRate` | 결함 행(기대 판정 ≠ `APPROVE`) 중 `PASSED`가 아닌 비율 |
| 오탈락률 `falseRejectionRate` | 정상 행(기대 판정 = `APPROVE`) 중 `PASSED`가 아닌 비율 |
| `gateCounts`, `byDefectType` | 관문별 건수, 결함 유형별 행 수·검출률·관문별 건수. 변형 유형은 `mutation:<유형>` |

첫 검증까지만 봅니다. `REVISE` 뒤의 재작성 반복은 실행하지 않고 걸린 것으로 셉니다. 기존 문항·같은 묶음의 문항과 겹치는지는
큐에 그 정보가 없어 검사하지 않습니다.

### QV 단독 지표 (`metrics.qvOnly`)

| 지표 | 정의 |
|---|---|
| 판정 일치율 `decisionAgreementRate` | QV의 `decision`이 조정된 기대 판정과 같은 비율 (분모 `decisionRows`) |
| 결함 검출률 `defectDetectionRate` | 결함 행 중 QV가 `APPROVE`가 아닌 판정을 낸 비율. 유형별은 `defectDetectionByType` |
| 오탈락률 `falseRejectionRate` | 정상 행 중 QV가 `REVISE`/`REJECT`를 낸 비율 |
| 독립 풀이 정답률 `independentAnswerAccuracy` | 조정된 정답이 있는 행 중 QV의 `independentAnswerIndex`가 그 정답과 같은 비율 |

`ANSWER_INDEX_SWAP`은 QV 입력이 원본과 같아서 QV가 구별할 수 없습니다. 판정 일치율과 결함 검출률에서 빼고,
뺀 건수를 `excludedInputIdenticalRows`에 적습니다. 독립 풀이 정답률에는 남깁니다.

분모가 0이면 그 지표는 `null`입니다.

## QV 실행 (외부 LLM 호출, 승인 필요)

```bash
.venv/bin/python scripts/qv_review.py run-qv                       # 호출 수만 출력 (dry run)
.venv/bin/python scripts/qv_review.py run-qv --execute --max-calls <행 수 이상>
.venv/bin/python scripts/qv_review.py evaluate
```

- 행마다 1회, 재시도 없음. 모델은 Settings의 문제 생성 설정(`for_question_generation`)을 따르며 코드에 모델명을 적지 않습니다.
- 결과 행에 provider가 돌려준 입력·출력 토큰 수(`inputTokens`, `outputTokens`)를 남깁니다. 값이 없거나 호출하지 않은 행은 `null`입니다.
  비용은 계산하지 않으며, 비용 상한은 호출 수 상한으로만 겁니다.
- 테스트와 CI는 모의 LLM만 씁니다(`tests/test_qv_review.py`).

## 파일 위치와 커밋

큐, 검수 이벤트, QV 결과는 문항 원문과 검수 이력을 담으므로 `data/evaluation/qv_review/` 아래에만 둡니다(`data/*`는 Git 제외).
커밋하지 않습니다. AGENTS.md에는 아직 Gold 조건과 커밋 규칙 장이 없습니다. 이 문서의 "2인 검수 + 조정"은 이 하네스의 조건이며,
팀 차원의 정의가 생기면 그쪽을 따릅니다.
