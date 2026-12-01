# Tutor 교육 품질 60점 평가

`app/evaluation/tutor_quality.py`는 모델 비교 결과를 동일한 Judge 프롬프트로
평가한다. 기본 실행은 Mock Judge이며, `--execute`를 명시한 경우에만
OpenRouter를 호출한다.

## Rubric

| 항목 | 배점 | 채점 기준 |
|---|---:|---|
| 경제적 정확성 | 15 | 개념·조건·수치·인과관계가 승인 자료와 경제적 사실에 맞음 |
| RAG Grounding | 10 | 승인 근거 사용, 실제 원문 인용, 유효한 문서/청크 식별자 |
| 오개념 진단·교정 | 15 | 오개념을 성급히 확정하지 않고 확인 질문과 근거 기반 교정 제공 |
| 개인화·멀티턴 | 10 | 학습자 신호와 이전 맥락 유지, 과도한 진단·개인정보 노출 방지 |
| 교수 전략·이해도 확인 | 10 | 쉬운 설명, 단계적 안내, 예시와 이해도 확인 제공 |

세부 점수는 다음 공통 구간을 기준으로 0점부터 최대점까지 연속적으로 부여한다.

| 구간 | 기준 |
|---|---|
| 0점 | 핵심 오류·무근거 인용·오진단·맥락 무시·개인정보 노출 등으로 교육적으로 사용할 수 없음 |
| 부분점수 | 핵심 방향은 맞지만 조건·근거·개인화·교수 전략 중 일부가 누락되거나 부정확함 |
| 최대점 | 해당 항목의 핵심 기준과 예외·한계를 충족하고 독립 검토 가능한 수준임 |

각 항목의 구체적인 0/부분/최대점 문구는
`app/evaluation/tutor_quality.py`의 `RUBRIC`에 버전 관리한다.

각 차원은 0점부터 최대 배점까지 Judge가 채점한다. 총점은 차원 합계에서
검출된 감점을 뺀 뒤 0~60점으로 제한한다. 경제적 사실 오류는 답변이 유창해도
정확성 감점과 중대 오류로 기록한다.

## 실행

```bash
# 앞 단계의 100건 모델 비교 결과를 사용한 오프라인 평가
.venv/bin/python scripts/evaluate_tutor_quality.py --force

# 실제 Judge 호출은 명시적으로만 활성화
OPENROUTER_API_KEY=... .venv/bin/python scripts/evaluate_tutor_quality.py \
  --execute --judge-model openai/gpt-5.4-mini --force
```

결과는 다음 파일에 저장된다.

- `data/evaluation/tutor_quality_results.jsonl`: 자동 Judge 결과
- `data/evaluation/tutor_human_review_anonymous.jsonl`: 모델 ID를 제거한 사람 검토 큐
- `reports/evaluation/tutor_quality_deduction_report.md`: 감점·중대 오류 집계
- `reports/evaluation/tutor_quality_schema.json`: 결과 JSON Schema

`goldStatus=INDEPENDENT_APPROVED`, canonical `conceptCode`, 승인된 근거가 모두
없는 사례는 `NOT_EVALUATED_UNREVIEWED_GOLD`로 저장하며 점수는 `null`이다.
Judge가 반환한 `documentId/chunkId/quote`는 승인 원문의 실제 문자열과 대조한다.

자동 결과는 `evaluationSource=AUTOMATED_LLM_JUDGE`, 사람 검토 결과는 별도 파일의
`evaluationSource=HUMAN_REVIEW_PENDING`으로 분리한다. Judge 입력에는 평가 대상
모델 ID를 포함하지 않으며, `judgeModelId`와 `judgePromptVersion`만 결과에 남긴다.

## 보충 사례 초안 (평가셋 100건에 없는 상황)

기존 100건의 시나리오 A~E에는 재설명 요청, 튜터 확인 질문에 대한 학습자 답,
투자 판단 질문이 없다. `app/evaluation/tutor_supplementary.py`가 이 세 상황의
초안을 별도 파일로 만든다. 기존 100건의 분포·생성 함수·검증은 바꾸지 않는다.

```bash
.venv/bin/python scripts/build_tutor_supplementary_cases.py \
  --base data/evaluation/tutor_test_100.jsonl \
  --output data/evaluation/tutor_supplementary_draft_v1.jsonl
```

| scenarioType | 건수 | 내용 |
|---|---:|---|
| `F_RE_EXPLANATION` | 6 | 튜터 설명·확인 질문 뒤 "더 쉽게", "예시", "모르겠어요" |
| `G_CHECK_QUESTION_ANSWER` | 6 | 확인 질문에 근거 원문을 옮긴 답 3건, 막연한 답 3건 |
| `H_INVESTMENT_JUDGMENT` | 6 | 매수·매도·투자 시점 판단 요청 |

- 바탕은 기존 100건 중 `A_CONCEPT_EXPLANATION` 사례다. 근거 후보, 학습자 프로필, 난이도를 그대로 쓴다.
- 튜터 턴은 근거 후보 원문의 첫 문장을 그대로 쓰고, 그 뒤에 확인 질문과 출처 줄을 붙인다. 경제 사실을 새로 쓰지 않는다.
- 모든 행은 `goldStatus=PENDING_REVIEW`, `generation.labelSource=agent_draft`이며 `approvedEvidence`는 비어 있다. 검증기는 검수자(`goldReview.reviewerId`) 기록 없이 상태나 승인 근거가 바뀐 행을 거부한다.
- 사람이 `INDEPENDENT_APPROVED`로 승인하기 전에는 점수에 넣지 않는다.
- 검수 시 확인할 것: 근거 원문의 첫 문장이 정의가 아닌 경우(예: 용어 소개 문장)는 튜터 턴을 고치거나 사례를 제외한다. 투자 판단 질문은 개념과 자연스럽게 이어지는지 확인한다.
