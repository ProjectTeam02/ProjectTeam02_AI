# 문제은행 문항으로 모델 비교하기

상태: 도구와 절차만 준비됨. **실제 문항 파일이 아직 없어 모델을 비교한 결과가 없습니다** (2026-12-15).

정답을 아는 문항을 모델에게 풀게 해서 모델별 정답률과 비용을 비교합니다.

## 한계

- 정답률은 **답을 맞히는지만** 잽니다. 설명 품질(60점 루브릭)은 재지 않습니다.
- 문항을 만든 모델이 후보에 있으면 그 모델에 유리할 수 있습니다.
- 모델 선정 게이트(`app/evaluation/model_selection.py`)의 입력이 아니며 게이트를 바꾸지 않습니다.

## 입력

`scripts/qv_review.py`와 같은 샘플 문항 파일과 근거 파일을 씁니다. 형식은 [qv_evaluation.md](qv_evaluation.md)의 "입력"에
있습니다. 문제은행 DB는 조회하지 않습니다. 승인 근거가 없는 문항이 있으면 실행을 거부하고 문항 ID를 알려 줍니다.

## 골든셋 조건

| 표시 | 조건 | 채점에 쓰는 정답 |
|---|---|---|
| 검수 완료 | `qv_review` 이력에서 2인 검수와 조정이 끝났고 기대 판정이 `APPROVE`인 원본 문항. 검수한 문항·근거가 지금 파일과 같아야 함 | 조정된 `correctAnswerIndex` |
| 예비 | 그 밖의 문항이 **하나라도** 들어간 결과 전체 | 그 문항은 파일의 `correctAnswerIndex` |

이 도구는 검수 상태를 읽기만 합니다. 검수 완료 문항만 쓰려면 `--reviewed-only`를 줍니다.

## 과제

- 모델에는 문항과 보기만 주고 정답 번호 하나를 JSON으로 받습니다. 정답, 해설, 문항 ID, 학습 목표는 보내지 않습니다.
- 문항마다 두 조건을 따로 기록합니다: 근거 없이 풀기(`NO_EVIDENCE`), 그 문항의 승인 근거를 주고 풀기(`WITH_EVIDENCE`).
- 보기 순서는 문항 ID로 정해지는 고정 규칙으로 섞고, 원래 번호로 되돌려 채점합니다. 모든 모델과 조건이 같은 순서를 봅니다.
  문항 본문이 "①번 보기"처럼 번호를 가리키면 섞은 뒤 뜻이 달라지므로 그런 문항은 쓰지 않습니다.
- 프롬프트는 `app/question_generation/prompts.py`의 `QUESTION_SOLVING_SYSTEM_PROMPT`(`qs-v1`)입니다.

## 실행

```bash
# 모의 모델 (기본, 외부 호출 없음). 실제 실행에 필요한 호출 수를 출력
.venv/bin/python scripts/benchmark_question_bank.py run --items SAMPLE.jsonl --evidence EVIDENCE.jsonl

# 실제 호출은 승인 뒤에만. 호출 수 = 문항 수 × 2 × 모델 수 × 반복 (재시도 별도)
.venv/bin/python scripts/benchmark_question_bank.py run --items SAMPLE.jsonl --evidence EVIDENCE.jsonl \
  --execute --run-location <실행 위치 이름표> --max-calls <상한> --max-cost-usd <상한> [--repeat N]

# 보고서. run과 같은 문항·모델·반복 값을 준다. 실제 호출 결과는 --live
.venv/bin/python scripts/benchmark_question_bank.py report --items SAMPLE.jsonl --evidence EVIDENCE.jsonl \
  --live --ceiling-accuracy <기준> --min-latency-samples <기준> [--markdown-output REPORT.md]
```

- 모델은 `catalog.py`와 Settings(`--include-production-baseline`)에서 읽습니다. `--model`로 줄일 수 있습니다.
- 중단되면 같은 명령으로 이어 실행합니다. 문항이나 프롬프트가 바뀐 뒤 같은 출력 파일을 쓰면 거부합니다.
- 채점은 보고서를 만들 때 합니다. 나중에 검수가 끝나거나 정답이 조정되면 모델을 다시 부르지 않고 보고서만 다시 만듭니다.

## 지표 (모델과 조건마다)

| 지표 | 정의 |
|---|---|
| 정답률, 95% 신뢰구간 | Wilson 구간. 같은 문항의 반복은 독립된 표본이 아니므로, 문항별 정답 비율을 평균하고 구간의 표본 수는 **문항 수**로 계산 |
| 형식 오류율 | 번호를 읽을 수 없는 응답의 비율. 빈 응답도 포함하며 오답으로도 셈 |
| 실패한 호출 | 재시도까지 했지만 오류로 끝난 건수. 이어 실행으로 해결된 것도 포함. 상한에 막혀 부르지 않은 건은 제외 |
| 문항당 비용, 정답 한 건당 비용 | provider가 돌려준 토큰 수 × 단가. 응답 하나라도 토큰 수나 입력·출력 단가가 없으면 `null`. 실패하거나 재시도한 호출의 비용은 토큰 수를 받지 못해 빠짐. 청구액이 아님 |
| 응답 시간 | [model_comparison.md](model_comparison.md)의 측정 규칙대로 조건·표본 수와 함께. 두 풀이 조건은 합치지 않음. 실패한 호출도 넣어 타임아웃은 "타임아웃 값 이상"인 표본으로, 오류는 오류율로 셈 |

비교 규칙:

- 한 쌍이라도 신뢰구간이 겹치면 "차이를 확인하지 못함"으로 적고 순위를 매기지 않습니다.
- 모든 모델의 정답률이 `--ceiling-accuracy` 이상이면 "문항이 쉬워 구분되지 않음"으로 적습니다. 이 값은 기본값이 없습니다.
- 응답이 하나라도 빠지면 비교 표를 만들지 않고 `NOT_EVALUATED_INCOMPLETE_PREDICTIONS`와 빠진 건수만 남깁니다.

## 파일 위치와 커밋

결과 행은 `data/evaluation/question_bank_benchmark/`에만 둡니다(`data/*`는 Git 제외). 커밋하지 않습니다.
보고서에는 집계 값만 있고 문항, 정답, 해설, 문항 ID는 없습니다.
