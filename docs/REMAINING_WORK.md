# 남은 작업 분류

현재 FastAPI 브랜치의 P0 범위와 OpenRouter 단일 모델 연동은 구현되어 있다.
아래 항목은 Node.js Backend, AI 서버, 양쪽 협의가 필요한 작업으로 나눈 후속 목록이다.

## Node.js Backend 담당

| 우선순위 | 작업 | 완료 기준 |
|---|---|---|
| P0 | JWT 인증 및 내부 서비스 토큰 운영 | FastAPI는 Node.js 서버 요청만 수락하고 토큰 교체 절차가 있다. |
| P0 | `conversationId` 생성·소유권 검증 | 새 대화 ID를 Node.js가 만들고 후속 요청에 재사용한다. |
| P0 | `ai_conversations`, `ai_messages` 저장 | 요청·응답·sequence·summary·historyFromSeq가 ERD에 저장된다. |
| P0 | `ai_message_sources` 저장 | FastAPI의 source 응답을 문서 버전·청크·rank와 함께 저장한다. |
| P0 | `ai_requests` 및 사용량 저장 | requestId 멱등성, 상태, 모델, 토큰, latency, 비용을 기록한다. |
| P0 | 무료/프리미엄 제한과 rate limit | 일일 한도·동시 요청 예약·중복 요청 처리가 Node.js에서 동작한다. |
| P1 | 퀴즈·보상·학습 진행 연계 | AI 서버가 점수나 보상을 직접 변경하지 않고 Node.js 도메인 로직으로 처리한다. |

## AI 서버 담당

| 우선순위 | 작업 | 완료 기준 |
|---|---|---|
| P0 | 운영 PostgreSQL/pgvector 연결 | 승인 문서만 인덱싱되고 embedding provider/model/dimension 불일치가 차단된다. |
| P0 | 검수된 BOK 문서 배포 | 789개 원문 중 검토 대상 29개가 자동 승인되지 않고 라이선스가 확인된다. |
| P0 | 실제 RAG 통합 테스트 | 검색·답변·citation·grounding을 staging DB에서 검증한다. |
| P1 | 검색 평가셋 30~50개 운영 | Recall@5, MRR, citation 정확성, groundedness, latency를 정기 측정한다. |
| P1 | BASIC/ADVANCED 모델 라우팅 | `modelTier`별 모델·비용·timeout 정책을 백엔드와 합의하고 적용한다. 현재는 설정된 단일 모델을 사용한다. |
| P1 | 관측성 및 비용 분석 | OpenRouter 실제 usage, latency, 오류율, 추정 비용을 민감정보 없이 기록한다. |
| P1 | 검색 품질 개선 | reranking, exact/vector hybrid 가중치, context budget을 평가 결과로 조정한다. |
| P2 | 장기 메모리·개인화 | Node.js History와 분리된 사용자 선호/학습 패턴 메모리를 별도 설계한다. |
| P1 | 문제 생성 작업 검수 연계 | `/internal/v1/questions/jobs` 결과(`reviewStatus=PENDING_REVIEW`)를 Node.js가 검수·게시한다. AI는 게시 상태를 바꾸지 않는다. |

## 공동 협의 및 운영

- `TUTOR_INTERNAL_API_CONTRACT.md`의 nullable 필드와 Enum을 Node.js DTO와 고정한다.
- ERD PDF 원문과 실제 운영 DB 스키마를 대조하고, FastAPI가 Node 소유 테이블을 생성하지 않는지 확인한다.
- `documentId`, `documentVersion`, `chunkId`, `conceptCode`의 식별자 규칙을 확정한다.
- 한국은행 자료의 이용 허가, 출처 표기, 갱신 주기와 검수 책임을 문서화한다.
- Python 3.12, Docker Compose PostgreSQL/pgvector, staging OpenRouter secret 주입을 CI에서 검증한다.
- OpenRouter API 호출은 단일 smoke test와 승인된 인덱싱 작업으로 제한하고 대량 호출은 별도 승인한다.

## 현재 확인된 상태

- OpenRouter chat completion smoke test: 성공
- OpenRouter embedding smoke test: 성공, 벡터 길이 1536
- LlamaIndex Factory 직접 호출: 성공
- PostgreSQL/pgvector 운영 연결 및 대량 BOK 재인덱싱: 미실행
- 실제 Node.js 연동 및 ERD DB 저장: 미검증

## 릴리스·모델 선정 게이트 (2026-11-29 main 기준)

아래 게이트는 사람의 판단 기록이 있어야 통과합니다. 에이전트나 스크립트가 상태값을 채워 통과시키지 않습니다.

### 릴리스 준비 (`scripts/check_release_readiness.py`)

`--report-only --json` 결과는 `ready: false`이며 차단 항목은 5개입니다.

| 차단 항목 | 관측값 | 해소 주체 |
|---|---|---|
| `source_urls_complete` | BOK source URL 누락 789건 | 데이터 담당(원문 URL 확인) |
| `source_review_resolved` | 미확정 3,539건 | 콘텐츠 검수자 |
| `licenses_confirmed` | 미확인 3,539건 | 라이선스 승인권자(BOK·KDI 이용 조건) |
| `independent_gold_ready` | `NOT_EVALUATED` | 검수자 2명 + 조정자 |
| `canonical_curriculum` | `DRAFT_NOT_CANONICAL` | PM·콘텐츠 리드(커리큘럼 확정) |

### 모델 선정 (`scripts/analyze_model_selection.py`)

`decisionStatus: NOT_READY`이고, 다섯 게이트(`independentGold`, `educationScores`, `liveOperations`, `humanReview`, `contextABC`)가 모두 미통과입니다. 저장된 `reports/model_selection_report.md`는 모델별 비교 100건을 담고 있지만 모두 mock 실행이며 live 성공은 0건입니다. 기본 입력 파일(`data/evaluation/*`, Git 제외)이 하나도 없으면 보고서를 쓰지 않고 종료 코드 2로 끝납니다. 일부만 없으면 없는 파일을 경고로 출력하고 보고서를 씁니다. 결과만 확인할 때는 `--report-only`를 쓰고, 입력 경로는 `--comparison` 등으로 지정합니다(`--help`, `docs/model_selection_and_rollout.md` 참고). 후보 5개는 `app/model_comparison/catalog.py`에 있습니다. 필요한 근거는 다음과 같습니다.

- Tutor Gold 100건의 `INDEPENDENT_APPROVED`
- 5개 모델의 Gold 기반 교육 품질 점수
- 5개 모델의 live 비용·TTFT·p50/p95·성공률(OpenRouter 키와 예산 승인 필요)
- 완료된 익명 사람 검토 결과
- 개인화 Context A/B/C 실험 결과

합성 데이터(`SYNTHETIC_NOT_CANONICAL`)나 mock 실행 결과로는 선정하지 않습니다.

### Gold

- 정밀도 Gold 320건(KDI 160 + BOK 160): 모두 `PENDING_INDEPENDENT_REVIEW`, 승인 0건
- Tutor Gold 100건: 모두 `PENDING_REVIEW`, `conceptCode`·`approvedEvidence` 0건
- 준비 도구: `scripts/gold_review_kit.py`(배정, 매핑 초안, 불일치·kappa, 공백 점검, 평가 게이트), 절차는 `docs/gold_review_kit.md`

### 커리큘럼·개념 매핑

- 장 구성이 `DRAFT_NOT_CANONICAL`입니다. 확정 커리큘럼(`curriculum_full.json`)과 Backend concept map이 들어와야 `scripts.check_curriculum` 등 검증을 진행할 수 있습니다.
- 개념 29건, 개념-출처 38행, 선수관계 26건에 검수자·검수일이 비어 있습니다(`reports/curation/curation_review_gaps.md`).

### 문제 생성

- 내부 API 3개(`/internal/v1/questions/generate`, `/jobs`, `/jobs/{jobId}`)가 동작합니다. 작업이 완료되면 `PENDING_REVIEW`로 남고, 검수·게시는 Node.js 책임입니다.
- 라우터의 정규 위치는 `app/api/v1/routers/question_generation.py`이며, `app/api/routes/`의 예전 경로는 호환 shim입니다.
