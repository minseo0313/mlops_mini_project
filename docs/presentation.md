# Fraud Detection MLOps 파이프라인

> 발표 자료 초안. 각 섹션은 구현 진행에 맞춰 채운다.

## 1. 문제 정의
- 데이터: Bank Account Fraud (BAF) `Base.csv`
- 타깃: `fraud_bool` (극심한 클래스 불균형)
- 왜 accuracy 를 쓰지 않는가 → 운영 관점 지표(TPR@FPR5%)로 대체

## 2. 데이터 이해
- 컬럼별 sentinel(-1) 의미와 진짜 결측 구분
- `credit_risk_score`, `velocity_6h` 의 음수는 정상값
- `device_fraud_count` 는 정보량 없음 → 드롭

## 3. 전처리 설계
- 규칙 테이블 (드롭 / -1→NaN / 음수→NaN / 음수 유지 / category 변환)
- month 기반 시간 분할: train 0~5, valid 6, month 7 미사용

## 4. 학습
- LightGBM 기본 하이퍼파라미터, `random_state=42`
- MLflow 로 params + 모델 artifact 기록

## 5. 평가
- 주지표: TPR@FPR 5%
- 보조지표: AUPRC
- 재학습 없이 MLflow 에서 모델 로드

## 6. 재현성 / 운영
- `conf/config.yaml` 단일 설정
- Docker: 학습 컨테이너 + MLflow 서버 컨테이너 분리
- `MLFLOW_TRACKING_URI` 로 로컬/서버 전환
- 환경 고정 (6주차에서 실제로 메운 5주차 갭)
  - Dockerfile `python:3.12.7-slim` — 로컬 개발 환경과 patch 버전까지 통일
  - Dockerfile 에 `git` 설치 + 빌드 컨텍스트에 `.git` 포함 → MLflow 가 run 에
    `mlflow.source.git.commit` 태그를 자동 기록 (컨테이너산 run 으로 확인 완료)
  - `requirements-lock.txt` — `pip freeze` 스냅샷으로 전이 의존성(`scipy`,
    `skops` 등)까지 고정. Dockerfile / CI 모두 이 파일로 설치

## 7. 테스트 전략
- 함수 단위 테스트 (가짜 mini 데이터)
- 산출물 품질 테스트 (실제 parquet 계약 검증)
- 지표 단위 테스트 (`tests/test_metrics.py`)
- 통합 테스트 (`tests/test_integration_api.py`) — 실제 156MB 원본 CSV 없이,
  8행 합성 데이터로 진짜 LightGBM 모델을 학습해 임시 MLflow 저장소에 기록하고
  API 요청 1건이 판정 → 예측 로그 1줄까지 이어지는지 확인. 개수는 1개,
  목적은 커버리지가 아니라 "단계와 단계 사이" 경로 연결 확인

## 8. 서빙 및 CI/CD (6주차)

### 8-1. 서빙 구조
```
신청서 1건 (JSON, raw 스키마)
    → src/api.py: preprocess.clean() 로 학습과 동일한 전처리 적용
    → evaluate.align_features() 로 학습 피처 순서 정렬
    → model.predict_proba()[:, 1] → score
    → decision = "ALERT" if score >= threshold else "PASS"
```
- 판정에 쓰는 전처리 함수(`clean()`)와 피처 정렬 함수(`align_features()`)는
  전처리·평가 스크립트가 쓰는 것과 **동일한 함수**다. 서빙 전용 코드 경로를
  새로 만들지 않아 train/serve skew 를 구조적으로 차단한다.

### 8-2. 모델과 임계값의 출처
- 코드에 run_id 나 threshold 를 상수로 두지 않는다. 해석 순서:
  1. `MLFLOW_RUN_ID` 환경변수 (명시 override — 테스트/디버깅용)
  2. 레지스트리 alias `production` (`models:/fraud-detection-lgbm@production`)
  3. 실험의 최신 FINISHED run (`evaluate.py` 와 동일한 최종 폴백)
- `train.py` 가 학습 직후 레지스트리에 등록하고 `production` alias 를 새
  버전에 건다 — "무엇이 프로덕션 모델인가"를 파일이 아니라 레지스트리로 표현
- threshold 는 evaluate 가 그 run 에 남긴 `valid_threshold_at_fpr5pct`
  metric 을 그대로 읽는다 (현재 값 `0.041272`)

### 8-3. 예측 로그 설계
- 판정 API 응답마다 6필드를 jsonl 1줄로 적재: `application_id`, `score`,
  `decision`, `model_version`, `threshold`, `scored_at`
- 실제 샘플 (컨테이너로 띄운 API에 신청서 10건을 보낸 결과):
```jsonl
{"application_id": "demo-001", "score": 0.0012656617558673183, "decision": "PASS", "model_version": "fraud-detection-lgbm@production(v3)", "threshold": 0.04127249296237008, "scored_at": "2026-08-19T05:08:32.871639+00:00"}
{"application_id": "demo-fraud-001", "score": 0.07733043857997458, "decision": "ALERT", "model_version": "fraud-detection-lgbm@production(v3)", "threshold": 0.04127249296237008, "scored_at": "2026-08-19T05:08:44.727679+00:00"}
{"application_id": "demo-fraud-004", "score": 0.5796919535958844, "decision": "ALERT", "model_version": "fraud-detection-lgbm@production(v3)", "threshold": 0.04127249296237008, "scored_at": "2026-08-19T05:08:44.835674+00:00"}
```
- `model_version` 이 `"fraud-detection-lgbm@production(v3)"` 형태인 이유:
  레지스트리 이름과 alias, 실제 버전 번호를 한 문자열에 담아 사후에 "이 예측이
  어느 버전으로 판정됐는가"를 로그만 보고 복원 가능하게 함 (7주차 TPR
  재측정의 전제조건)

### 8-4. CI 파이프라인
- GitHub Actions, push/PR 마다 실행. 두 job:
  1. `test` — Python 3.12.7 (로컬·Docker 와 동일 버전) + `requirements-lock.txt`
     설치 + `pytest` 전체 실행
  2. `docker-build` — Dockerfile 빌드만 검증 (선택 과제: 같은 이미지를
     CI 에서 재사용하는 방향의 첫 단계)
- 원본 CSV(156MB)는 저장소에 없으므로 CI 는 `preprocess.py`/`train.py` 를
  돌리지 않는다. 단위 테스트는 합성 데이터로, 통합 테스트는 자체 학습한
  작은 모델로 동작하므로 큰 데이터 없이도 전체 경로가 검증된다.
  `test_data_quality.py`(실제 parquet 필요)만 CI 에서 자동 skip 된다.

## 9. 한계와 다음 단계 (6주차 시점)
- 레지스트리 승격이 아직 자동 게이트 없이 즉시 alias 이동이다 — 기준선 미달
  시 거부하는 승격 게이트는 선택 과제로 남아 있음
- `--serve-artifacts` 전환 전까지는 서빙 컨테이너가 mlflow 서버와 아티팩트
  볼륨을 공유해야 한다 (로컬 파일 아티팩트 저장소의 구조적 제약)

## 10. 7주차 — 모니터링 및 재학습 루프

### 10-1. 판정 규칙을 관측 전에 확정
- `conf/config.yaml` 에 `monitoring.*` 임계값(PSI 0.10/0.25, AUPRC 상대
  하락률 0.15/0.30)을 추가하고, 같은 값을 인용하는 `docs/decision-rules.md`
  를 **month 7 을 한 번도 관측하기 전에** 커밋
- 순서 자체가 검증 대상: 규칙 커밋 → 관측 결과 커밋 → 판정 커밋, 3단계로
  분리해 git 타임스탬프로 "기준을 먼저 정했다"는 근거를 남김

### 10-2. 지표 선택
- **라벨 없이(1차)**: 스코어 PSI/KS (`src/drift.py`, `metrics.py` 와 동일하게
  mlflow 비의존 순수 함수) — 피처 분포보다 스코어 분포를 우선 관측
- **라벨 도착 후(2차)**: 고정 임계값(5주차 `valid_threshold_at_fpr5pct`)
  적용 TPR/FPR과, month 7 자체로 재보정한 threshold/TPR을 나란히 계산해
  "임계값 문제"와 "모델 문제"를 구분할 단서를 확보. AUPRC 는 임계값과
  무관해 관계 변화 판단의 핵심 지표로 사용

### 10-3. 실측 결과 (`src/monitor.py`, run `9b9648a3...`)
| 지표 | 값 |
|---|---|
| 스코어 PSI (vs month6) | 0.0128 |
| AUPRC (baseline 0.15411 대비) | 0.16106 (상대 하락률 -0.0451, 즉 개선) |
| 고정 threshold 적용 TPR | 0.5420 |
| 재보정 threshold 변화 | 0.041272 → 0.040874 (사실상 잡음 수준) |

### 10-4. 원인 분류 → 대응 결정
- `src/retrain_trigger.py` 가 `docs/decision-rules.md` 판정표를 코드로 실행:
  PSI·AUPRC 모두 안정 범위 → **분류: 안정, 추천: none**
- **결정: 무대응.** 재학습도 재보정도 하지 않음. `docs/decision-log.md` 에
  "무엇을 안 하기로 했는지"(재학습 안 함/재보정 안 함/month7을 학습에
  흡수하지 않음)와 근거를 기록

### 10-5. 선택 과제
- 임계값 재보정 시뮬레이션: `src/monitor.py` 가 재보정 threshold·경보 큐
  변화(+51건)까지 함께 계산해 리포트에 포함
- 재학습 트리거 자동화: `src/retrain_trigger.py` — **추천만 하고 `train.py`
  를 자동 호출하지 않음** (근거 없는 자동 재학습 방지가 핵심 설계 원칙)
- 대시보드: `dashboard/app.py` (Streamlit, 로컬 전용) — month6 vs month7
  스코어 히스토그램, PSI/AUPRC 카드, 판정 결과, 예측 로그 이동 경보율
- PSI/KS 자체 구현 vs Evidently 등 라이브러리: 자체 구현을 선택. 이유는
  `metrics.py` 와 같은 이유(mlflow/pandas 비의존 순수 함수로 만들어야
  합성 데이터로 단위 테스트 가능) + 이번 요구사항(PSI, KS, 3단계 심각도
  분류)이 라이브러리 전체를 들일 만큼 크지 않음. 대가는 있음 — Evidently
  라면 피처별 드리프트 리포트를 공짜로 얻지만, 지금은 스코어 분포만 본다

## 11. 다음 주차로 남기는 것
- month 7 은 단일 시점 관측이라 "안정" 판정의 신뢰 구간을 아직 말할 수
  없음 — 다음 관측 주기 누적 필요
- `pipeline_bug_detected` 가 아직 수동 플래그 — 결측 비율 급변 등을 자동
  감지하는 규칙은 다음 과제 후보
