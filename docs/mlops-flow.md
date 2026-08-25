# MLOps Flow (7주차 기준 — 현재 구현 상태)

> 이 문서는 "이렇게 만들 계획이다"가 아니라 지금 저장소에 실제로 있는 코드를 그대로 그린 것이다.
> 6주차까지의 흐름은 아래 첫 다이어그램 그대로다. 7주차에 추가된 모니터링·판정
> 흐름은 "7주차 — 모니터링 및 재학습 트리거" 절에서 별도로 그린다.

## 전체 흐름

```mermaid
flowchart TB
    DEV["개발자 (수동 실행)"]
    RAW[("data/raw/Base.csv<br>156MB, git 제외")]

    subgraph PIPE["학습 파이프라인 — src/ (서로 import 없음, config로만 결합)"]
        PRE["preprocess.py"]
        TRAIN["train.py"]
        EVAL["evaluate.py"]
    end

    TRAINP[("train.parquet")]
    VALIDP[("valid.parquet")]

    subgraph TRACK["MLflow (docker 컨테이너, sqlite 백엔드)"]
        MLF[("Tracking Server<br>run: params · metrics · signature")]
        REG[("Model Registry<br>fraud-detection-lgbm<br>alias: production")]
    end

    subgraph SERVE["서빙 — src/api.py (FastAPI, docker 컨테이너)"]
        API["/predict, /health"]
    end

    LOG[("logs/predictions.jsonl<br>application_id·score·decision·<br>model_version·threshold·scored_at")]

    subgraph CI["GitHub Actions — push/PR 마다 자동"]
        TEST["test job<br>pytest 119개 (단위+통합)"]
        BUILD["docker-build job<br>이미지 빌드 검증만"]
    end

    RAW --> PRE
    PRE --> TRAINP
    PRE --> VALIDP
    PRE -.버림.-> X["month 7"]

    TRAINP --> TRAIN
    TRAIN -->|"model + signature<br>+ config.yaml"| MLF
    TRAIN -->|"학습 직후 자동 등록<br>+ alias 부여"| REG

    VALIDP --> EVAL
    MLF -->|"모델 로드 (재학습 없음)"| EVAL
    EVAL -->|"metrics(threshold 포함)<br>같은 run에 추가"| MLF

    REG -->|"alias 'production' 조회"| API
    MLF -->|"threshold metric 조회"| API
    CLIENT["신청서 1건 (JSON)"] --> API
    API -->|"score, decision"| CLIENT
    API -->|"요청마다 1줄 append"| LOG

    DEV -->|"수동: python src/preprocess.py"| PRE
    DEV -->|"수동: python src/train.py"| TRAIN
    DEV -->|"수동: python src/evaluate.py"| EVAL
    DEV -->|"git push"| CI

    style TRACK fill:#ffe,stroke:#aa8
    style CI fill:#eef,stroke:#88a
    style X fill:#eee,stroke:#bbb
```

## 서빙 시점 모델 해석 순서 (`src/api.py`)

임계값과 모델 버전을 코드에 상수로 박지 않는다는 규약을 실제로 어떻게 구현했는지 별도로 그린다.

```mermaid
flowchart LR
    START(("API가 모델을<br>처음 로드하는 시점"))
    Q1{"MLFLOW_RUN_ID<br>환경변수 있나?"}
    Q2{"레지스트리에<br>alias 'production'<br>있나?"}
    R1["그 run_id 그대로 사용<br>(테스트/디버깅용 override)"]
    R2["alias가 가리키는<br>run_id 사용<br>model_version = 'name@production(vN)'"]
    R3["실험의 최신 FINISHED run<br>(evaluate.py와 동일한 최종 폴백)<br>model_version = run_id"]

    START --> Q1
    Q1 -->|"있음"| R1
    Q1 -->|"없음"| Q2
    Q2 -->|"있음"| R2
    Q2 -->|"없음 (경고 로그)"| R3

    style R1 fill:#eef,stroke:#88a
    style R2 fill:#efe,stroke:#8a8
    style R3 fill:#fee,stroke:#a88
```

## 자동 vs 수동 — 현재 상태

| 단계 | 트리거 | 비고 |
|---|---|---|
| preprocess → train → evaluate | **수동** (사람이 CLI로 실행) | 스케줄러·트리거 코드 없음 (`schedule`/`cron`/`retrain` 키워드 전체 검색 결과 0건) |
| 모델 레지스트리 등록 + alias 부여 | **자동** | `train.py` 실행 시 매번 새 버전 등록 + `production` alias 즉시 이동 (승격 게이트 없음) |
| CI (`pytest`, `docker build`) | **자동** | push/PR마다 |
| 재학습 | **자동 판단, 수동 실행** | `src/retrain_trigger.py`가 관측 리포트를 판정표(`docs/decision-rules.md`)에 대입해 분류·추천을 자동 출력한다. `train.py` 를 자동 호출하지는 않는다 — 사람이 `docs/decision-log.md` 로 확정한다 |
| 예측 로그 적재 | **자동** (요청마다) | `/predict` 응답 시 `logs/predictions.jsonl`에 1줄 append |
| month 7 홀드아웃 관측 | **수동 실행, 최초 1회** | `src/monitor.py`. `split.excluded_months`(train/valid 분할)는 여전히 month 7 을 거부한다 — 이 스크립트는 그와 별도로 raw CSV 를 직접 읽어 관측만 하고, 어떤 parquet/모델도 다시 쓰지 않는다 |

## 7주차 — 모니터링 및 재학습 트리거

`src/monitor.py` 는 학습 파이프라인(`preprocess`/`train`/`evaluate`)과 완전히
분리된 별도 스크립트다. `preprocess.clean()` / `evaluate.align_features()`
를 재사용하되, 산출물(parquet)이나 모델을 갱신하지 않고 **읽기만** 한다.

```mermaid
flowchart TB
    RAW[("data/raw/Base.csv")]
    PROD[("레지스트리 alias 'production'<br>(src/api.py 와 동일 해석 로직)")]
    VALIDP[("valid.parquet<br>(month 6, 기준 구간)")]

    subgraph MON["src/monitor.py — 읽기 전용, parquet/모델 갱신 없음"]
        CLEAN["preprocess.clean()<br>+ split_by_month(valid_months=[7])"]
        SCORE["production 모델로 재채점<br>(evaluate.align_features 재사용)"]
        LABELFREE["1차: 라벨 없이 관측<br>score PSI · KS · 고정임계 경보율"]
        LABELED["2차: 라벨 도착 후 확정<br>고정임계 TPR/FPR · AUPRC · 재보정 threshold"]
    end

    REPORT[("reports/month7_monitoring.json")]
    MLFRUN[("MLflow: 별도 monitoring run<br>tags: stage=monitoring, parent_run_id")]

    subgraph TRIGGER["src/retrain_trigger.py — 판정표 실행, 재학습 미실행"]
        RULES["docs/decision-rules.md 의<br>PSI/AUPRC 3단계 판정표"]
        DECIDE{"분류"}
    end

    HUMAN["사람: docs/decision-log.md 로 확정"]
    DASH["dashboard/app.py<br>(로컬 전용 Streamlit, 선택과제)"]

    RAW --> CLEAN
    CLEAN --> SCORE
    PROD -->|"run_id/threshold 조회"| SCORE
    VALIDP -->|"기준 구간 재채점"| SCORE
    SCORE --> LABELFREE
    SCORE --> LABELED
    LABELFREE --> REPORT
    LABELED --> REPORT
    REPORT --> MLFRUN
    REPORT --> RULES
    RULES --> DECIDE
    DECIDE -->|"안정"| N1["추천: none"]
    DECIDE -->|"입력 분포 변화"| N2["추천: recalibrate"]
    DECIDE -->|"관계 변화"| N3["추천: retrain"]
    DECIDE -->|"파이프라인 버그"| N4["추천: block"]
    N1 --> HUMAN
    N2 --> HUMAN
    N3 --> HUMAN
    N4 --> HUMAN
    REPORT --> DASH
    MLFRUN --> DASH

    style TRIGGER fill:#ffe,stroke:#aa8
    style MON fill:#eef,stroke:#88a
```

**실제 실행 결과 (2026-08-26, run `9b9648a3...`)**: 스코어 PSI 0.0128, AUPRC
상대 하락률 -0.0451(개선) → 판정 "안정", 추천 "none". 재학습·재보정 모두
실행하지 않았다. 근거는 `docs/decision-log.md` 참고.
