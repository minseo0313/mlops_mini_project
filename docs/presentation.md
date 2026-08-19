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

## 7. 테스트 전략
- 함수 단위 테스트 (가짜 mini 데이터)
- 산출물 품질 테스트 (실제 parquet 계약 검증)

## 8. 한계와 다음 단계
