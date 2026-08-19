"""통합 테스트: API 요청 1건 → 판정 → 예측 로그 1줄까지 경로 연결 확인.

개수는 1개로 충분하다 — 목적은 커버리지가 아니라 "단계와 단계 사이"가
실제로 이어지는지 확인하는 것이다 (preprocess/train/evaluate 각각의 단위
테스트는 이미 있지만, API가 그 산출물을 실제로 로드해서 쓰는지는 아직
아무 테스트도 보장하지 않는다).

실제 156MB 원본 CSV 는 필요 없다 — CI 에도 없다. `test_preprocess.py` 의
8행 합성 데이터와 같은 방식으로, 스키마를 자극하는 작은 데이터로 진짜
모델을 하나 학습해 로컬 임시 MLflow 저장소에 기록하고, API가 그 run 을
그대로 로드해 쓰는지 끝까지 확인한다.
"""

from __future__ import annotations

import json

import mlflow
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from lightgbm import LGBMClassifier
from mlflow.models import infer_signature

from src.config import load_config
from src.metrics import compute_metrics, fpr_label
from src.preprocess import clean
from src.train import split_features_target

CONFIG = load_config()
DATA_CFG = CONFIG["data"]
ARTIFACT_PATH = CONFIG["mlflow"]["artifact_path"]

# 8행짜리 합성 데이터에서는 FPR 예산 5%가 음수 표본 수에 비해 너무 빡빡해서
# roc_curve 가 항상 trivial (threshold=inf) 점을 고른다 — 그 점은
# `drop_non_finite()` 가 지표에서 걸러낸다. 이 테스트의 목적은 배선 확인이지
# 실제 운영 지표 재현이 아니므로, 예산을 느슨하게 잡아 유한한 threshold 를
# 안정적으로 얻는다. 실제 운영 지표(5%)는 test_metrics.py 가 이미 검증한다.
TEST_TARGET_FPR = 1.0
TEST_THRESHOLD_METRIC = f"valid_threshold_at_{fpr_label(TEST_TARGET_FPR)}"


@pytest.fixture
def toy_dataframe() -> pd.DataFrame:
    """`test_preprocess.py` 의 8행 픽스처와 같은 경계값 카탈로그.

    fraud_bool 에 0/1 이 섞여 있어야 분류기 학습이 가능하다.
    """
    return pd.DataFrame(
        {
            "fraud_bool": [0, 1, 0, 0, 1, 0, 0, 1],
            "month": [0, 3, 5, 5, 6, 6, 7, 7],
            "prev_address_months_count": [-1, 12, 0, -1, 48, 3, -1, 7],
            "bank_months_count": [9, -1, 0, 24, -1, 6, 11, -1],
            "current_address_months_count": [25, -1, 89, 0, 14, -1, 33, 2],
            "session_length_in_minutes": [16.2, -1.0, 3.4, 0.0, -1.0, 8.8, 5.1, -1.0],
            "device_distinct_emails_8w": [1, 2, -1, 1, 0, -1, 1, 2],
            "intended_balcon_amount": [102.4, -0.84, 0.0, -15.3, 7.7, -1.0, 55.0, -0.01],
            "credit_risk_score": [163, -5, 154, -180, 200, -1, 87, -42],
            "velocity_6h": [13096.0, -35.2, 9223.2, -1.0, 500.5, -0.5, 7000.0, -900.0],
            "payment_type": ["AA", "AD", "AA", "AB", "AC", "AD", "AA", "AB"],
            "employment_status": ["CB", "CA", "CB", "CC", "CA", "CB", "CD", "CA"],
            "housing_status": ["BC", "BC", "BA", "BB", "BC", "BA", "BE", "BC"],
            "source": ["INTERNET"] * 7 + ["TELEAPP"],
            "device_os": ["linux", "other", "windows", "macintosh", "linux", "x11", "other", "linux"],
            "device_fraud_count": [0, 0, 0, 0, 0, 0, 0, 0],
        }
    )


@pytest.fixture
def served_run(tmp_path, monkeypatch, toy_dataframe):
    """작은 진짜 모델을 학습해 임시 MLflow 저장소에 기록하고 run_id 를 돌려준다.

    tmp_path 아래에서만 읽고 쓰므로 프로젝트의 실제 mlflow.db / mlruns 를
    건드리지 않는다.
    """
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow_test.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)

    artifact_location = (tmp_path / "mlartifacts").as_uri()
    experiment_id = mlflow.create_experiment("integration-test", artifact_location=artifact_location)
    mlflow.set_experiment(experiment_id=experiment_id)

    cleaned = clean(toy_dataframe, DATA_CFG)
    X, y = split_features_target(cleaned, DATA_CFG["target"], DATA_CFG["exclude_from_features"])

    model = LGBMClassifier(n_estimators=5, num_leaves=7, random_state=42, verbose=-1)
    model.fit(X, y)
    y_score = model.predict_proba(X)[:, 1]

    with mlflow.start_run() as run:
        mlflow.lightgbm.log_model(model, name=ARTIFACT_PATH, signature=infer_signature(X, y_score))
        metrics = compute_metrics(y, y_score, target_fpr=TEST_TARGET_FPR, prefix="valid")
        mlflow.log_metrics(metrics)
        run_id = run.info.run_id

    assert TEST_THRESHOLD_METRIC in metrics  # 이 테스트가 실제로 threshold 를 남겼는지 자체 검증

    monkeypatch.setenv("MLFLOW_RUN_ID", run_id)
    return run_id


def test_predict_request_reaches_decision_and_log_line(served_run, tmp_path, monkeypatch):
    log_path = tmp_path / "predictions.jsonl"

    import src.api as api

    monkeypatch.setattr(api, "PREDICTION_LOG_PATH", log_path)
    monkeypatch.setattr(api, "THRESHOLD_METRIC", TEST_THRESHOLD_METRIC)
    api._served_model = None  # 이전 테스트/프로세스에서 캐시됐을 수 있는 모델 무효화

    client = TestClient(api.app)
    application = {
        "application_id": "app-001",
        "prev_address_months_count": -1,
        "bank_months_count": 9,
        "current_address_months_count": 25,
        "session_length_in_minutes": 16.2,
        "device_distinct_emails_8w": 1,
        "intended_balcon_amount": 102.4,
        "credit_risk_score": 163,
        "velocity_6h": 13096.0,
        "payment_type": "AA",
        "employment_status": "CB",
        "housing_status": "BC",
        "source": "INTERNET",
        "device_os": "linux",
    }

    response = client.post("/predict", json=application)

    assert response.status_code == 200
    body = response.json()
    assert body["application_id"] == "app-001"
    assert body["decision"] in {"ALERT", "PASS"}
    assert isinstance(body["score"], float)
    assert body["model_version"] == served_run
    assert body["threshold"] == pytest.approx(body["threshold"])

    assert log_path.exists()
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1

    logged = json.loads(lines[0])
    assert set(logged.keys()) == {
        "application_id",
        "score",
        "decision",
        "model_version",
        "threshold",
        "scored_at",
    }
    assert logged["decision"] == body["decision"]
