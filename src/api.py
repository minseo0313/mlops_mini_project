"""판정 API (독립 실행 가능).

    uvicorn src.api:app --host 0.0.0.0 --port 8000

입력 : 신청서 1건 (JSON). raw CSV 와 같은 원본 피처 스키마를 그대로 받는다
       (예: `prev_address_months_count=-1` 은 "이전 주소 없음"이라는 의미).
출력 : score, decision.

전처리는 `src/preprocess.py` 의 `clean()` 을 그대로 통과시킨다 — 학습 때와
다른 전처리 코드 경로를 타면 그 자체가 train/serve skew 이기 때문이다.

매 요청마다 예측 로그 1줄을 남긴다 (공통 규약 1, 6필드).
서빙 모델과 임계값은 코드에 상수로 두지 않는다 (공통 규약 2). 해석 순서:
    1. `MLFLOW_RUN_ID` 환경변수 (명시적 override — 테스트/디버깅용)
    2. 레지스트리 alias (`serving.model_alias`, 기본 "production")
    3. 실험의 최신 FINISHED run (`evaluate.py` 의 최종 폴백과 동일)
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict

if __package__ in (None, ""):  # `python src/api.py` 직접 실행 지원
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import get_tracking_uri, load_config, resolve_path
from src.evaluate import align_features, load_model, resolve_run_id
from src.preprocess import clean

logger = logging.getLogger(__name__)

CONFIG = load_config()
_DATA_CFG = CONFIG["data"]
_SERVING_CFG = CONFIG["serving"]
THRESHOLD_METRIC = _SERVING_CFG["threshold_metric"]
MODEL_ALIAS = os.getenv("MODEL_ALIAS", _SERVING_CFG["model_alias"])
PREDICTION_LOG_PATH = resolve_path(_SERVING_CFG["prediction_log_path"])

# 데이터셋 전체에서 값이 항상 0인, 정보량 없는 컬럼(preprocess.clean 이 즉시
# 드롭한다). 신청서 스키마에서까지 클라이언트가 채워 보내게 하지 않기 위해
# 요청에 없으면 기본값을 채운다.
_ZERO_INFO_DEFAULTS = {"device_fraud_count": 0}


class ServedModel:
    """해석된 모델 + threshold + 식별자. 프로세스당 한 번만 로드해 재사용한다."""

    def __init__(self, model: Any, run_id: str, threshold: float, model_version: str):
        self.model = model
        self.run_id = run_id
        self.threshold = threshold
        self.model_version = model_version


def resolve_serving_run_id(config: dict[str, Any]) -> tuple[str, str]:
    """서빙에 쓸 (run_id, model_version 라벨)을 해석한다.

    `MLFLOW_RUN_ID` 가 없을 때만 레지스트리 alias 를 시도한다. 둘 다 실패하면
    `evaluate.resolve_run_id()` 가 최신 FINISHED run 으로 폴백한다 (그 함수
    자체도 `MLFLOW_RUN_ID` 를 다시 확인하므로 환경변수 우선순위는 그대로 지켜진다).
    """
    if not os.getenv("MLFLOW_RUN_ID"):
        registered_name = config["mlflow"].get("registered_model_name")
        if registered_name:
            try:
                version = MlflowClient().get_model_version_by_alias(registered_name, MODEL_ALIAS)
                return version.run_id, f"{registered_name}@{MODEL_ALIAS}(v{version.version})"
            except Exception:
                logger.warning(
                    "레지스트리 alias '%s'/%s 를 찾지 못해 최신 run 으로 폴백합니다.",
                    registered_name,
                    MODEL_ALIAS,
                )

    run_id = resolve_run_id(config["mlflow"]["experiment_name"])
    return run_id, run_id


def load_served_model(config: dict[str, Any] | None = None) -> ServedModel:
    config = config or CONFIG
    mlflow.set_tracking_uri(get_tracking_uri(config))

    run_id, model_version = resolve_serving_run_id(config)
    model = load_model(run_id, config["mlflow"]["artifact_path"])

    run = MlflowClient().get_run(run_id)
    threshold = run.data.metrics.get(THRESHOLD_METRIC)
    if threshold is None:
        raise RuntimeError(
            f"run {run_id} 에 임계값 metric '{THRESHOLD_METRIC}' 이 없습니다. "
            "먼저 `python src/evaluate.py` 를 실행해 threshold 를 기록하세요."
        )

    logger.info(
        "서빙 모델 로드 완료: run_id=%s, model_version=%s, threshold=%.6f",
        run_id,
        model_version,
        threshold,
    )
    return ServedModel(model=model, run_id=run_id, threshold=threshold, model_version=model_version)


class ApplicationRequest(BaseModel):
    """신청서 1건. 원본 CSV 와 같은 피처 컬럼을 그대로 받는다.

    엄격한 필드 목록을 여기 선언하지 않는 이유: 컬럼 집합의 권위는
    `conf/config.yaml` 이다 (규약을 두 곳에 선언하지 않는다). 누락된 컬럼은
    `clean()` / `align_features()` 가 즉시 `KeyError` 로 잡아낸다.
    """

    model_config = ConfigDict(extra="allow")
    application_id: str


class DecisionResponse(BaseModel):
    application_id: str
    score: float
    decision: str
    model_version: str
    threshold: float
    scored_at: str


def append_prediction_log(record: dict[str, Any], path: Path | None = None) -> None:
    """`path` 기본값을 함수 정의 시점에 바인딩하지 않는다.

    모듈 속성 기본값(`= PREDICTION_LOG_PATH`)으로 두면 테스트에서
    `monkeypatch.setattr(api, "PREDICTION_LOG_PATH", ...)` 로 갈아끼워도
    이미 바인딩된 옛 값을 계속 쓰게 된다. 호출 시점에 전역을 다시 읽어야
    갈아끼우기가 실제로 반영된다.
    """
    target = path or PREDICTION_LOG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


app = FastAPI(title="Fraud Detection 판정 API")
_served_model: ServedModel | None = None


def get_served_model() -> ServedModel:
    global _served_model
    if _served_model is None:
        _served_model = load_served_model()
    return _served_model


@app.post("/predict", response_model=DecisionResponse)
def predict(request: ApplicationRequest) -> DecisionResponse:
    served = get_served_model()

    payload = request.model_dump()
    application_id = payload.pop("application_id")
    for column, default in _ZERO_INFO_DEFAULTS.items():
        payload.setdefault(column, default)

    df = pd.DataFrame([payload])
    try:
        cleaned = clean(df, _DATA_CFG)
        X = align_features(served.model, cleaned, _DATA_CFG["target"], _DATA_CFG["exclude_from_features"])
    except KeyError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    score = float(served.model.predict_proba(X)[:, 1][0])
    decision = "ALERT" if score >= served.threshold else "PASS"

    record = {
        "application_id": application_id,
        "score": score,
        "decision": decision,
        "model_version": served.model_version,
        "threshold": served.threshold,
        "scored_at": datetime.now(timezone.utc).isoformat(),
    }
    append_prediction_log(record)

    return DecisionResponse(**record)


@app.get("/health")
def health() -> dict[str, str]:
    served = get_served_model()
    return {"status": "ok", "model_version": served.model_version, "run_id": served.run_id}
