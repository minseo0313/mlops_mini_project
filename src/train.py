"""학습 스크립트 (독립 실행 가능).

    python src/train.py

입력 : data/processed/train.parquet 만 읽는다 (raw CSV 직접 접근 금지).
출력 : MLflow 에 params + 학습된 모델 artifact 기록.

tracking URI 는 MLFLOW_TRACKING_URI 환경변수가 config 값보다 우선한다.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

import mlflow
import mlflow.lightgbm
import pandas as pd
from lightgbm import LGBMClassifier
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

if __package__ in (None, ""):  # `python src/train.py` 직접 실행 지원
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DEFAULT_CONFIG_PATH, get_tracking_uri, load_config, resolve_path

logger = logging.getLogger(__name__)


def load_train_frame(train_path: str | Path) -> pd.DataFrame:
    """전처리 산출물만 읽는다. raw CSV 는 이 스크립트에서 절대 건드리지 않는다."""
    path = Path(train_path)
    if not path.exists():
        raise FileNotFoundError(
            f"학습 데이터를 찾을 수 없습니다: {path}\n"
            "먼저 `python src/preprocess.py` 를 실행하세요."
        )
    return pd.read_parquet(path)


def split_features_target(
    df: pd.DataFrame, target: str, exclude: Sequence[str]
) -> tuple[pd.DataFrame, pd.Series]:
    """피처 / 타깃 분리. exclude 컬럼(예: month)은 피처에서 제외한다."""
    if target not in df.columns:
        raise KeyError(f"타깃 컬럼이 없습니다: {target}")

    feature_columns = [c for c in df.columns if c != target and c not in exclude]
    return df[feature_columns], df[target]


def build_model(model_cfg: dict[str, Any]) -> LGBMClassifier:
    """LightGBM 기본 하이퍼파라미터 + 고정 random_state."""
    return LGBMClassifier(**model_cfg["params"], random_state=model_cfg["random_state"])


def collect_params(config: dict[str, Any], n_rows: int, n_features: int) -> dict[str, Any]:
    """MLflow 에 남길 파라미터: 하이퍼파라미터 + random_state + split 기준."""
    model_cfg = config["model"]
    split_cfg = config["split"]

    params: dict[str, Any] = {f"lgbm__{k}": v for k, v in model_cfg["params"].items()}
    params.update(
        {
            "model_name": model_cfg["name"],
            "random_state": model_cfg["random_state"],
            "split_strategy": split_cfg["strategy"],
            "split_time_column": config["data"]["time_column"],
            "split_train_months": split_cfg["train_months"],
            "split_valid_months": split_cfg["valid_months"],
            "split_excluded_months": split_cfg["excluded_months"],
            "train_rows": n_rows,
            "n_features": n_features,
        }
    )
    return params


def log_model(model: LGBMClassifier, artifact_path: str, signature=None):
    """MLflow 3.x 는 `name=`, 2.x 는 `artifact_path=` 를 쓴다."""
    try:
        return mlflow.lightgbm.log_model(model, name=artifact_path, signature=signature)
    except TypeError:
        return mlflow.lightgbm.log_model(
            model, artifact_path=artifact_path, signature=signature
        )


def build_signature(model: LGBMClassifier, X_train: pd.DataFrame):
    """입출력 스키마를 학습 데이터로부터 추론한다.

    출력은 `predict_proba` 의 양성 클래스 확률 하나로 잡는다. 이 모델은
    서빙에서도 evaluate 에서도 `predict_proba(X)[:, 1]` 만 쓰기 때문에,
    pyfunc 기본 `predict()`(클래스 라벨)가 아니라 실제로 쓰는 출력에 맞춘다.

    category dtype 컬럼(`payment_type` 등)은 MLflow 가 자동으로 `string`
    타입 스키마로 추론한다 — 별도 캐스팅이 필요 없다.
    """
    y_score = model.predict_proba(X_train)[:, 1]
    return infer_signature(X_train, y_score)


def register_model(
    run_id: str, artifact_path: str, registered_model_name: str, alias: str
) -> None:
    """run 의 모델을 레지스트리에 등록하고 alias 를 새 버전에 건다.

    alias 를 쓰는 이유: MLflow 의 stage(Production/Staging)는 구버전 API라
    최신 버전(alias)으로 "무엇이 프로덕션 모델인가"를 표현한다. 서빙 API는
    이 alias 하나만 보고 모델을 찾는다 (`serving.model_alias`).
    """
    model_uri = f"runs:/{run_id}/{artifact_path}"
    version = mlflow.register_model(model_uri=model_uri, name=registered_model_name)
    MlflowClient().set_registered_model_alias(registered_model_name, alias, version.version)
    logger.info(
        "레지스트리 등록 완료: %s v%s → alias '%s'",
        registered_model_name,
        version.version,
        alias,
    )


def main(config_path: str | None = None) -> str:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(config_path)
    mlflow_cfg = config["mlflow"]

    train_df = load_train_frame(resolve_path(config["paths"]["train_parquet"]))
    X_train, y_train = split_features_target(
        train_df,
        target=config["data"]["target"],
        exclude=config["data"]["exclude_from_features"],
    )
    logger.info(
        "학습 데이터: rows=%d, features=%d, 양성비율=%.4f",
        len(X_train),
        X_train.shape[1],
        y_train.mean(),
    )

    tracking_uri = get_tracking_uri(config)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(mlflow_cfg["experiment_name"])
    logger.info("MLflow tracking URI: %s", tracking_uri)

    model = build_model(config["model"])

    with mlflow.start_run(run_name=mlflow_cfg["run_name"]) as run:
        mlflow.log_params(collect_params(config, len(X_train), X_train.shape[1]))
        mlflow.log_artifact(str(config_path or DEFAULT_CONFIG_PATH), artifact_path="config")

        # category dtype 컬럼은 LightGBM 이 범주형으로 자동 인식한다.
        model.fit(X_train, y_train)

        signature = build_signature(model, X_train)
        log_model(model, mlflow_cfg["artifact_path"], signature=signature)
        run_id = run.info.run_id

    registered_model_name = mlflow_cfg.get("registered_model_name")
    if registered_model_name:
        register_model(
            run_id,
            mlflow_cfg["artifact_path"],
            registered_model_name,
            config["serving"]["model_alias"],
        )

    logger.info("학습 완료. run_id=%s", run_id)
    logger.info("평가: python src/evaluate.py --run-id %s", run_id)
    return run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="train.parquet 으로 LightGBM 학습 → MLflow 기록")
    parser.add_argument("--config", default=None, help="설정 파일 경로 (기본: conf/config.yaml)")
    args = parser.parse_args()
    main(args.config)
