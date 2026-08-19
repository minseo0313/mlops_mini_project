"""평가 스크립트 (독립 실행 가능).

    python src/evaluate.py                      # 최신 학습 run 을 valid 로 평가
    python src/evaluate.py --run-id <ID>        # 특정 run 지정
    python src/evaluate.py --split both         # train / valid 를 같은 run 에 함께 기록

입력 : data/processed/{valid,train}.parquet + MLflow 에 저장된 모델 (재학습 없이 로드만).
출력 : 같은 run 에 metrics 기록. 구간 이름이 metric 키의 접두사가 된다.

주지표 TPR@FPR5%, 보조지표 AUPRC. accuracy 는 사용하지 않는다
(사기 비율이 1% 남짓이라 전부 정상으로 찍어도 99% 가 나오므로 무의미).
지표 계산 자체는 src/metrics.py 에 있고 이 파일은 조립만 한다.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import mlflow
import mlflow.lightgbm
import pandas as pd
from mlflow.tracking import MlflowClient

if __package__ in (None, ""):  # `python src/evaluate.py` 직접 실행 지원
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import get_tracking_uri, load_config, resolve_path
from src.metrics import DROP_INTERMEDIATE, compute_metrics, fpr_label

logger = logging.getLogger(__name__)

# 구간 이름 -> config.paths 의 키. 새 구간을 추가하려면 여기에만 손대면 된다.
SPLIT_PARQUET_KEYS = {
    "valid": "valid_parquet",
    "train": "train_parquet",
}


def resolve_splits(requested: str | None, config: dict[str, Any]) -> list[str]:
    """평가할 구간 목록 결정: 인자 > config `evaluate.splits` > valid."""
    if requested == "both":
        return ["valid", "train"]
    if requested:
        return [requested]

    configured = config["evaluate"].get("splits") or ["valid"]
    unknown = [s for s in configured if s not in SPLIT_PARQUET_KEYS]
    if unknown:
        raise ValueError(f"알 수 없는 구간이 설정에 있습니다: {unknown}")
    return list(configured)


def load_split_frame(split: str, paths_cfg: dict[str, Any]) -> pd.DataFrame:
    """평가할 구간의 parquet 을 읽는다. raw CSV 는 건드리지 않는다."""
    path = resolve_path(paths_cfg[SPLIT_PARQUET_KEYS[split]])
    if not path.exists():
        raise FileNotFoundError(
            f"{split} 데이터를 찾을 수 없습니다: {path}\n"
            "먼저 `python src/preprocess.py` 를 실행하세요."
        )
    return pd.read_parquet(path)


def resolve_run_id(experiment_name: str, run_id: str | None = None) -> str:
    """run_id 결정: 인자 > 환경변수 MLFLOW_RUN_ID > 실험의 최신 완료 run.

    "최신 run" 은 실행 순서에 의존하므로 CI 나 동시 실행 환경에서는 반드시
    인자로 명시해야 한다. `train.py` 가 마지막에 출력하는 명령이 그 경로다.
    """
    explicit = run_id or os.getenv("MLFLOW_RUN_ID")
    if explicit:
        return explicit

    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise RuntimeError(
            f"MLflow 실험을 찾을 수 없습니다: {experiment_name}\n"
            "먼저 `python src/train.py` 를 실행하세요."
        )

    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise RuntimeError(f"실험 '{experiment_name}' 에 완료된 run 이 없습니다.")

    resolved = runs[0].info.run_id
    logger.warning("run_id 미지정 → 최신 run 사용: %s (동시 실행 시 위험)", resolved)
    return resolved


def load_model(run_id: str, artifact_path: str):
    """저장된 모델을 불러오기만 한다 (재학습 없음)."""
    return mlflow.lightgbm.load_model(f"runs:/{run_id}/{artifact_path}")


def align_features(model, df: pd.DataFrame, target: str, exclude: Sequence[str]) -> pd.DataFrame:
    """학습 때와 동일한 컬럼 구성/순서로 맞춘다.

    권위는 모델이 기억하는 `feature_name_` 이다. 검증 데이터의 컬럼 순서가 달라도
    안전하고, 학습 피처가 없으면 조용히 넘어가지 않고 즉시 실패한다.
    """
    candidates = [c for c in df.columns if c != target and c not in exclude]
    trained_features = getattr(model, "feature_name_", None)
    if not trained_features:
        return df[candidates]

    missing = [c for c in trained_features if c not in df.columns]
    if missing:
        raise KeyError(f"평가 데이터에 학습 피처가 없습니다: {missing}")
    return df[list(trained_features)]


def score_split(model, df: pd.DataFrame, data_cfg: dict[str, Any]):
    """구간 하나에 대해 (정답, 예측확률) 을 만든다."""
    X = align_features(model, df, data_cfg["target"], data_cfg["exclude_from_features"])
    y = df[data_cfg["target"]]
    return y, model.predict_proba(X)[:, 1]


def evaluation_tags(target_fpr: float, drop_intermediate: bool, splits: Sequence[str]) -> dict[str, str]:
    """평가 규약을 run 에 남긴다.

    params 가 아니라 tag 를 쓰는 이유: 같은 run 을 다른 예산으로 다시 평가할 때
    params 는 값 변경을 거부하지만 tag 는 덮어쓸 수 있다.
    """
    return {
        "eval_target_fpr": str(target_fpr),
        "eval_roc_drop_intermediate": str(drop_intermediate),
        "eval_splits": ",".join(splits),
        "eval_primary_metric": f"valid_tpr_at_{fpr_label(target_fpr)}",
    }


def main(
    config_path: str | None = None,
    run_id: str | None = None,
    split: str | None = None,
) -> dict[str, float]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(config_path)
    mlflow_cfg = config["mlflow"]
    eval_cfg = config["evaluate"]
    data_cfg = config["data"]

    target_fpr = eval_cfg["target_fpr"]
    drop_intermediate = eval_cfg.get("roc_drop_intermediate", DROP_INTERMEDIATE)
    splits = resolve_splits(split, config)

    tracking_uri = get_tracking_uri(config)
    mlflow.set_tracking_uri(tracking_uri)
    logger.info("MLflow tracking URI: %s", tracking_uri)

    resolved_run_id = resolve_run_id(mlflow_cfg["experiment_name"], run_id)
    model = load_model(resolved_run_id, mlflow_cfg["artifact_path"])
    logger.info("모델 로드 완료 (재학습 없음): run_id=%s", resolved_run_id)

    all_metrics: dict[str, float] = {}
    for split_name in splits:
        df = load_split_frame(split_name, config["paths"])
        y_true, y_score = score_split(model, df, data_cfg)
        logger.info("%s: rows=%d, 양성비율=%.4f", split_name, len(df), y_true.mean())

        all_metrics.update(
            compute_metrics(
                y_true,
                y_score,
                target_fpr=target_fpr,
                prefix=split_name,
                drop_intermediate=drop_intermediate,
            )
        )

    with mlflow.start_run(run_id=resolved_run_id):
        mlflow.set_tags(evaluation_tags(target_fpr, drop_intermediate, splits))
        mlflow.log_metrics(all_metrics)

    for name, value in sorted(all_metrics.items()):
        logger.info("%s = %.6f", name, value)
    return all_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="저장된 모델을 로드해 구간별 지표를 기록")
    parser.add_argument("--config", default=None, help="설정 파일 경로 (기본: conf/config.yaml)")
    parser.add_argument("--run-id", default=None, help="평가할 MLflow run id (기본: 최신 run)")
    parser.add_argument(
        "--split",
        default=None,
        choices=["valid", "train", "both"],
        help="평가 구간 (기본: config 의 evaluate.splits)",
    )
    args = parser.parse_args()
    main(args.config, args.run_id, args.split)
