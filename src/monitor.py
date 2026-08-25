"""7주차 — month 7 홀드아웃 관측 스크립트 (독립 실행, 최초 1회 해제 목적).

    python src/monitor.py

`conf/config.yaml` 의 `split.excluded_months`(=[7])는 이 스크립트가 건드리지
않는다. `preprocess.py` / `train.py` 는 여전히 month 7 을 거부한다(기본값 =
차단). 이 스크립트는 그 규칙과 별도로, raw CSV 에서 month 7 만 직접 읽어
"운영에 실제로 배치돼 있었다면 어떻게 보였을까"를 사후 관측한다. 어떤
parquet 도 다시 쓰지 않고 모델도 재학습하지 않는다 — month 7 을 재학습에
쓰지 않는다는 규약(docs/decision-rules.md)은 이 스크립트가 오직 읽고
기록만 한다는 사실로 구조적으로 지켜진다.

라벨 없이 보는 1차 지표(스코어 PSI/KS, 고정 임계값 경보율)와 라벨 도착 후
확정하는 2차 지표(TPR@FPR5%, AUPRC, 재보정 threshold)를 한 번에 계산해
`reports/month7_monitoring.json` 에 남기고, 같은 MLflow 실험에 별도 run으로
기록한다. **판정(원인 분류/대응)은 이 스크립트가 하지 않는다** —
`src/retrain_trigger.py` 의 몫이다. 관측과 판정을 분리해 "숫자를 만드는
사람"과 "규칙을 적용하는 사람"이 같은 실행에서 뒤섞이지 않게 한다.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

if __package__ in (None, ""):  # `python src/monitor.py` 직접 실행 지원
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.api import resolve_serving_run_id
from src.config import get_tracking_uri, load_config, resolve_path
from src.drift import ks_test, population_stability_index, score_distribution_summary
from src.evaluate import align_features, load_model
from src.metrics import alert_breakdown, compute_metrics, tpr_at_fpr
from src.preprocess import clean, load_raw, split_by_month

logger = logging.getLogger(__name__)


def git_commit_sha() -> str | None:
    """리포트에 남길 커밋 SHA. 실패해도 관측 자체는 계속돼야 하므로 None 허용."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except Exception:
        logger.warning("git commit SHA 를 확인하지 못했습니다.")
        return None


def load_holdout_month(config: dict[str, Any]) -> pd.DataFrame:
    """raw CSV 전체를 `clean()` 한 뒤 holdout_month 만 추출한다.

    `preprocess.py` 와 동일한 함수를 그대로 재사용한다 — 여기서 새 전처리
    경로를 만들면 그 자체가 이번 관측의 신뢰도를 해친다(train/serve/monitor
    skew). `split_by_month` 를 train_months=[] 로 호출해 month 7 프레임만
    뽑아낸다(기존 함수 재사용, 새 분기 로직을 추가하지 않음).
    """
    data_cfg = config["data"]
    raw_path = resolve_path(config["paths"]["raw_csv"])
    raw = load_raw(raw_path)
    cleaned = clean(raw, data_cfg)

    holdout_month = config["monitoring"]["holdout_month"]
    _, holdout = split_by_month(
        cleaned, data_cfg["time_column"], train_months=[], valid_months=[holdout_month]
    )
    if holdout.empty:
        raise ValueError(f"month {holdout_month} 데이터가 비어 있습니다 — raw CSV 를 확인하세요.")
    return holdout


def score_frame(model: Any, df: pd.DataFrame, data_cfg: dict[str, Any]) -> tuple[pd.Series, Any]:
    """모델과 동일한 피처 정렬(`evaluate.align_features`)로 (정답, 예측확률)을 만든다."""
    X = align_features(model, df, data_cfg["target"], data_cfg["exclude_from_features"])
    y = df[data_cfg["target"]]
    return y, model.predict_proba(X)[:, 1]


def build_report(
    config: dict[str, Any],
    baseline_run_id: str,
    model_version: str,
    reference_scores: Any,
    holdout_y: pd.Series,
    holdout_scores: Any,
    fixed_threshold: float,
) -> dict[str, Any]:
    """관측 결과를 판정 로직이 그대로 소비할 수 있는 flat-ish dict 로 조립한다."""
    mon_cfg = config["monitoring"]
    target_fpr = config["evaluate"]["target_fpr"]

    psi = population_stability_index(reference_scores, holdout_scores, bins=mon_cfg["psi_bins"])
    ks = ks_test(reference_scores, holdout_scores)

    # 고정 임계값을 그대로 적용했을 때 실제로 무엇을 잡고 무엇을 놓쳤는가.
    fixed = alert_breakdown(holdout_y, holdout_scores, fixed_threshold)

    # month 7 자체로 재보정했다면 어떤 컷이 나왔을까 (재학습 없이, 임계값만).
    recalibrated_point = tpr_at_fpr(holdout_y, holdout_scores, target_fpr)
    recalibrated = alert_breakdown(holdout_y, holdout_scores, recalibrated_point.threshold)

    # AUPRC 등 임계값 무관 지표 + 재보정 지표 전체를 기존 함수로 한 번 더 확보.
    holdout_metrics = compute_metrics(holdout_y, holdout_scores, target_fpr=target_fpr, prefix="month7")

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit_sha(),
        "baseline_run_id": baseline_run_id,
        "model_version": model_version,
        "holdout_month": mon_cfg["holdout_month"],
        "rows": int(len(holdout_y)),
        "positive_rate": float(holdout_y.mean()),
        "label_free": {
            "reference_split": mon_cfg["reference_split"],
            "score_psi": psi,
            "ks_statistic": ks.statistic,
            "ks_p_value": ks.p_value,
            "reference_score_summary": score_distribution_summary(reference_scores),
            "holdout_score_summary": score_distribution_summary(holdout_scores),
            "fixed_threshold": float(fixed_threshold),
            "fixed_threshold_alert_rate": fixed.alert_rate,
            "fixed_threshold_alert_count": fixed.alerts,
        },
        "label_based": {
            **holdout_metrics,
            "fixed_threshold_tpr": fixed.tpr,
            "fixed_threshold_fpr": fixed.fpr,
            "fixed_threshold_precision": fixed.precision,
            "recalibrated_threshold": recalibrated_point.threshold,
            "recalibrated_tpr": recalibrated_point.tpr,
            "recalibrated_fpr": recalibrated_point.fpr,
            "recalibrated_alert_rate": recalibrated.alert_rate,
            "recalibrated_alert_count": recalibrated.alerts,
            "threshold_shift": recalibrated_point.threshold - float(fixed_threshold),
            "alert_count_shift": recalibrated.alerts - fixed.alerts,
        },
    }


def save_report(report: dict[str, Any], report_dir: Path) -> Path:
    report_dir.mkdir(parents=True, exist_ok=True)
    out_path = report_dir / "month7_monitoring.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return out_path


def log_to_mlflow(config: dict[str, Any], baseline_run_id: str, report: dict[str, Any]) -> str:
    """같은 실험에 별도 관측 run으로 기록한다 (기존 학습 run 은 건드리지 않음)."""
    mlflow_cfg = config["mlflow"]
    mlflow.set_tracking_uri(get_tracking_uri(config))
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    flat_metrics: dict[str, float] = {}
    for section in ("label_free", "label_based"):
        for key, value in report[section].items():
            if isinstance(value, (int, float)):
                flat_metrics[f"{section}_{key}"] = float(value)

    run_name = f"month{report['holdout_month']}-monitoring-{report['generated_at'][:10]}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(
            {
                "stage": "monitoring",
                "holdout_month": str(report["holdout_month"]),
                "parent_run_id": baseline_run_id,
                "git_commit": report.get("git_commit") or "unknown",
            }
        )
        mlflow.log_metrics(flat_metrics)
        mlflow.log_dict(report, "month7_monitoring.json")
        return run.info.run_id


def main(config_path: str | None = None) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(config_path)
    data_cfg = config["data"]
    mon_cfg = config["monitoring"]

    tracking_uri = get_tracking_uri(config)
    mlflow.set_tracking_uri(tracking_uri)
    logger.info("MLflow tracking URI: %s", tracking_uri)

    baseline_run_id, model_version = resolve_serving_run_id(config)
    model = load_model(baseline_run_id, config["mlflow"]["artifact_path"])
    logger.info("서빙 모델과 동일한 모델 로드 완료: run_id=%s, model_version=%s", baseline_run_id, model_version)

    run = MlflowClient().get_run(baseline_run_id)
    threshold_metric = config["serving"]["threshold_metric"]
    fixed_threshold = run.data.metrics.get(threshold_metric)
    if fixed_threshold is None:
        raise RuntimeError(f"run {baseline_run_id} 에 임계값 metric '{threshold_metric}' 이 없습니다.")

    reference_split = mon_cfg["reference_split"]
    reference_path = resolve_path(config["paths"][f"{reference_split}_parquet"])
    reference_df = pd.read_parquet(reference_path)
    _, reference_scores = score_frame(model, reference_df, data_cfg)
    logger.info("기준 구간(%s) rows=%d 재채점 완료", reference_split, len(reference_df))

    holdout_df = load_holdout_month(config)
    holdout_y, holdout_scores = score_frame(model, holdout_df, data_cfg)
    logger.info(
        "month %d rows=%d, 양성비율=%.4f", mon_cfg["holdout_month"], len(holdout_df), holdout_y.mean()
    )

    report = build_report(
        config, baseline_run_id, model_version, reference_scores, holdout_y, holdout_scores, fixed_threshold
    )

    report_dir = resolve_path(mon_cfg["report_dir"])
    out_path = save_report(report, report_dir)
    logger.info("리포트 저장: %s", out_path)

    monitoring_run_id = log_to_mlflow(config, baseline_run_id, report)
    logger.info("MLflow 관측 run 기록 완료: run_id=%s", monitoring_run_id)

    logger.info(
        "score_psi=%.4f ks_stat=%.4f fixed_tpr=%.4f recalibrated_tpr=%.4f auprc=%.4f threshold_shift=%.6f",
        report["label_free"]["score_psi"],
        report["label_free"]["ks_statistic"],
        report["label_based"]["fixed_threshold_tpr"],
        report["label_based"]["recalibrated_tpr"],
        report["label_based"]["month7_auprc"],
        report["label_based"]["threshold_shift"],
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="month 7 홀드아웃 관측 (1회성 해제, 재학습 없음)")
    parser.add_argument("--config", default=None, help="설정 파일 경로 (기본: conf/config.yaml)")
    args = parser.parse_args()
    main(args.config)
