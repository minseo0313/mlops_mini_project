"""대시보드용 데이터 준비 함수 (streamlit 비의존 — 단위 테스트 가능).

`dashboard/app.py` 는 이 모듈의 함수 결과를 렌더링만 한다. 판정 로직은
여기서 다시 만들지 않는다 — `src.retrain_trigger.classify()` 를 그대로
가져다 쓴다 (문서/코드/대시보드가 같은 규칙을 보게 하기 위함).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

if __package__ in (None, ""):  # `streamlit run dashboard/app.py` 직접 실행 지원
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import get_tracking_uri, resolve_path
from src.evaluate import load_model
from src.monitor import load_holdout_month, score_frame

PREDICTION_LOG_COLUMNS = ["application_id", "score", "decision", "model_version", "threshold", "scored_at"]


def load_report(report_path: str | Path) -> dict[str, Any]:
    path = Path(report_path)
    if not path.exists():
        raise FileNotFoundError(
            f"리포트를 찾을 수 없습니다: {path}\n먼저 `python src/monitor.py` 를 실행하세요."
        )
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_prediction_log(path: str | Path) -> pd.DataFrame:
    """logs/predictions.jsonl 을 읽는다. 파일이 없으면(신규 클론 등) 빈 DataFrame."""
    log_path = Path(path)
    if not log_path.exists():
        return pd.DataFrame(columns=PREDICTION_LOG_COLUMNS)

    lines = [line for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return pd.DataFrame(columns=PREDICTION_LOG_COLUMNS)
    return pd.DataFrame.from_records([json.loads(line) for line in lines])


def load_baseline_run_metrics(config: dict[str, Any], baseline_run_id: str) -> dict[str, float]:
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(get_tracking_uri(config))
    return dict(MlflowClient().get_run(baseline_run_id).data.metrics)


def load_score_arrays(config: dict[str, Any], baseline_run_id: str) -> tuple[np.ndarray, np.ndarray]:
    """month6(기준 구간) vs month7 스코어 원본 배열 — 히스토그램 오버레이용.

    raw CSV + 저장된 모델이 로컬에 있어야 한다(`src/monitor.py` 와 동일한
    전제) — 대시보드는 로컬 개발자용 도구이므로 이 제약을 허용한다.
    """
    data_cfg = config["data"]
    model = load_model(baseline_run_id, config["mlflow"]["artifact_path"])

    reference_split = config["monitoring"]["reference_split"]
    reference_path = resolve_path(config["paths"][f"{reference_split}_parquet"])
    reference_df = pd.read_parquet(reference_path)
    _, reference_scores = score_frame(model, reference_df, data_cfg)

    holdout_df = load_holdout_month(config)
    _, holdout_scores = score_frame(model, holdout_df, data_cfg)

    return np.asarray(reference_scores), np.asarray(holdout_scores)


def score_histogram_frame(
    reference_scores: Sequence[float], holdout_scores: Sequence[float], bins: int = 30
) -> pd.DataFrame:
    """두 스코어 분포를 겹쳐 그릴 수 있는 비율(proportion) 히스토그램 표.

    사기 스코어는 0 근처에 극도로 쏠려 있어 선형 구간으로 나누면 첫 칸에
    거의 다 몰린다. `log1p` 로 변환한 뒤 등간격으로 나누고, 표시용 라벨만
    원래 스코어 스케일로 되돌린다.
    """
    reference_arr = np.asarray(reference_scores, dtype=float)
    holdout_arr = np.asarray(holdout_scores, dtype=float)

    combined_max = max(reference_arr.max(), holdout_arr.max())
    log_edges = np.linspace(0.0, np.log1p(combined_max), bins + 1)

    ref_counts, _ = np.histogram(np.log1p(reference_arr), bins=log_edges)
    hold_counts, _ = np.histogram(np.log1p(holdout_arr), bins=log_edges)

    labels = [f"{np.expm1(log_edges[i]):.4f}" for i in range(bins)]
    return pd.DataFrame(
        {
            "month6 (기준)": ref_counts / ref_counts.sum(),
            "month7 (관측)": hold_counts / hold_counts.sum(),
        },
        index=pd.Index(labels, name="score >="),
    )


def alert_rate_trend(prediction_log: pd.DataFrame, window: int = 200) -> pd.DataFrame:
    """예측 로그를 시간순으로 이동 경보율(rolling alert rate)로 요약한다.

    라벨 없이 실시간으로 볼 수 있는 신호라는 걸 대시보드에서도 보여주기
    위함 — `metrics.alert_breakdown` 이 배치용이라면 이건 스트림용 근사치.
    """
    if prediction_log.empty:
        return pd.DataFrame(columns=["scored_at", "rolling_alert_rate"])

    ordered = prediction_log.sort_values("scored_at").reset_index(drop=True)
    is_alert = (ordered["decision"] == "ALERT").astype(float)
    rolling = is_alert.rolling(window=min(window, len(ordered)), min_periods=1).mean()
    return pd.DataFrame({"scored_at": ordered["scored_at"], "rolling_alert_rate": rolling})
