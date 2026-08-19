"""지표 규약.

주지표는 TPR@FPR5%. `accuracy` 는 계산하지 않는다
(사기 비율이 1% 남짓이라 전부 정상으로 찍어도 99% 가 나오므로 무의미).

이 모듈은 mlflow / pandas 에 의존하지 않는다. 지표 정의를 추적 도구와 분리해
합성 데이터만으로 단위 테스트할 수 있게 하기 위함이다.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_curve

logger = logging.getLogger(__name__)

# 규약: sklearn `roc_curve` 의 기본값은 drop_intermediate=True 로, 곡선에 보이지
# 않을 "suboptimal" 임계값을 미리 솎아낸다. 솎인 점이 FPR 예산 안쪽의 최적점일 수
# 있으므로(직선 구간의 내부 점은 예산 제약 하에서 최적일 수 있다) 항상 False 로
# 고정한다. 라이브러리 기본값이 지표 규약을 조용히 바꾸지 못하게 하는 것이 목적.
DROP_INTERMEDIATE = False


@dataclass(frozen=True)
class OperatingPoint:
    """ROC 곡선 위에서 실제로 운영하기로 정한 한 점.

    임계값은 정하는 값이 아니라 FPR 예산으로부터 역산되는 값이다.
    """

    tpr: float
    fpr: float
    threshold: float
    target_fpr: float

    @property
    def budget_utilization(self) -> float:
        """오탐 예산 소진율. 1.0 에 가까울수록 예산을 다 쓴 지점.

        이 값을 함께 남겨야 서로 다른 모델의 TPR 을 공정하게 비교할 수 있다.
        예산을 80% 만 쓴 모델의 낮은 TPR 은 성능 문제가 아닐 수 있다.
        """
        if self.target_fpr <= 0:
            return 0.0
        return self.fpr / self.target_fpr


@dataclass(frozen=True)
class AlertBreakdown:
    """특정 임계값에서의 경보 구성.

    라벨 없이 즉시 관측 가능한 양(`alerts`, `alert_rate`)과 라벨이 도착해야
    알 수 있는 양(`tp`, `fn`, `precision`)을 한 객체에 담는다. 운영 모니터링은
    앞의 것으로 먼저 경보하고 뒤의 것으로 확정한다.
    """

    threshold: float
    rows: int
    positives: int
    alerts: int
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def alert_rate(self) -> float:
        """경보율 = P(score >= threshold).

        `p * TPR + (1 - p) * FPR` 로 분해되며, 사기율 p 가 1% 남짓이라
        두 번째 항이 지배한다. 즉 경보율의 변동은 사실상 FPR 의 변동이고,
        라벨 없이 오탐 예산 이탈을 감지하는 대리 지표로 쓸 수 있다.
        """
        return self.alerts / self.rows if self.rows else 0.0

    @property
    def positive_rate(self) -> float:
        return self.positives / self.rows if self.rows else 0.0

    @property
    def precision(self) -> float:
        """경보 중 실제 사기 비율. 심사 팀이 체감하는 숫자."""
        return self.tp / self.alerts if self.alerts else 0.0

    @property
    def tpr(self) -> float:
        return self.tp / self.positives if self.positives else 0.0

    @property
    def fpr(self) -> float:
        negatives = self.rows - self.positives
        return self.fp / negatives if negatives else 0.0


def tpr_at_fpr(
    y_true: Sequence[int],
    y_score: Sequence[float],
    target_fpr: float,
    drop_intermediate: bool = DROP_INTERMEDIATE,
) -> OperatingPoint:
    """FPR 이 예산 이하인 지점 중 달성 가능한 최대 TPR 을 찾는다.

    선형 보간을 하지 않는다. ROC 곡선은 유한한 점의 집합이라 FPR 이 정확히
    예산과 같은 지점은 대개 존재하지 않으므로, 예산을 넘지 않는 쪽을 택해
    보수적으로 측정한다. 그 대가로 예산을 다 못 쓰는데, 얼마나 못 썼는지는
    `OperatingPoint.fpr` 과 `budget_utilization` 에 남는다.

    `roc_curve` 는 항상 (FPR=0, TPR=0) 점을 포함하므로 target_fpr 이 0 이상이면
    `ValueError` 는 발생하지 않는다. 음수 예산에 대한 방어용이다.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_score, drop_intermediate=drop_intermediate)

    allowed = fpr <= target_fpr
    if not allowed.any():
        raise ValueError(f"FPR <= {target_fpr} 인 지점이 없습니다.")

    best = int(np.argmax(np.where(allowed, tpr, -np.inf)))
    return OperatingPoint(
        tpr=float(tpr[best]),
        fpr=float(fpr[best]),
        threshold=float(thresholds[best]),
        target_fpr=float(target_fpr),
    )


def alert_breakdown(
    y_true: Sequence[int], y_score: Sequence[float], threshold: float
) -> AlertBreakdown:
    """주어진 임계값에서 경보를 TP / FP / FN / TN 으로 분해한다.

    판정 규칙은 `score >= threshold` 로, `roc_curve` 가 각 임계값의 TPR/FPR 을
    계산하는 규칙과 동일하다. 동점 스코어가 있어도 두 계산이 어긋나지 않는다.

    운영에서는 이 함수를 학습 때 정한 임계값과 새 데이터로 호출한다. 라벨이
    아직 없으면 `alerts` / `alert_rate` 만 읽고, 라벨이 도착하면 나머지를 읽는다.
    """
    y_true_arr = np.asarray(y_true).astype(int)
    y_score_arr = np.asarray(y_score, dtype=float)

    if y_true_arr.shape != y_score_arr.shape:
        raise ValueError(
            f"라벨과 스코어의 길이가 다릅니다: {y_true_arr.shape} vs {y_score_arr.shape}"
        )

    alerted = y_score_arr >= threshold
    is_positive = y_true_arr == 1

    tp = int(np.count_nonzero(alerted & is_positive))
    fp = int(np.count_nonzero(alerted & ~is_positive))
    fn = int(np.count_nonzero(~alerted & is_positive))
    tn = int(np.count_nonzero(~alerted & ~is_positive))

    return AlertBreakdown(
        threshold=float(threshold),
        rows=int(y_true_arr.size),
        positives=int(np.count_nonzero(is_positive)),
        alerts=tp + fp,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
    )


def fpr_label(target_fpr: float) -> str:
    """0.05 -> 'fpr5pct'. metric 키에 예산을 박아 두어 나중에 예산이 바뀌어도
    과거 값과 섞이지 않게 한다."""
    return "fpr" + f"{target_fpr:.0%}".replace("%", "pct")


def compute_metrics(
    y_true: Sequence[int],
    y_score: Sequence[float],
    target_fpr: float,
    prefix: str = "",
    drop_intermediate: bool = DROP_INTERMEDIATE,
) -> dict[str, float]:
    """MLflow 에 그대로 넣을 수 있는 평평한 metric dict 를 만든다.

    `prefix` 는 구간 이름(`valid`, `train`)이다. 같은 run 에 여러 구간을 기록할 때
    키가 충돌하지 않게 한다.
    """
    label = fpr_label(target_fpr)
    point = tpr_at_fpr(y_true, y_score, target_fpr, drop_intermediate=drop_intermediate)
    breakdown = alert_breakdown(y_true, y_score, point.threshold)

    metrics: dict[str, float] = {
        # 주지표와 그 해석 조건
        f"tpr_at_{label}": point.tpr,
        f"achieved_fpr_at_{label}": point.fpr,
        f"threshold_at_{label}": point.threshold,
        f"budget_utilization_at_{label}": point.budget_utilization,
        # 보조지표
        "auprc": float(average_precision_score(y_true, y_score)),
        # 라벨 없이 관측 가능한 양 — 7주차 모니터링의 1차 경보 기준선
        "alert_rate": breakdown.alert_rate,
        "alert_count": float(breakdown.alerts),
        # 라벨이 있어야 아는 양 — 심사 큐 환산
        "tp": float(breakdown.tp),
        "fp": float(breakdown.fp),
        "fn": float(breakdown.fn),
        "precision_at_threshold": breakdown.precision,
        # 구간 자체의 성질 (구간 간 비교의 전제)
        "rows": float(breakdown.rows),
        "positive_rate": breakdown.positive_rate,
    }

    # 규약을 "정했다"가 아니라 "측정했다"로 남기기 위해, sklearn 기본값으로
    # 계산했을 때 TPR 이 얼마나 손해였는지를 매 실행 기록한다. 0 이면 이 데이터에서
    # 기본값이 무해했다는 뜻이고, 양수면 규약이 실제로 값을 지켜냈다는 뜻이다.
    default_point = tpr_at_fpr(y_true, y_score, target_fpr, drop_intermediate=True)
    metrics["drop_intermediate_tpr_gain"] = point.tpr - default_point.tpr

    prefixed = {f"{prefix}_{k}" if prefix else k: v for k, v in metrics.items()}
    return drop_non_finite(prefixed)


def drop_non_finite(metrics: dict[str, Any]) -> dict[str, float]:
    """MLflow 에 넣을 수 없는 inf / nan 을 걸러낸다.

    `roc_curve` 의 첫 임계값은 inf 라, 예산 안에 (0,0) 밖에 없는 퇴화 상황에서
    threshold 가 inf 가 될 수 있다.
    """
    clean: dict[str, float] = {}
    for key, value in metrics.items():
        numeric = float(value)
        if math.isfinite(numeric):
            clean[key] = numeric
        else:
            logger.warning("유한하지 않은 값이라 기록에서 제외: %s=%s", key, numeric)
    return clean
