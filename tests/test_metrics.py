"""지표 규약 테스트 (합성 스코어 사용 — 모델도 실제 데이터도 필요 없음).

주지표 계산은 파이프라인 전체에서 유일하게 "정답이 수학적으로 정해진" 부분이므로,
실제 데이터가 아니라 손으로 답을 아는 케이스로 고정한다.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.config import load_config
from src.metrics import (
    DROP_INTERMEDIATE,
    alert_breakdown,
    compute_metrics,
    fpr_label,
    tpr_at_fpr,
)

TARGET_FPR = 0.05


@pytest.fixture
def perfect_scores() -> tuple[np.ndarray, np.ndarray]:
    """완전 분리 가능한 케이스: 양성이 음성보다 항상 높은 스코어."""
    y_true = np.array([0] * 100 + [1] * 10)
    y_score = np.concatenate([np.linspace(0.0, 0.4, 100), np.linspace(0.6, 1.0, 10)])
    return y_true, y_score


@pytest.fixture
def random_scores() -> tuple[np.ndarray, np.ndarray]:
    """정보가 전혀 없는 케이스: 라벨과 무관한 스코어."""
    rng = np.random.default_rng(42)
    y_true = np.array([0] * 9900 + [1] * 100)
    y_score = rng.random(10000)
    return y_true, y_score


# --- 주지표: 경계 케이스 --------------------------------------------------


def test_perfect_separation_reaches_full_tpr(perfect_scores):
    y_true, y_score = perfect_scores

    point = tpr_at_fpr(y_true, y_score, TARGET_FPR)

    assert point.tpr == 1.0
    assert point.fpr == 0.0  # 오탐 없이 전부 잡음


def test_random_scores_land_near_the_budget(random_scores):
    """무작위 분류기의 TPR 은 FPR 과 같아진다 (ROC 대각선)."""
    y_true, y_score = random_scores

    point = tpr_at_fpr(y_true, y_score, TARGET_FPR)

    assert point.tpr == pytest.approx(TARGET_FPR, abs=0.05)


@pytest.mark.parametrize("target_fpr", [0.001, 0.01, 0.05, 0.1, 0.5])
def test_never_exceeds_the_budget(random_scores, target_fpr):
    """보간하지 않는다는 규약의 핵심: 달성 FPR 이 예산을 넘지 않는다."""
    y_true, y_score = random_scores

    point = tpr_at_fpr(y_true, y_score, target_fpr)

    assert point.fpr <= target_fpr


def test_budget_utilization_is_the_ratio_actually_used(random_scores):
    y_true, y_score = random_scores

    point = tpr_at_fpr(y_true, y_score, TARGET_FPR)

    assert point.budget_utilization == pytest.approx(point.fpr / TARGET_FPR)
    assert point.budget_utilization <= 1.0


def test_larger_budget_never_lowers_tpr(random_scores):
    """예산을 늘리면 TPR 은 단조 비감소여야 한다."""
    y_true, y_score = random_scores

    tprs = [tpr_at_fpr(y_true, y_score, b).tpr for b in [0.01, 0.05, 0.1, 0.5]]

    assert tprs == sorted(tprs)


def test_negative_budget_raises(random_scores):
    """FPR=0 지점은 항상 존재하므로 음수 예산에서만 발생하는 방어 경로."""
    y_true, y_score = random_scores

    with pytest.raises(ValueError, match="지점이 없습니다"):
        tpr_at_fpr(y_true, y_score, -0.1)


def test_threshold_is_an_observed_score_not_an_interpolated_value(random_scores):
    """임계값은 역산된 값이지 만들어낸 값이 아니다 — 실제 스코어 중 하나여야 한다."""
    y_true, y_score = random_scores

    point = tpr_at_fpr(y_true, y_score, TARGET_FPR)

    assert point.threshold in set(y_score.tolist())


# --- drop_intermediate 규약 ------------------------------------------------


def test_default_is_false():
    """라이브러리 기본값(True)을 그대로 쓰지 않는다는 규약."""
    assert DROP_INTERMEDIATE is False


def test_sklearn_default_can_lose_tpr_inside_the_budget():
    """`drop_intermediate=True` 가 예산 안쪽의 최적점을 솎아낼 수 있음을 보인다.

    각 스코어마다 양성 1건 + 음성 1건이 동점으로 묶이면 ROC 가 정확히 대각선이
    되고, 내부 점들은 2차 차분이 0 이라 전부 제거된다. 양끝과 첫 스텝만 남으므로
    예산(50%) 안에서 고를 수 있는 점이 첫 스텝 하나로 줄어든다.
    """
    scores = np.repeat(np.linspace(1.0, 0.0, 20), 2)
    y_true = np.tile([1, 0], 20)

    kept = tpr_at_fpr(y_true, scores, 0.5, drop_intermediate=False)
    dropped = tpr_at_fpr(y_true, scores, 0.5, drop_intermediate=True)

    assert kept.tpr == 0.5  # 예산을 정확히 다 쓴 대각선 위의 점
    assert dropped.tpr == 0.05  # 첫 스텝밖에 남지 않음 — TPR 이 10분의 1
    assert kept.fpr <= 0.5 and dropped.fpr <= 0.5  # 둘 다 예산은 지킴


def test_drop_intermediate_never_helps(random_scores):
    """규약이 손해를 볼 수는 없다 — 점을 더 보는 쪽이 항상 같거나 낫다."""
    y_true, y_score = random_scores

    kept = tpr_at_fpr(y_true, y_score, TARGET_FPR, drop_intermediate=False)
    dropped = tpr_at_fpr(y_true, y_score, TARGET_FPR, drop_intermediate=True)

    assert kept.tpr >= dropped.tpr
    assert kept.fpr <= TARGET_FPR and dropped.fpr <= TARGET_FPR


# --- 경보 분해 -------------------------------------------------------------


def test_breakdown_reproduces_the_operating_point(random_scores):
    """서로 다른 두 계산(roc_curve vs 직접 카운트)이 같은 점을 가리켜야 한다.

    동점 스코어가 있어도 어긋나지 않는지를 보는 것이 진짜 목적이다.
    """
    y_true, y_score = random_scores
    point = tpr_at_fpr(y_true, y_score, TARGET_FPR)

    breakdown = alert_breakdown(y_true, y_score, point.threshold)

    assert breakdown.tpr == pytest.approx(point.tpr)
    assert breakdown.fpr == pytest.approx(point.fpr)


def test_confusion_counts_are_exhaustive(random_scores):
    y_true, y_score = random_scores

    breakdown = alert_breakdown(y_true, y_score, 0.5)

    assert breakdown.tp + breakdown.fn == breakdown.positives
    assert breakdown.fp + breakdown.tn == breakdown.rows - breakdown.positives
    assert breakdown.tp + breakdown.fp + breakdown.fn + breakdown.tn == breakdown.rows
    assert breakdown.alerts == breakdown.tp + breakdown.fp


def test_alert_rate_decomposes_into_tpr_and_fpr(random_scores):
    """경보율 = p*TPR + (1-p)*FPR.

    이 항등식이 성립하기 때문에 사기율 p 가 작을 때 경보율을 FPR 의 대리 지표로
    쓸 수 있다. 라벨 없이 볼 수 있는 유일한 오탐 신호라 모니터링의 근거가 된다.
    """
    y_true, y_score = random_scores
    breakdown = alert_breakdown(y_true, y_score, 0.5)

    p = breakdown.positive_rate
    expected = p * breakdown.tpr + (1 - p) * breakdown.fpr

    assert breakdown.alert_rate == pytest.approx(expected)


def test_fraud_rate_term_is_negligible_at_low_prevalence(random_scores):
    """사기율이 1% 수준이면 경보율 변동은 사실상 FPR 변동이다."""
    y_true, y_score = random_scores
    breakdown = alert_breakdown(y_true, y_score, 0.5)

    p = breakdown.positive_rate
    fraud_term = p * breakdown.tpr
    normal_term = (1 - p) * breakdown.fpr

    assert p < 0.02
    assert fraud_term < normal_term * 0.1


def test_threshold_above_every_score_produces_no_alerts(random_scores):
    y_true, y_score = random_scores

    breakdown = alert_breakdown(y_true, y_score, 2.0)

    assert breakdown.alerts == 0
    assert breakdown.alert_rate == 0.0
    assert breakdown.precision == 0.0  # 0 나눗셈이 아니라 0 이어야 한다


def test_mismatched_lengths_fail_loudly():
    with pytest.raises(ValueError, match="길이가 다릅니다"):
        alert_breakdown([0, 1, 0], [0.1, 0.2], 0.5)


# --- MLflow 로 넘어가는 형태 ------------------------------------------------


def test_metric_keys_are_prefixed_by_split(random_scores):
    y_true, y_score = random_scores

    metrics = compute_metrics(y_true, y_score, TARGET_FPR, prefix="valid")

    assert all(k.startswith("valid_") for k in metrics)
    assert "valid_tpr_at_fpr5pct" in metrics
    assert "valid_alert_rate" in metrics


def test_metric_keys_carry_the_budget():
    assert fpr_label(0.05) == "fpr5pct"
    assert fpr_label(0.01) == "fpr1pct"


def test_two_splits_do_not_collide(random_scores):
    y_true, y_score = random_scores

    train = compute_metrics(y_true, y_score, TARGET_FPR, prefix="train")
    valid = compute_metrics(y_true, y_score, TARGET_FPR, prefix="valid")

    assert set(train).isdisjoint(set(valid))


def test_accuracy_is_never_computed(random_scores):
    """규약: accuracy 는 기록하지 않는다 (전부 정상으로 찍어도 99%)."""
    y_true, y_score = random_scores

    metrics = compute_metrics(y_true, y_score, TARGET_FPR, prefix="valid")

    assert not any("accuracy" in k for k in metrics)


def test_all_values_are_finite_floats(random_scores):
    """MLflow 는 inf / nan 을 받지 못한다."""
    y_true, y_score = random_scores

    metrics = compute_metrics(y_true, y_score, TARGET_FPR, prefix="valid")

    assert all(isinstance(v, float) and np.isfinite(v) for v in metrics.values())


def test_degenerate_case_drops_infinite_threshold():
    """예산 안에 원점밖에 없으면 threshold 가 inf 가 되는데, 기록에서 빠져야 한다.

    최고 스코어가 음성이라 첫 스텝에서 이미 FPR 50% 를 찍으므로, 예산 10% 안에는
    "아무것도 경보하지 않는다" 는 점만 남는다.
    """
    y_true = np.array([0, 1, 0])
    y_score = np.array([0.9, 0.5, 0.1])

    metrics = compute_metrics(y_true, y_score, 0.1, prefix="valid")

    assert "valid_threshold_at_fpr10pct" not in metrics  # inf 라 제외됨
    assert metrics["valid_tpr_at_fpr10pct"] == 0.0
    assert metrics["valid_alert_count"] == 0.0


# --- 설정과의 정합 ---------------------------------------------------------


def test_config_matches_the_module_default():
    """config 와 코드 기본값이 갈라지지 않게 고정한다."""
    eval_cfg = load_config()["evaluate"]

    assert eval_cfg["roc_drop_intermediate"] is DROP_INTERMEDIATE
    assert eval_cfg["target_fpr"] == TARGET_FPR
