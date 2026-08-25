"""드리프트 지표 테스트 (합성 분포 사용 — 모델도 실제 데이터도 필요 없음).

`tests/test_metrics.py` 와 동일하게, 정답을 손으로 아는 케이스로 고정한다.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.drift import (
    ks_test,
    population_stability_index,
    psi_severity,
    score_distribution_summary,
)


@pytest.fixture
def reference_scores() -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.uniform(0.0, 1.0, size=5000)


# --- PSI ------------------------------------------------------------------


def test_identical_distribution_has_near_zero_psi(reference_scores):
    """참조 분포와 자기 자신을 비교하면 PSI 는 0에 가까워야 한다."""
    psi = population_stability_index(reference_scores, reference_scores, bins=10)

    assert psi == pytest.approx(0.0, abs=1e-6)


def test_large_shift_produces_major_psi(reference_scores):
    """분포 전체가 크게 이동하면 PSI 가 큰 폭으로 올라가야 한다."""
    shifted = reference_scores + 0.5

    psi = population_stability_index(reference_scores, shifted, bins=10)

    assert psi > 0.25


def test_small_shift_produces_smaller_psi_than_large_shift(reference_scores):
    """이동 폭이 클수록 PSI 도 커야 한다 (단조성 확인)."""
    small_shift = reference_scores + 0.02
    large_shift = reference_scores + 0.5

    psi_small = population_stability_index(reference_scores, small_shift, bins=10)
    psi_large = population_stability_index(reference_scores, large_shift, bins=10)

    assert psi_small < psi_large


def test_current_values_outside_reference_range_do_not_raise(reference_scores):
    """참조 분포 범위를 완전히 벗어난 현재 분포도 에러 없이 계산돼야 한다
    (양 끝 구간이 -inf/+inf 로 열려 있으므로)."""
    far_outside = np.full(1000, 100.0)

    psi = population_stability_index(reference_scores, far_outside, bins=10)

    assert psi > 0


def test_constant_reference_raises():
    """참조 분포에 변동이 전혀 없으면 구간을 나눌 수 없어 실패해야 한다."""
    constant = np.zeros(100)

    with pytest.raises(ValueError):
        population_stability_index(constant, constant, bins=10)


# --- KS ---------------------------------------------------------------------


def test_ks_statistic_is_near_zero_for_identical_distributions(reference_scores):
    result = ks_test(reference_scores, reference_scores)

    assert result.statistic == pytest.approx(0.0, abs=1e-9)


def test_ks_statistic_is_large_for_disjoint_distributions(reference_scores):
    disjoint = reference_scores + 10.0

    result = ks_test(reference_scores, disjoint)

    assert result.statistic == pytest.approx(1.0)
    assert result.p_value < 0.01


# --- score_distribution_summary ---------------------------------------------


def test_score_distribution_summary_reports_expected_keys(reference_scores):
    summary = score_distribution_summary(reference_scores)

    assert set(summary) == {"mean", "std", "min", "max", "p5", "p25", "p50", "p75", "p95"}
    assert summary["min"] <= summary["p50"] <= summary["max"]


# --- psi_severity -------------------------------------------------------------


@pytest.mark.parametrize(
    "psi, expected",
    [
        (0.0, "stable"),
        (0.099, "stable"),
        (0.10, "moderate"),
        (0.24, "moderate"),
        (0.25, "major"),
        (1.0, "major"),
    ],
)
def test_psi_severity_boundaries(psi, expected):
    """conf/config.yaml 의 monitoring.psi_stable_max=0.10 / psi_moderate_max=0.25 경계값."""
    assert psi_severity(psi, stable_max=0.10, moderate_max=0.25) == expected
