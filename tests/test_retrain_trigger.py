"""판정표(docs/decision-rules.md) 단위 테스트 (합성 리포트 사용 — MLflow/실제 run 불필요).

conf/config.yaml 의 monitoring.* 임계값을 실제로 로드해서 쓴다 — 테스트와
코드가 같은 숫자를 보게 하기 위함(tests/test_preprocess.py 의 fixture 패턴과 동일).
"""

from __future__ import annotations

import pytest

from src.config import load_config
from src.retrain_trigger import auprc_relative_drop, classify


@pytest.fixture(scope="module")
def mon_cfg() -> dict:
    return load_config()["monitoring"]


def make_report(psi: float, auprc: float) -> dict:
    return {
        "label_free": {"score_psi": psi},
        "label_based": {"month7_auprc": auprc},
    }


BASELINE_AUPRC = 0.1541


# --- auprc_relative_drop -----------------------------------------------------


def test_relative_drop_is_negative_when_auprc_improves():
    drop = auprc_relative_drop(BASELINE_AUPRC, BASELINE_AUPRC * 1.1)

    assert drop < 0


def test_relative_drop_is_positive_when_auprc_worsens():
    drop = auprc_relative_drop(BASELINE_AUPRC, BASELINE_AUPRC * 0.5)

    assert drop == pytest.approx(0.5)


def test_relative_drop_rejects_non_positive_baseline():
    with pytest.raises(ValueError):
        auprc_relative_drop(0.0, 0.1)


# --- classify: 4가지 분류 ------------------------------------------------------


def test_pipeline_bug_overrides_every_other_signal(mon_cfg):
    """PSI/AUPRC 가 완전히 안정적이어도 pipeline_bug_detected=True 면 무조건 차단."""
    report = make_report(psi=0.0, auprc=BASELINE_AUPRC)

    decision = classify(report, BASELINE_AUPRC, mon_cfg, pipeline_bug_detected=True)

    assert decision.classification == "pipeline_bug"
    assert decision.recommendation == "block"


def test_stable_psi_and_auprc_recommends_no_action(mon_cfg):
    report = make_report(psi=0.02, auprc=BASELINE_AUPRC * 1.05)

    decision = classify(report, BASELINE_AUPRC, mon_cfg)

    assert decision.classification == "stable"
    assert decision.recommendation == "none"


def test_moderate_psi_with_stable_auprc_is_input_drift(mon_cfg):
    """관계(AUPRC)는 유지되는데 분포만 흔들리면 재보정 후보."""
    report = make_report(psi=0.15, auprc=BASELINE_AUPRC * 0.98)

    decision = classify(report, BASELINE_AUPRC, mon_cfg)

    assert decision.classification == "input_drift"
    assert decision.recommendation == "recalibrate"


def test_major_auprc_drop_alone_is_relationship_change(mon_cfg):
    """PSI 는 안정적인데 AUPRC 만 크게 떨어지면 관계 변화."""
    report = make_report(psi=0.02, auprc=BASELINE_AUPRC * 0.5)

    decision = classify(report, BASELINE_AUPRC, mon_cfg)

    assert decision.classification == "relationship_change"
    assert decision.recommendation == "retrain"


def test_major_psi_and_major_auprc_drop_is_relationship_change(mon_cfg):
    """두 신호가 함께 큰 변화를 가리키면 재보정이 아니라 재학습 쪽으로 판정."""
    report = make_report(psi=0.4, auprc=BASELINE_AUPRC * 0.5)

    decision = classify(report, BASELINE_AUPRC, mon_cfg)

    assert decision.classification == "relationship_change"
    assert decision.recommendation == "retrain"


# --- 경계값 -------------------------------------------------------------------


def test_auprc_drop_exactly_at_caution_boundary_is_not_stable(mon_cfg):
    """auprc_relative_drop_caution(0.15) 경계값은 '안정'에 포함되지 않는다 (< 비교)."""
    boundary_drop = mon_cfg["auprc_relative_drop_caution"]
    report = make_report(psi=0.15, auprc=BASELINE_AUPRC * (1 - boundary_drop))

    decision = classify(report, BASELINE_AUPRC, mon_cfg)

    # caution 경계에 정확히 걸치면 "안정"으로 흡수되지 않고 input_drift 로 분류돼야 한다.
    assert decision.classification == "input_drift"


def test_auprc_drop_exactly_at_major_boundary_triggers_retrain(mon_cfg):
    boundary_drop = mon_cfg["auprc_relative_drop_major"]
    report = make_report(psi=0.02, auprc=BASELINE_AUPRC * (1 - boundary_drop))

    decision = classify(report, BASELINE_AUPRC, mon_cfg)

    assert decision.recommendation == "retrain"
