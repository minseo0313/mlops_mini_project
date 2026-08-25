"""드리프트 지표.

라벨 없이 관측 가능한 스코어 분포 변화의 크기(PSI)와 통계적 유의성(KS)을
계산한다. `metrics.py` 와 마찬가지로 mlflow / pandas 에 의존하지 않는다 —
지표 정의를 추적 도구와 분리해 합성 데이터만으로 단위 테스트하기 위함이다.

판정 임계값(PSI 몇 이상이 "완만한/큰" 변화인가)은 여기 하드코딩하지 않는다.
`conf/config.yaml` 의 `monitoring.psi_stable_max` / `psi_moderate_max` 를
호출자가 넘겨준다 (docs/decision-rules.md 참고).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.stats import ks_2samp

# 0 비율 구간에서 log(0)/나눗셈 0 을 피하기 위한 최소 클리핑 값.
PSI_EPSILON = 1e-6


@dataclass(frozen=True)
class KsResult:
    """Kolmogorov-Smirnov 2-표본 검정 결과."""

    statistic: float
    p_value: float


def population_stability_index(
    reference: Sequence[float], current: Sequence[float], bins: int = 10
) -> float:
    """참조 분포 대비 현재 분포의 이동 크기(PSI).

    구간 경계는 참조 분포의 등빈도 분위수로 잡는다 — 이렇게 해야 참조 분포
    자신과 비교했을 때 PSI 가 항상 0에 가깝게 나온다(구간별 기대 비율이
    똑같이 나뉘므로). 현재 분포가 그 구간을 얼마나 다르게 채우는지를 잰다.

    양 끝 구간은 -inf/+inf 로 열어 두어, 현재 분포가 참조 분포의 관측
    범위를 벗어나도(완전히 새로운 스코어 영역) 에러 없이 그 구간에 포함시킨다.
    """
    reference_arr = np.asarray(reference, dtype=float)
    current_arr = np.asarray(current, dtype=float)

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(reference_arr, quantiles))
    if edges.size < 2:
        raise ValueError("참조 분포에 변동이 없어 구간을 나눌 수 없습니다.")
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(reference_arr, bins=edges)
    cur_counts, _ = np.histogram(current_arr, bins=edges)

    ref_ratio = np.clip(ref_counts / ref_counts.sum(), PSI_EPSILON, None)
    cur_ratio = np.clip(cur_counts / cur_counts.sum(), PSI_EPSILON, None)

    return float(np.sum((cur_ratio - ref_ratio) * np.log(cur_ratio / ref_ratio)))


def ks_test(reference: Sequence[float], current: Sequence[float]) -> KsResult:
    """두 분포가 통계적으로 다른지에 대한 참고 지표.

    표본이 수만 건 규모면 아주 작은 이동에도 p-value 가 유의하게 나오므로
    (docs/decision-rules.md 참고), 분류 판정은 PSI 크기를 기준으로 하고
    이 값은 방향 확인용 보조 지표로만 쓴다.
    """
    result = ks_2samp(np.asarray(reference, dtype=float), np.asarray(current, dtype=float))
    return KsResult(statistic=float(result.statistic), p_value=float(result.pvalue))


def score_distribution_summary(scores: Sequence[float]) -> dict[str, float]:
    """스코어 분포 요약. 리포트 JSON에 그대로 넣을 수 있는 평평한 dict."""
    arr = np.asarray(scores, dtype=float)
    summary = {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }
    for q in (0.05, 0.25, 0.5, 0.75, 0.95):
        summary[f"p{int(q * 100)}"] = float(np.quantile(arr, q))
    return summary


def psi_severity(psi: float, stable_max: float, moderate_max: float) -> str:
    """값 -> 심각도 라벨 ("stable" / "moderate" / "major").

    이름은 PSI 용이지만 "두 컷으로 나뉘는 3단계 심각도"라는 모양 자체는
    일반적이라, `src/retrain_trigger.py` 가 AUPRC 상대 하락률에도 같은
    함수를 재사용한다(임계값만 `auprc_relative_drop_caution` /
    `_major` 로 바꿔 넘김). 임계값을 인자로 받는다 — `conf/config.yaml`
    의 값이 유일한 권위이고, 이 함수는 그 값을 실행만 한다.
    """
    if psi < stable_max:
        return "stable"
    if psi < moderate_max:
        return "moderate"
    return "major"
