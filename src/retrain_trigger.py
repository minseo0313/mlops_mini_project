"""7주차 — docs/decision-rules.md 의 판정표를 코드로 실행한다.

    python src/retrain_trigger.py --report reports/month7_monitoring.json

입력은 `src/monitor.py` 가 만든 리포트 JSON + `conf/config.yaml` 의
`monitoring.*` 임계값(psi_stable_max 등) + 5주차에 고정한 baseline AUPRC
(`baseline_run_id` 의 `valid_auprc` metric, MLflow에서 그대로 읽는다 — 코드에
숫자를 다시 박지 않는다).

**재학습을 실행하지 않는다.** `train.py` 를 호출하지 않고 분류와 추천만
출력한다 — 근거 없는 자동 재학습이 이번 과제가 경계하는 실패 패턴이기
때문이다(docs/decision-rules.md "하지 않기로 미리 정한 것" 참고).

exit code: 0 = 안정/재보정 검토(무해), 1 = 재학습 검토 필요(사람 확인 필요),
2 = 파이프라인 버그(차단, CI 를 실패시키기 위함).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

if __package__ in (None, ""):  # `python src/retrain_trigger.py` 직접 실행 지원
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import get_tracking_uri, load_config
from src.drift import psi_severity

EXIT_CODES = {"none": 0, "recalibrate": 0, "retrain": 1, "block": 2}


@dataclass(frozen=True)
class Decision:
    classification: str  # "stable" | "input_drift" | "relationship_change" | "pipeline_bug"
    recommendation: str  # "none" | "recalibrate" | "retrain" | "block"
    reason: str

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.recommendation]


def auprc_relative_drop(baseline_auprc: float, observed_auprc: float) -> float:
    """(baseline - 관측) / baseline. 음수면 오히려 개선됐다는 뜻."""
    if baseline_auprc <= 0:
        raise ValueError("baseline_auprc 는 0보다 커야 합니다.")
    return (baseline_auprc - observed_auprc) / baseline_auprc


def classify(
    report: dict[str, Any],
    baseline_auprc: float,
    mon_cfg: dict[str, Any],
    pipeline_bug_detected: bool = False,
) -> Decision:
    """docs/decision-rules.md 의 판정표를 그대로 코드로 옮긴 것.

    PSI 와 AUPRC 상대 하락률을 각각 3단계(stable/moderate/major)로 나누고
    (`drift.psi_severity` 재사용), 아래 우선순위로 판정한다:

    1. 파이프라인 버그 — 다른 신호와 무관하게 최우선, 단독 적용.
    2. AUPRC severity == major — PSI 와 무관하게 관계 변화(재학습 검토).
       임계값 무관 지표가 크게 떨어졌다는 건 재보정으로 가려지지 않는다.
    3. PSI stable AND AUPRC stable — 안정, 무대응.
    4. PSI != stable AND AUPRC stable — 관계는 유지되므로 입력 분포 변화(재보정 검토).
    5. 나머지(AUPRC moderate 이면서 major는 아닌 모든 경우) — 성능 신호가
       완전히 안정적이지는 않으므로 "안정"으로 흡수하지 않는다. PSI 도
       major 면 두 신호가 함께 가리키는 것으로 보아 재학습 검토, 그렇지
       않으면(PSI stable/moderate) 재보정 검토로 완화해 판정한다.
    """
    if pipeline_bug_detected:
        return Decision(
            "pipeline_bug",
            "block",
            "파이프라인 실행 중 이상(스키마 불일치/예상 밖 결측 등)이 감지됐습니다. "
            "다른 신호와 무관하게 재학습을 금지합니다 — 입력 검증을 먼저 해야 합니다.",
        )

    psi = report["label_free"]["score_psi"]
    observed_auprc = report["label_based"]["month7_auprc"]
    drop = auprc_relative_drop(baseline_auprc, observed_auprc)

    psi_band = psi_severity(psi, mon_cfg["psi_stable_max"], mon_cfg["psi_moderate_max"])
    auprc_band = psi_severity(
        drop, mon_cfg["auprc_relative_drop_caution"], mon_cfg["auprc_relative_drop_major"]
    )

    detail = f"PSI={psi:.4f}({psi_band}), AUPRC 상대 하락률={drop:.4f}({auprc_band})"

    if auprc_band == "major":
        return Decision(
            "relationship_change",
            "retrain",
            f"{detail} — AUPRC 가 임계값과 무관하게 크게 떨어져 재보정으로는 가려지지 "
            "않는 관계 변화로 판정. 단, month 7 데이터 자체는 재학습에 사용하지 않습니다.",
        )

    if psi_band == "stable" and auprc_band == "stable":
        return Decision("stable", "none", f"{detail} — 모두 안정 범위, 무대응, 관측 기록만 남김.")

    if psi_band != "stable" and auprc_band == "stable":
        return Decision(
            "input_drift",
            "recalibrate",
            f"{detail} — 분포는 흔들렸지만 관계(AUPRC)는 유지되므로 임계값 재보정 검토 대상.",
        )

    # 남은 경우: auprc_band == "moderate" (major 는 위에서 이미 처리됨).
    if psi_band == "major":
        return Decision(
            "relationship_change",
            "retrain",
            f"{detail} — PSI 와 AUPRC 하락이 함께 큰 변화를 가리켜, 재보정만으로는 "
            "부족하다고 보고 재학습 검토 대상으로 판정. "
            "단, month 7 데이터 자체는 재학습에 사용하지 않습니다.",
        )

    return Decision(
        "input_drift",
        "recalibrate",
        f"{detail} — AUPRC 가 완전히 안정적이지는 않아 '안정'으로 흡수하지 않되, "
        "major 수준은 아니므로 재보정 후 다음 주기 재관측을 권장.",
    )


def fetch_baseline_auprc(config: dict[str, Any], baseline_run_id: str) -> float:
    """5주차에 고정한 valid_auprc 를 다시 계산하지 않고 MLflow run에서 그대로 읽는다."""
    mlflow.set_tracking_uri(get_tracking_uri(config))
    run = MlflowClient().get_run(baseline_run_id)
    auprc = run.data.metrics.get("valid_auprc")
    if auprc is None:
        raise RuntimeError(f"run {baseline_run_id} 에 valid_auprc metric 이 없습니다.")
    return auprc


def main(report_path: str, config_path: str | None = None, pipeline_bug: bool = False) -> Decision:
    config = load_config(config_path)
    mon_cfg = config["monitoring"]

    with Path(report_path).open("r", encoding="utf-8") as f:
        report = json.load(f)

    baseline_auprc = fetch_baseline_auprc(config, report["baseline_run_id"])
    decision = classify(report, baseline_auprc, mon_cfg, pipeline_bug_detected=pipeline_bug)

    print(f"classification : {decision.classification}")
    print(f"recommendation : {decision.recommendation}")
    print(f"reason         : {decision.reason}")
    return decision


if __name__ == "__main__":
    # Windows 콘솔 기본 코드페이지(cp949)는 em dash(—) 를 인코딩하지 못한다.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="decision-rules.md 판정표 실행 (재학습은 실행하지 않음)")
    parser.add_argument("--report", default="reports/month7_monitoring.json", help="src/monitor.py 출력 리포트 경로")
    parser.add_argument("--config", default=None, help="설정 파일 경로 (기본: conf/config.yaml)")
    parser.add_argument(
        "--pipeline-bug",
        action="store_true",
        help="파이프라인 이상을 사람이 이미 확인한 경우 명시적으로 표시 (자동 감지가 아님)",
    )
    args = parser.parse_args()
    result = main(args.report, args.config, pipeline_bug=args.pipeline_bug)
    sys.exit(result.exit_code)
