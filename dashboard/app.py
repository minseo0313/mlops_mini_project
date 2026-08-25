"""7주차 모니터링 대시보드 (선택과제 — 로컬 전용, CI 대상 아님).

    streamlit run dashboard/app.py

`reports/month7_monitoring.json`(`src/monitor.py` 출력) + MLflow + 예측
로그를 읽어 month6(기준) vs month7(관측)을 한 화면에 보여준다. 판정
로직은 여기서 새로 만들지 않는다 — `src.retrain_trigger.classify()` 를
그대로 호출한다(문서·코드·대시보드가 같은 규칙을 보게 하기 위함).
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

if __package__ in (None, ""):  # `streamlit run dashboard/app.py` 직접 실행 지원
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dashboard.dashboard_data import (
    alert_rate_trend,
    load_prediction_log,
    load_report,
    load_score_arrays,
    score_histogram_frame,
)
from src.config import load_config, resolve_path
from src.retrain_trigger import classify, fetch_baseline_auprc

st.set_page_config(page_title="Fraud Detection — 7주차 모니터링", page_icon="📉", layout="wide")
st.title("month 7 홀드아웃 모니터링")
st.caption("판정 기준: docs/decision-rules.md · 실제 판정 근거: docs/decision-log.md")

config = load_config()
report_path = resolve_path(config["monitoring"]["report_dir"]) / "month7_monitoring.json"

try:
    report = load_report(report_path)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

baseline_run_id = report["baseline_run_id"]
baseline_auprc = fetch_baseline_auprc(config, baseline_run_id)
decision = classify(report, baseline_auprc, config["monitoring"])

auprc_delta = report["label_based"]["month7_auprc"] - baseline_auprc

col1, col2, col3, col4 = st.columns(4)
col1.metric("스코어 PSI (vs month6)", f"{report['label_free']['score_psi']:.4f}")
col2.metric(
    "AUPRC (month7)",
    f"{report['label_based']['month7_auprc']:.4f}",
    delta=f"{auprc_delta:+.4f} vs baseline {baseline_auprc:.4f}",
)
col3.metric("고정 임계값 경보율", f"{report['label_free']['fixed_threshold_alert_rate']:.2%}")
col4.metric("판정 / 추천", decision.classification, decision.recommendation)

if decision.recommendation == "none":
    st.success(decision.reason)
elif decision.recommendation == "recalibrate":
    st.warning(decision.reason)
else:
    st.error(decision.reason)

st.divider()
st.subheader("스코어 분포 — month6(기준) vs month7(관측)")
try:
    reference_scores, holdout_scores = load_score_arrays(config, baseline_run_id)
    st.bar_chart(score_histogram_frame(reference_scores, holdout_scores))
    st.caption("x축은 log1p 변환 후 등간격 구간의 하한(원래 스코어 스케일로 표시), y축은 구간별 비율.")
except FileNotFoundError as exc:
    st.warning(f"원본 CSV 또는 저장된 모델을 찾을 수 없어 히스토그램을 건너뜁니다: {exc}")

st.divider()
st.subheader("고정 임계값 vs 재보정 임계값")
lb = report["label_based"]
threshold_cols = st.columns(2)
with threshold_cols[0]:
    st.metric("고정 threshold", f"{report['label_free']['fixed_threshold']:.6f}")
    st.metric("고정 threshold 적용 TPR", f"{lb['fixed_threshold_tpr']:.4f}")
    st.metric("고정 threshold 경보 건수", f"{int(report['label_free']['fixed_threshold_alert_count'])}")
with threshold_cols[1]:
    st.metric("재보정 threshold", f"{lb['recalibrated_threshold']:.6f}", delta=f"{lb['threshold_shift']:+.6f}")
    st.metric("재보정 TPR", f"{lb['recalibrated_tpr']:.4f}")
    st.metric("재보정 경보 건수", f"{int(lb['recalibrated_alert_count'])}", delta=f"{int(lb['alert_count_shift']):+d}건")

st.divider()
st.subheader("판정 API 예측 로그 — 이동 경보율")
prediction_log_path = resolve_path(config["serving"]["prediction_log_path"])
prediction_log = load_prediction_log(prediction_log_path)
if prediction_log.empty:
    st.info(f"{prediction_log_path} 가 비어 있거나 없습니다 — 판정 API 를 먼저 호출해보세요.")
else:
    trend = alert_rate_trend(prediction_log)
    st.line_chart(trend.set_index("scored_at")["rolling_alert_rate"])
    st.dataframe(prediction_log.tail(20), use_container_width=True)

st.divider()
with st.expander("리포트 원본 JSON"):
    st.json(report)
