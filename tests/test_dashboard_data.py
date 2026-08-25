"""대시보드 데이터 준비 함수 테스트 (streamlit 불필요 — 순수 함수만 검증)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from dashboard.dashboard_data import (
    PREDICTION_LOG_COLUMNS,
    alert_rate_trend,
    load_prediction_log,
    load_report,
    score_histogram_frame,
)


# --- load_report --------------------------------------------------------------


def test_load_report_reads_json(tmp_path):
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({"holdout_month": 7}), encoding="utf-8")

    report = load_report(report_path)

    assert report == {"holdout_month": 7}


def test_load_report_missing_file_raises_with_hint(tmp_path):
    missing_path = tmp_path / "does_not_exist.json"

    with pytest.raises(FileNotFoundError, match="src/monitor.py"):
        load_report(missing_path)


# --- load_prediction_log -------------------------------------------------------


def test_load_prediction_log_missing_file_returns_empty_frame(tmp_path):
    missing_path = tmp_path / "predictions.jsonl"

    log = load_prediction_log(missing_path)

    assert log.empty
    assert list(log.columns) == PREDICTION_LOG_COLUMNS


def test_load_prediction_log_parses_jsonl_lines(tmp_path):
    log_path = tmp_path / "predictions.jsonl"
    records = [
        {"application_id": "a1", "score": 0.9, "decision": "ALERT", "model_version": "v1", "threshold": 0.04, "scored_at": "t1"},
        {"application_id": "a2", "score": 0.01, "decision": "PASS", "model_version": "v1", "threshold": 0.04, "scored_at": "t2"},
    ]
    log_path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")

    log = load_prediction_log(log_path)

    assert len(log) == 2
    assert log.iloc[0]["application_id"] == "a1"


# --- score_histogram_frame -----------------------------------------------------


def test_score_histogram_frame_columns_sum_to_one():
    reference = np.linspace(0.0, 0.1, 1000)
    holdout = np.linspace(0.0, 0.1, 800)

    frame = score_histogram_frame(reference, holdout, bins=10)

    assert frame["month6 (기준)"].sum() == pytest.approx(1.0)
    assert frame["month7 (관측)"].sum() == pytest.approx(1.0)
    assert len(frame) == 10


def test_score_histogram_frame_shifted_distribution_moves_mass_to_later_bins():
    reference = np.full(1000, 0.001)
    shifted = np.full(1000, 0.5)

    frame = score_histogram_frame(reference, shifted, bins=10)

    # 참조 분포의 질량은 앞쪽 구간에, 이동한 분포의 질량은 뒤쪽 구간에 쏠려야 한다.
    assert frame["month6 (기준)"].iloc[0] == pytest.approx(1.0)
    assert frame["month7 (관측)"].iloc[0] == pytest.approx(0.0)


# --- alert_rate_trend -----------------------------------------------------------


def test_alert_rate_trend_empty_log_returns_empty_frame():
    empty = pd.DataFrame(columns=PREDICTION_LOG_COLUMNS)

    trend = alert_rate_trend(empty)

    assert trend.empty


def test_alert_rate_trend_all_alerts_gives_rate_one():
    log = pd.DataFrame(
        {
            "scored_at": ["2026-01-01T00:00:00", "2026-01-01T00:00:01", "2026-01-01T00:00:02"],
            "decision": ["ALERT", "ALERT", "ALERT"],
        }
    )

    trend = alert_rate_trend(log, window=5)

    assert (trend["rolling_alert_rate"] == 1.0).all()
