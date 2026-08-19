"""전처리 함수 단위 테스트 (가짜 mini 데이터 사용 — 실제 CSV 불필요)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import load_config
from src.preprocess import (
    cast_categorical,
    clean,
    drop_columns,
    negatives_to_nan,
    sentinel_to_nan,
    split_by_month,
)

SENTINEL_COLUMNS = [
    "prev_address_months_count",
    "bank_months_count",
    "current_address_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
]
CATEGORICAL_COLUMNS = [
    "payment_type",
    "employment_status",
    "housing_status",
    "source",
    "device_os",
]


@pytest.fixture(scope="module")
def data_cfg() -> dict:
    return load_config()["data"]


@pytest.fixture(scope="module")
def split_cfg() -> dict:
    return load_config()["split"]


@pytest.fixture
def mini_df() -> pd.DataFrame:
    """전처리 규칙을 모두 자극하는 8행짜리 가짜 데이터.

    month 는 5/6/7 경계를 반드시 포함한다.
    sentinel 컬럼에는 -1 과 정상값(0 포함)을 섞어 둔다.
    """
    return pd.DataFrame(
        {
            "fraud_bool": [0, 1, 0, 0, 1, 0, 0, 1],
            "month": [0, 3, 5, 5, 6, 6, 7, 7],
            # -1 → NaN 대상. 0 은 유효값이므로 살아남아야 한다.
            "prev_address_months_count": [-1, 12, 0, -1, 48, 3, -1, 7],
            "bank_months_count": [9, -1, 0, 24, -1, 6, 11, -1],
            "current_address_months_count": [25, -1, 89, 0, 14, -1, 33, 2],
            "session_length_in_minutes": [16.2, -1.0, 3.4, 0.0, -1.0, 8.8, 5.1, -1.0],
            "device_distinct_emails_8w": [1, 2, -1, 1, 0, -1, 1, 2],
            # 음수 전체 → NaN 대상
            "intended_balcon_amount": [102.4, -0.84, 0.0, -15.3, 7.7, -1.0, 55.0, -0.01],
            # 음수 유지 대상 (절대 건드리지 않음)
            "credit_risk_score": [163, -5, 154, -180, 200, -1, 87, -42],
            "velocity_6h": [13096.0, -35.2, 9223.2, -1.0, 500.5, -0.5, 7000.0, -900.0],
            # category 변환 대상
            "payment_type": ["AA", "AD", "AA", "AB", "AC", "AD", "AA", "AB"],
            "employment_status": ["CB", "CA", "CB", "CC", "CA", "CB", "CD", "CA"],
            "housing_status": ["BC", "BC", "BA", "BB", "BC", "BA", "BE", "BC"],
            "source": ["INTERNET"] * 7 + ["TELEAPP"],
            "device_os": ["linux", "other", "windows", "macintosh", "linux", "x11", "other", "linux"],
            # 드롭 대상
            "device_fraud_count": [0, 0, 0, 0, 0, 0, 0, 0],
        }
    )


# --- 컬럼 드롭 ------------------------------------------------------------


def test_drops_device_fraud_count(mini_df, data_cfg):
    result = drop_columns(mini_df, data_cfg["drop_columns"])

    assert "device_fraud_count" not in result.columns
    assert "device_fraud_count" in mini_df.columns  # 원본은 그대로


def test_drop_columns_fails_loudly_on_unknown_column(mini_df):
    with pytest.raises(KeyError):
        drop_columns(mini_df, ["not_a_real_column"])


# --- -1 → NaN -------------------------------------------------------------


@pytest.mark.parametrize("column", SENTINEL_COLUMNS)
def test_sentinel_minus_one_becomes_nan_per_column(mini_df, column):
    result = sentinel_to_nan(mini_df, [column])

    was_sentinel = mini_df[column] == -1
    assert was_sentinel.any(), f"{column} 픽스처에 -1 케이스가 없습니다"
    assert result.loc[was_sentinel, column].isna().all()
    assert not (result[column] == -1).any()


@pytest.mark.parametrize("column", SENTINEL_COLUMNS)
def test_sentinel_conversion_keeps_valid_values_including_zero(mini_df, column):
    result = sentinel_to_nan(mini_df, [column])

    survivors = mini_df[column] != -1
    pd.testing.assert_series_equal(
        result.loc[survivors, column].astype(float),
        mini_df.loc[survivors, column].astype(float),
        check_names=False,
    )


def test_sentinel_conversion_only_touches_listed_columns(mini_df, data_cfg):
    result = sentinel_to_nan(mini_df, data_cfg["missing_sentinel_neg_one"])

    # intended_balcon_amount 는 이 단계 대상이 아니므로 -1.0 이 그대로 남아야 한다
    assert (result["intended_balcon_amount"] == -1.0).any()


# --- 음수 → NaN -----------------------------------------------------------


def test_intended_balcon_amount_negatives_become_nan(mini_df, data_cfg):
    result = negatives_to_nan(mini_df, data_cfg["missing_if_negative"])

    was_negative = mini_df["intended_balcon_amount"] < 0
    assert was_negative.any()
    assert result.loc[was_negative, "intended_balcon_amount"].isna().all()
    assert not (result["intended_balcon_amount"] < 0).any()


def test_intended_balcon_amount_keeps_zero_and_positive(mini_df, data_cfg):
    result = negatives_to_nan(mini_df, data_cfg["missing_if_negative"])

    kept = mini_df["intended_balcon_amount"] >= 0
    assert result.loc[kept, "intended_balcon_amount"].notna().all()
    assert (result["intended_balcon_amount"] == 0.0).any()


# --- 음수 유지 ------------------------------------------------------------


@pytest.mark.parametrize("column", ["credit_risk_score", "velocity_6h"])
def test_keep_negative_columns_are_untouched_by_full_clean(mini_df, data_cfg, column):
    result = clean(mini_df, data_cfg)

    assert (result[column] < 0).any(), f"{column} 의 음수가 사라졌습니다"
    pd.testing.assert_series_equal(
        result[column].reset_index(drop=True),
        mini_df[column].reset_index(drop=True),
        check_names=False,
    )


@pytest.mark.parametrize("column", ["credit_risk_score", "velocity_6h"])
def test_keep_negative_columns_have_no_nan(mini_df, data_cfg, column):
    result = clean(mini_df, data_cfg)

    assert result[column].notna().all()


def test_keep_negative_minus_one_survives(mini_df, data_cfg):
    """-1 은 sentinel 컬럼에서만 결측이고, 유지 컬럼에서는 실제 값이다."""
    result = clean(mini_df, data_cfg)

    assert (result["credit_risk_score"] == -1).any()
    assert (result["velocity_6h"] == -1.0).any()


# --- category dtype -------------------------------------------------------


@pytest.mark.parametrize("column", CATEGORICAL_COLUMNS)
def test_categorical_dtype_applied(mini_df, data_cfg, column):
    result = clean(mini_df, data_cfg)

    assert isinstance(result[column].dtype, pd.CategoricalDtype)
    assert str(result[column].dtype) == "category"


def test_categorical_values_are_preserved(mini_df, data_cfg):
    result = cast_categorical(mini_df, data_cfg["categorical_columns"])

    for column in data_cfg["categorical_columns"]:
        assert set(result[column].astype(str)) == set(mini_df[column].astype(str))


def test_numeric_columns_are_not_categorized(mini_df, data_cfg):
    result = clean(mini_df, data_cfg)

    for column in ["credit_risk_score", "velocity_6h", "month", "fraud_bool"]:
        assert not isinstance(result[column].dtype, pd.CategoricalDtype)


# --- month split ----------------------------------------------------------


def test_split_assigns_boundary_months_correctly(mini_df, data_cfg, split_cfg):
    train, valid = split_by_month(
        mini_df,
        data_cfg["time_column"],
        split_cfg["train_months"],
        split_cfg["valid_months"],
    )

    assert set(train["month"]) == {0, 3, 5}
    assert set(valid["month"]) == {6}
    assert train["month"].max() == 5  # 5월 경계는 train 쪽
    assert valid["month"].min() == 6  # 6월 경계는 valid 쪽


def test_split_has_no_row_overlap(mini_df, data_cfg, split_cfg):
    train, valid = split_by_month(
        mini_df,
        data_cfg["time_column"],
        split_cfg["train_months"],
        split_cfg["valid_months"],
    )

    assert set(train.index).isdisjoint(set(valid.index))
    assert set(train["month"]).isdisjoint(set(valid["month"]))


def test_split_excludes_month_seven(mini_df, data_cfg, split_cfg):
    train, valid = split_by_month(
        mini_df,
        data_cfg["time_column"],
        split_cfg["train_months"],
        split_cfg["valid_months"],
    )

    for excluded in split_cfg["excluded_months"]:
        assert excluded not in set(train["month"])
        assert excluded not in set(valid["month"])
    assert len(train) + len(valid) < len(mini_df)  # month 7 은 버려졌다


def test_split_rejects_overlapping_month_config(mini_df, data_cfg):
    with pytest.raises(ValueError, match="겹칩니다"):
        split_by_month(mini_df, data_cfg["time_column"], [0, 1, 5, 6], [6])


# --- 불변성 ---------------------------------------------------------------


def test_clean_does_not_mutate_input(mini_df, data_cfg):
    before = mini_df.copy(deep=True)

    clean(mini_df, data_cfg)

    pd.testing.assert_frame_equal(mini_df, before)
