"""실제 전처리 산출물(train.parquet / valid.parquet) 검증.

`python src/preprocess.py` 를 먼저 돌려야 한다. parquet 이 없으면 skip 한다.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import load_config, resolve_path

CONFIG = load_config()
DATA_CFG = CONFIG["data"]
SPLIT_CFG = CONFIG["split"]


@pytest.fixture(scope="module")
def train_df() -> pd.DataFrame:
    return _read_or_skip(CONFIG["paths"]["train_parquet"])


@pytest.fixture(scope="module")
def valid_df() -> pd.DataFrame:
    return _read_or_skip(CONFIG["paths"]["valid_parquet"])


def _read_or_skip(relative_path: str) -> pd.DataFrame:
    path = resolve_path(relative_path)
    if not path.exists():
        pytest.skip(f"{path} 없음 — 먼저 `python src/preprocess.py` 를 실행하세요")
    return pd.read_parquet(path)


@pytest.fixture(params=["train", "valid"])
def any_split(request, train_df, valid_df) -> pd.DataFrame:
    """train / valid 양쪽에 동일하게 적용되는 규칙 검증용."""
    return train_df if request.param == "train" else valid_df


# --- 컬럼 드롭 ------------------------------------------------------------


def test_dropped_columns_absent(any_split):
    for column in DATA_CFG["drop_columns"]:
        assert column not in any_split.columns


def test_expected_column_count(any_split):
    # 원본 32 컬럼 - 드롭 1 컬럼
    assert len(any_split.columns) == 32 - len(DATA_CFG["drop_columns"])


def test_target_column_present(any_split):
    assert DATA_CFG["target"] in any_split.columns


# --- -1 / 음수 → NaN ------------------------------------------------------


@pytest.mark.parametrize("column", CONFIG["data"]["missing_sentinel_neg_one"])
def test_no_sentinel_minus_one_remains(any_split, column):
    assert not (any_split[column] == -1).any(), f"{column} 에 -1 이 남아 있습니다"


@pytest.mark.parametrize("column", CONFIG["data"]["missing_sentinel_neg_one"])
def test_sentinel_columns_actually_have_nan(any_split, column):
    """치환이 실제로 일어났는지 (규칙이 no-op 이 아닌지) 확인."""
    assert any_split[column].isna().any(), f"{column} 에 NaN 이 하나도 없습니다"


@pytest.mark.parametrize("column", CONFIG["data"]["missing_if_negative"])
def test_no_negatives_remain_in_negative_to_nan_columns(any_split, column):
    assert not (any_split[column] < 0).any(), f"{column} 에 음수가 남아 있습니다"
    assert any_split[column].isna().any()


# --- 음수 유지 ------------------------------------------------------------


@pytest.mark.parametrize("column", CONFIG["data"]["keep_negative"])
def test_negative_values_preserved(any_split, column):
    assert (any_split[column] < 0).any(), f"{column} 의 음수가 사라졌습니다"


@pytest.mark.parametrize("column", CONFIG["data"]["keep_negative"])
def test_keep_negative_columns_have_no_nan(any_split, column):
    assert any_split[column].notna().all(), f"{column} 에 NaN 이 생겼습니다"


# --- category dtype -------------------------------------------------------


@pytest.mark.parametrize("column", CONFIG["data"]["categorical_columns"])
def test_categorical_dtype_persisted_through_parquet(any_split, column):
    assert isinstance(any_split[column].dtype, pd.CategoricalDtype)


@pytest.mark.parametrize("column", CONFIG["data"]["categorical_columns"])
def test_category_levels_match_across_splits(train_df, valid_df, column):
    """train / valid 의 카테고리 집합이 같아야 모델 입력이 일관된다."""
    assert list(train_df[column].cat.categories) == list(valid_df[column].cat.categories)


# --- month split ----------------------------------------------------------


def test_train_months_within_config(train_df):
    assert set(train_df[DATA_CFG["time_column"]]) <= set(SPLIT_CFG["train_months"])


def test_valid_months_within_config(valid_df):
    assert set(valid_df[DATA_CFG["time_column"]]) == set(SPLIT_CFG["valid_months"])


def test_no_month_overlap_between_splits(train_df, valid_df):
    train_months = set(train_df[DATA_CFG["time_column"]])
    valid_months = set(valid_df[DATA_CFG["time_column"]])

    assert train_months.isdisjoint(valid_months)
    assert max(train_months) < min(valid_months)  # 시간 누수 없음


def test_boundary_months_present(train_df, valid_df):
    """5월/6월 경계가 실제로 데이터에 존재하는지 (경계 검증이 공허하지 않도록)."""
    assert 5 in set(train_df[DATA_CFG["time_column"]])
    assert 6 in set(valid_df[DATA_CFG["time_column"]])


@pytest.mark.parametrize("excluded", CONFIG["split"]["excluded_months"])
def test_excluded_month_never_used(train_df, valid_df, excluded):
    assert excluded not in set(train_df[DATA_CFG["time_column"]])
    assert excluded not in set(valid_df[DATA_CFG["time_column"]])


# --- 기본 건전성 ----------------------------------------------------------


def test_splits_are_non_empty(train_df, valid_df):
    assert len(train_df) > 0
    assert len(valid_df) > 0


def test_target_is_binary_and_imbalanced(any_split):
    target = any_split[DATA_CFG["target"]]

    assert set(target.unique()) <= {0, 1}
    assert 0 < target.mean() < 0.1  # 사기 비율은 극소수여야 한다
