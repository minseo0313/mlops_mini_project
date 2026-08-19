"""전처리 스크립트 (독립 실행 가능).

    python src/preprocess.py

입력 : data/raw/Base.csv
출력 : data/processed/train.parquet, data/processed/valid.parquet

모든 변환 함수는 원본을 수정하지 않고 새 DataFrame 을 돌려준다(테스트 용이성 + 부수효과 방지).
main() 은 함수들을 조립하는 역할만 한다.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

if __package__ in (None, ""):  # `python src/preprocess.py` 직접 실행 지원
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config, resolve_path

SENTINEL_MISSING = -1

logger = logging.getLogger(__name__)


def _require_columns(df: pd.DataFrame, columns: Sequence[str], rule: str) -> None:
    """설정에 적힌 컬럼이 실제 데이터에 없으면 조용히 넘어가지 않고 즉시 실패한다."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"[{rule}] 데이터에 없는 컬럼이 설정에 있습니다: {missing}")


def load_raw(csv_path: str | Path) -> pd.DataFrame:
    """원본 CSV 로드."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"원본 CSV 를 찾을 수 없습니다: {path}\n"
            "Base.csv 를 data/raw/ 에 두고 다시 실행하세요."
        )
    return pd.read_csv(path)


def drop_columns(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """정보량이 없는 컬럼 제거 (예: device_fraud_count)."""
    _require_columns(df, columns, "drop_columns")
    return df.drop(columns=list(columns))


def sentinel_to_nan(
    df: pd.DataFrame, columns: Sequence[str], sentinel: int = SENTINEL_MISSING
) -> pd.DataFrame:
    """지정 컬럼에서 sentinel 값(기본 -1)만 NaN 으로 치환한다.

    `== sentinel` 만 대상으로 하므로 다른 음수값은 그대로 남는다.
    """
    _require_columns(df, columns, "missing_sentinel_neg_one")
    out = df.copy()
    for column in columns:
        out[column] = out[column].mask(out[column] == sentinel)
    return out


def negatives_to_nan(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """지정 컬럼에서 음수(< 0) 전체를 NaN 으로 치환한다 (예: intended_balcon_amount)."""
    _require_columns(df, columns, "missing_if_negative")
    out = df.copy()
    for column in columns:
        out[column] = out[column].mask(out[column] < 0)
    return out


def cast_categorical(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """지정 컬럼을 category dtype 으로 변환한다.

    split 이전에 전체 데이터에 대해 수행해야 train / valid 의 카테고리 집합이 동일해진다.
    """
    _require_columns(df, columns, "categorical_columns")
    out = df.copy()
    for column in columns:
        out[column] = out[column].astype("category")
    return out


def clean(df: pd.DataFrame, data_cfg: dict[str, Any]) -> pd.DataFrame:
    """config 의 data 섹션 규칙을 순서대로 적용한다.

    drop → -1 을 NaN → 음수를 NaN → category 변환.
    `keep_negative` 컬럼(credit_risk_score, velocity_6h)은 어떤 단계에서도 건드리지 않는다.
    """
    _require_columns(df, data_cfg["keep_negative"], "keep_negative")

    out = drop_columns(df, data_cfg["drop_columns"])
    out = sentinel_to_nan(out, data_cfg["missing_sentinel_neg_one"])
    out = negatives_to_nan(out, data_cfg["missing_if_negative"])
    out = cast_categorical(out, data_cfg["categorical_columns"])
    return out


def split_by_month(
    df: pd.DataFrame,
    time_column: str,
    train_months: Sequence[int],
    valid_months: Sequence[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """month 기준 시간 분할. 두 집합에 모두 속하지 않는 month(예: 7)는 버려진다."""
    if time_column not in df.columns:
        raise KeyError(f"시간 컬럼이 데이터에 없습니다: {time_column}")

    overlap = set(train_months) & set(valid_months)
    if overlap:
        raise ValueError(f"train / valid month 가 겹칩니다: {sorted(overlap)}")

    train = df[df[time_column].isin(list(train_months))].copy()
    valid = df[df[time_column].isin(list(valid_months))].copy()
    return train, valid


def save_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    """parquet 저장 (category dtype 은 dictionary 타입으로 보존된다)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return out_path


def main(config_path: str | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(config_path)
    data_cfg = config["data"]
    split_cfg = config["split"]
    paths_cfg = config["paths"]

    raw_path = resolve_path(paths_cfg["raw_csv"])
    logger.info("원본 로드: %s", raw_path)
    raw = load_raw(raw_path)
    logger.info("원본 shape=%s", raw.shape)

    cleaned = clean(raw, data_cfg)
    logger.info("전처리 후 shape=%s (드롭: %s)", cleaned.shape, data_cfg["drop_columns"])

    train, valid = split_by_month(
        cleaned,
        time_column=data_cfg["time_column"],
        train_months=split_cfg["train_months"],
        valid_months=split_cfg["valid_months"],
    )
    dropped = len(cleaned) - len(train) - len(valid)
    logger.info(
        "split: train=%d (month %s) / valid=%d (month %s) / 미사용=%d (month %s)",
        len(train),
        split_cfg["train_months"],
        len(valid),
        split_cfg["valid_months"],
        dropped,
        split_cfg["excluded_months"],
    )

    train_path = save_parquet(train, resolve_path(paths_cfg["train_parquet"]))
    valid_path = save_parquet(valid, resolve_path(paths_cfg["valid_parquet"]))
    logger.info("저장 완료: %s / %s", train_path, valid_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Base.csv 전처리 → train/valid parquet")
    parser.add_argument("--config", default=None, help="설정 파일 경로 (기본: conf/config.yaml)")
    args = parser.parse_args()
    main(args.config)
