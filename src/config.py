"""conf/config.yaml 로더.

preprocess / train / evaluate 세 스크립트가 동일한 설정을 공유하기 위한 단일 진입점.
경로는 프로젝트 루트 기준 상대경로로 적혀 있으므로 절대경로로 변환해서 돌려준다.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "conf" / "config.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """YAML 설정을 읽어 dict 로 반환한다.

    우선순위: 인자 > 환경변수 CONFIG_PATH > conf/config.yaml
    """
    path = Path(config_path or os.getenv("CONFIG_PATH") or DEFAULT_CONFIG_PATH)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"설정 파일을 찾을 수 없습니다: {path}")

    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(relative_path: str | Path) -> Path:
    """config 의 상대경로를 프로젝트 루트 기준 절대경로로 변환한다."""
    path = Path(relative_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def get_tracking_uri(config: dict[str, Any]) -> str:
    """MLflow tracking URI. 환경변수 MLFLOW_TRACKING_URI 가 config 값보다 우선한다."""
    return os.getenv("MLFLOW_TRACKING_URI") or config["mlflow"]["tracking_uri"]
