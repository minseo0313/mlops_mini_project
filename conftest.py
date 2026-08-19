"""pytest 부트스트랩.

프로젝트 루트를 sys.path 에 넣어 테스트에서 `from src.preprocess import ...` 가
동작하도록 한다. (패키지 설치 없이 `pytest` 만으로 실행 가능하게 하기 위함)
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
