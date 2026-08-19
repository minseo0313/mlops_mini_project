# 학습/전처리/평가/서빙용 컨테이너 이미지.
# MLflow 서버는 별도 컨테이너(docker-compose.yml 의 mlflow 서비스)로 분리한다.
#
# 파이썬 버전은 로컬 개발 환경(3.12.7)과 패치 버전까지 맞춘다. 예전엔
# 3.11-slim 이었는데, 저장된 모델 아티팩트가 로컬 3.12.7 에서 만들어져 있었던
# 것과 불일치했다 (5주차에서 발견한 재현성 갭). 컨테이너를 낮추는 대신
# 컨테이너를 올려서 맞췄다. `3.12-slim`(minor 태그, latest patch 로 흘러감)이
# 아니라 `3.12.7-slim`으로 patch 까지 고정한 이유도 같다 — 두 환경이 "거의
# 같음"이 아니라 "같음"이어야 이 항목이 해결됐다고 말할 수 있다.
FROM python:3.12.7-slim

# libgomp1 : LightGBM 런타임 의존성
# git      : MLflow 가 run 에 커밋 SHA(mlflow.source.git.commit 태그)를
#            자동으로 남기려면 컨테이너 안에 git 이 있어야 한다.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 git \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 전이 의존성까지 고정한 lock 파일로 설치한다 (requirements.txt 는 직접
# 의존성 의도만 담은 문서용 — 실제 설치 대상이 아니다).
COPY requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt

COPY . .

CMD ["python", "src/train.py"]
