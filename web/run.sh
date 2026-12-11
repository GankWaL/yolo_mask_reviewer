#!/usr/bin/env bash
# 마스크 검수 웹(mask-reviewer-web) 실행: 필요하면 venv 생성 / 프런트엔드 빌드 후 0.0.0.0:8785 로 띄운다.
#   web/run.sh               실행
#   web/run.sh --setup-only  venv·빌드만 하고 종료 (배포 스크립트용)
#   MR_WEB_PORT=9000 web/run.sh / MR_WEB_CONFIG=/경로/config.json web/run.sh
# 저장소 루트의 mask_reviewer 패키지(Qt 없는 부분)를 그대로 쓰므로 web/ 만 떼어 옮기면 안 된다.
# torch 는 필요 없다 — SAM 계산은 dxr-data-hub 모델 서버(127.0.0.1:8782)가 한다.
set -euo pipefail
cd "$(dirname "$0")"

PY=backend/.venv/bin/python
deps_ok() { "$PY" -c "import fastapi, uvicorn, numpy, cv2, yaml, PIL" >/dev/null 2>&1; }

install_deps() {
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$PY" -q -r backend/requirements.txt
  else
    "$PY" -m pip install -q -r backend/requirements.txt
  fi
}

# venv 가 없거나, pip 없이 반쪽으로 만들어진 경우(python3-venv 미설치 상태에서 생성) 새로 만든다
if [ ! -x "$PY" ] || { ! deps_ok && ! command -v uv >/dev/null 2>&1 && ! "$PY" -m pip --version >/dev/null 2>&1; }; then
  echo "[mr-web] Python 가상환경 생성 중..."
  rm -rf backend/.venv
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.10 backend/.venv -q
  elif ! python3 -m venv backend/.venv; then
    rm -rf backend/.venv
    echo "[mr-web] 오류: venv 를 만들지 못했습니다. 'sudo apt install python3-venv' 후 다시 실행하세요." >&2
    exit 1
  fi
  install_deps
  touch backend/.venv/pyvenv.cfg
elif ! deps_ok || [ backend/requirements.txt -nt backend/.venv/pyvenv.cfg ]; then
  echo "[mr-web] 의존성 설치/갱신 중..."
  install_deps
  touch backend/.venv/pyvenv.cfg
fi
deps_ok || { echo "[mr-web] 오류: 의존성 설치에 실패했습니다 (fastapi/uvicorn/numpy/opencv/pyyaml/pillow)" >&2; exit 1; }

if [ ! -f frontend/dist/index.html ] || [ -n "$(find frontend/src frontend/index.html -newer frontend/dist/index.html -print -quit 2>/dev/null)" ]; then
  if command -v npm >/dev/null 2>&1; then
    echo "[mr-web] 프런트엔드 빌드 중..."
    (cd frontend && { [ -d node_modules ] || npm install --no-fund --no-audit; } && npm run build >/dev/null)
  elif [ -f frontend/dist/index.html ]; then
    echo "[mr-web] 경고: npm 이 없어 프런트엔드를 다시 빌드하지 못했습니다 (기존 dist 사용)"
  else
    echo "[mr-web] 오류: frontend/dist 가 없고 npm 도 없습니다. 개발 PC 에서 web/deploy/deploy.sh 로 배포하세요." >&2
    exit 1
  fi
fi

[ "${1:-}" = "--setup-only" ] && exit 0
cd backend
unset PYTHONPATH  # ROS 등 외부 PYTHONPATH 가 섞이지 않게
exec .venv/bin/python -m mrweb
