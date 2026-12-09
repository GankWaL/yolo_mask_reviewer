#!/usr/bin/env bash
# 개발 PC → dxr-core-desktop 배포. 프런트엔드는 여기서 빌드해 dist 째 보낸다 (서버에 Node 불필요).
#   web/deploy/deploy.sh                        서버 주소는 web/deploy/deploy.env (git 에 안 올림) 의 MR_HOST=사용자@주소
#   MR_HOST=사용자@주소 MR_DIR=yolo_mask_reviewer web/deploy/deploy.sh
#   MR_DEPLOY_MODEL=1 web/deploy/deploy.sh   dxr-data-hub 모델 서버(model_server/ 파일만)도 같이 올림
#     — 우선순위(클릭 먼저)·일괄 캐시 분리·/propagate 가 들어간 판. 허브 본체는 건드리지 않는다.
# 서비스 등록·재시작은 sudo 가 필요하므로 마지막에 안내만 한다.
set -euo pipefail
# 내부 주소는 저장소에 두지 않는다 — deploy.env(.gitignore) 에서 읽는다
[ -z "${MR_HOST:-}" ] && [ -f "$(dirname "$0")/deploy.env" ] && . "$(dirname "$0")/deploy.env"
HOST="${MR_HOST:?서버를 정하세요: web/deploy/deploy.env 에 MR_HOST=dxr-core-desktop@<주소> 를 적거나 MR_HOST=... 로 실행}"
DIR="${MR_DIR:-yolo_mask_reviewer}"
HUB_DIR="${HUB_DIR:-dxr-data-hub}"
cd "$(dirname "$0")/../.."           # 저장소 루트
HUB_SRC="${HUB_SRC:-../dxr-data-hub}"

(cd web/frontend && { [ -d node_modules ] || npm install --no-fund --no-audit; } && npm run build >/dev/null)
ssh "$HOST" "mkdir -p '$DIR/web' '$DIR/docs'"
# 웹이 쓰는 것만 보낸다: mask_reviewer 패키지(Qt 없는 부분을 씀) + web/. 각각 그 폴더 안에서만 --delete.
EX=(--exclude .venv --exclude node_modules --exclude __pycache__ --exclude .pytest_cache --exclude .ruff_cache
    --exclude tsconfig.tsbuildinfo --exclude config.json --exclude deploy.env)
rsync -az --delete "${EX[@]}" mask_reviewer/ "$HOST:$DIR/mask_reviewer/"
rsync -az --delete "${EX[@]}" web/ "$HOST:$DIR/web/"
rsync -az README.md "$HOST:$DIR/"
rsync -az docs/web.md "$HOST:$DIR/docs/"
ssh "$HOST" "cd '$DIR' && ./web/run.sh --setup-only"
# 설정 파일이 없으면 예시로 만든다 (있으면 그대로)
ssh "$HOST" "c=~/.config/mask-reviewer-web/config.json; if [ ! -f \$c ]; then mkdir -p \$(dirname \$c) && cp '$DIR/web/config.example.json' \$c && echo \"[deploy] 설정 파일을 만들었습니다: \$c — data_roots(원본 데이터셋 위치)를 확인하세요\"; fi"

if [ "${MR_DEPLOY_MODEL:-0}" = 1 ]; then
  [ -f "$HUB_SRC/model_server/server.py" ] || { echo "모델 서버 원본이 없습니다: $HUB_SRC/model_server" >&2; exit 1; }
  ssh "$HOST" "test -d '$HUB_DIR/model_server'" || { echo "서버에 $HUB_DIR/model_server 가 없습니다 (허브를 먼저 배포)" >&2; exit 1; }
  rsync -az "$HUB_SRC"/model_server/{server.py,sam.py,requirements.txt,run.sh,models.example.json} "$HOST:$HUB_DIR/model_server/"
  ssh "$HOST" "cd '$HUB_DIR' && ./model_server/run.sh --setup-only"
  echo "[deploy] 모델 서버 파일을 올렸습니다 — 서버에서: sudo systemctl restart dxr-data-hub-model"
fi

echo
echo "배포 완료."
if ssh "$HOST" "systemctl is-enabled --quiet mask-reviewer-web 2>/dev/null"; then
  echo "서버에서 재시작: sudo systemctl restart mask-reviewer-web"
else
  cat <<MSG
처음이면 서버에서 한 번 서비스로 등록하세요:
  sudo cp ~/$DIR/web/deploy/mask-reviewer-web.service /etc/systemd/system/
  sudo systemctl daemon-reload && sudo systemctl enable --now mask-reviewer-web
  → http://${HOST#*@}:8785
MSG
fi
