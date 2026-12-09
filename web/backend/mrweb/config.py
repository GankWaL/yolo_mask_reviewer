"""설정: $MR_WEB_CONFIG 또는 ~/.config/mask-reviewer-web/config.json (없으면 기본값). 환경변수가 파일보다 우선."""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

log = logging.getLogger("mrweb")

CONFIG_PATH = Path(os.environ.get("MR_WEB_CONFIG") or Path.home() / ".config" / "mask-reviewer-web" / "config.json")


@dataclass
class Config:
    listen_host: str = "0.0.0.0"
    listen_port: int = 8785
    # 원본 데이터셋을 찾는 폴더들 (images/ 가 있는 폴더를 이 아래에서 찾는다). 프로젝트 원본·내보내기는 이 안에서만.
    data_roots: list = field(default_factory=lambda: ["~/jhw/data"])
    scan_depth: int = 3                       # data_roots 아래 몇 단계까지 데이터셋을 찾을지
    # 작업자 프로젝트 폴더 (프로젝트마다 하위 폴더 하나 = 그 자체로 mask_reviewer 데이터셋)
    projects_root: str = "~/jhw/review_projects"
    # 이미지 폴더 가져오기(변환)로 만든 데이터셋을 둘 곳. 비면 data_roots 의 첫 폴더. data_roots 안이어야 한다.
    import_root: str = ""
    # false 면 화면의 '설정'에서 바꾸지 못한다 (보기만). 이 파일을 직접 고쳐야 한다.
    settings_editable: bool = True
    cache_dir: str = "~/.cache/mask-reviewer-web"   # 썸네일·작업 대기열 기록
    # 모델 서버 (dxr-data-hub model_server — SAM, GPU). 빈 문자열이면 모델 기능을 끈다.
    model_url: str = "http://127.0.0.1:8782"
    model_timeout_s: float = 120.0
    # 쓸 모델: "auto" = 모델 서버에 이미 올라간 모델이 있으면 그것(메모리를 더 쓰지 않음), 없으면 model_prefs 순서로 쓸 수 있는 것.
    # 모든 작업자·작업이 이 모델 하나를 같이 쓴다 (사람마다 다른 모델을 올리면 GPU 메모리가 늘어난다).
    model: str = "auto"
    model_prefs: list = field(default_factory=lambda: ["sam2.1-large", "sam3", "sam2.1-base-plus", "sam2.1-small", "sam2.1-tiny"])
    sam_max_side: int = 2048                  # 모델 서버로 보내는 크롭 한 변 상한 (모델 서버 MAX_SIDE)
    image_cache_items: int = 12               # 디코딩한 이미지를 메모리에 두는 수 (편집 연산·자동 라벨)
    save_eps: float = 0.7                     # 저장 폴리곤 단순화 (px) — GUI 와 같음
    save_min_area: float = 16.0

    def resolved(self, p: str) -> Path:
        return Path(os.path.expanduser(p)).resolve()

    @property
    def roots(self) -> list[Path]:
        return [self.resolved(r) for r in self.data_roots]

    @property
    def projects_dir(self) -> Path:
        return self.resolved(self.projects_root)

    @property
    def cache(self) -> Path:
        return self.resolved(self.cache_dir)


def load() -> Config:
    cfg = Config()
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8")) if CONFIG_PATH.exists() else {}
    except (OSError, ValueError) as e:
        log.warning("설정 파일을 읽지 못함 %s: %s", CONFIG_PATH, e)
        data = {}
    for k, v in data.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    env = os.environ
    if env.get("MR_WEB_PORT"):
        cfg.listen_port = int(env["MR_WEB_PORT"])
    if env.get("MR_WEB_HOST"):
        cfg.listen_host = env["MR_WEB_HOST"]
    if env.get("MR_WEB_DATA_ROOTS"):
        cfg.data_roots = [p for p in env["MR_WEB_DATA_ROOTS"].split(os.pathsep) if p]
    if env.get("MR_WEB_PROJECTS"):
        cfg.projects_root = env["MR_WEB_PROJECTS"]
    if env.get("MR_WEB_CACHE"):
        cfg.cache_dir = env["MR_WEB_CACHE"]
    if "MR_WEB_MODEL_URL" in env:
        cfg.model_url = env["MR_WEB_MODEL_URL"]
    if env.get("MR_WEB_MODEL"):
        cfg.model = env["MR_WEB_MODEL"]
    return cfg


def save_model_choice(model: str) -> None:
    """화면에서 고른 공용 모델을 설정 파일에 남긴다 (다시 켜도 유지)."""
    data = {}
    try:
        if CONFIG_PATH.exists():
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    data["model"] = model
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(CONFIG_PATH)


# 화면에서 바꿀 수 있는 것 (나머지 listen_*·cache_dir 은 파일을 고치고 다시 켜야 한다)
EDITABLE = ("data_roots", "projects_root", "import_root", "scan_depth", "model_url", "model", "model_timeout_s")
ENV_OF = {"listen_port": "MR_WEB_PORT", "listen_host": "MR_WEB_HOST", "data_roots": "MR_WEB_DATA_ROOTS",
          "projects_root": "MR_WEB_PROJECTS", "cache_dir": "MR_WEB_CACHE", "model_url": "MR_WEB_MODEL_URL", "model": "MR_WEB_MODEL"}


def env_locked() -> list[str]:
    """환경변수로 정해져 파일·화면 값보다 앞서는 키 (화면에서 바꿔도 소용없으므로 잠근다)."""
    return [k for k, e in ENV_OF.items() if (e in os.environ if k == "model_url" else os.environ.get(e))]


def save_settings(changes: dict, user: str = "") -> None:
    """설정 파일에 changes 를 합쳐 쓴다 (다른 키는 그대로)."""
    data = {}
    try:
        if CONFIG_PATH.exists():
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    data.update(changes)
    data["_updated"] = {"by": user, "at": __import__("time").strftime("%Y-%m-%d %H:%M:%S"), "keys": sorted(changes)}
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(CONFIG_PATH)


CFG = load()


def public() -> dict:
    d = asdict(CFG)
    d["config_path"] = str(CONFIG_PATH)
    return d
