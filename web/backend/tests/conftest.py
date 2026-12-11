"""웹 서버 테스트 공용: 임시 데이터 폴더·프로젝트 폴더를 만들고, 그걸 가리키게 한 다음 mrweb 를 불러온다.

모델 서버는 쓰지 않는다 (MR_WEB_MODEL_URL 비움) — 자동 라벨 대기열은 가짜 처리기로 시험한다.
"""
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

_TMP = Path(tempfile.mkdtemp(prefix="mrweb-test-"))
os.environ["MR_WEB_CONFIG"] = str(_TMP / "config.json")
os.environ["MR_WEB_DATA_ROOTS"] = str(_TMP / "data")
os.environ["MR_WEB_PROJECTS"] = str(_TMP / "projects")
os.environ["MR_WEB_CACHE"] = str(_TMP / "cache")
os.environ["MR_WEB_MODEL_URL"] = ""

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

W, H = 96, 72
CODES = ["AAA", "AAA", "AAA", "BBB", "BBB", "BBB", "CCC", "CCC"]


def _poly_line(cls, pts):
    return f"{cls} " + " ".join(f"{x / W:.6f} {y / H:.6f}" for x, y in pts)


def make_dataset(root: Path, n: int = 8) -> Path:
    """제품코드 3종, 이미지 n장, 사각형 인스턴스 하나씩 (마지막 두 장은 구멍 있는 사각형)."""
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(exist_ok=True)
    rows = ["stem,code"]
    names = {0: "AAA", 1: "BBB", 2: "CCC"}
    for i in range(n):
        stem = f"img_{i:03d}_{CODES[i % len(CODES)]}"
        img = np.full((H, W, 3), 40, np.uint8)
        x0, y0 = 10 + i, 12
        cv2.rectangle(img, (x0, y0), (x0 + 40, y0 + 30), (200, 200, 200), -1)
        cv2.imwrite(str(root / "images" / f"{stem}.png"), img)
        cls = {"AAA": 0, "BBB": 1, "CCC": 2}[CODES[i % len(CODES)]]
        (root / "labels" / f"{stem}.txt").write_text(
            _poly_line(cls, [(x0, y0), (x0 + 40, y0), (x0 + 40, y0 + 30), (x0, y0 + 30)]) + "\n")
        rows.append(f"{stem},{CODES[i % len(CODES)]}")
    (root / "manifest.csv").write_text("\n".join(rows) + "\n")
    import yaml
    (root / "dataset.yaml").write_text(yaml.safe_dump({"path": str(root), "train": "images", "val": "images",
                                                       "names": names, "keep_holes": True}))
    return root


@pytest.fixture(scope="session")
def tmp_root() -> Path:
    return _TMP


@pytest.fixture()
def source(tmp_root, request) -> Path:
    """시험마다 새 원본 데이터셋."""
    name = "src_" + request.node.name.replace("[", "_").replace("]", "_")
    return make_dataset(tmp_root / "data" / name)


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from mrweb.main import app
    with TestClient(app) as c:
        yield c


def hdr(user: str) -> dict:
    import urllib.parse
    return {"X-User": urllib.parse.quote(user)}
