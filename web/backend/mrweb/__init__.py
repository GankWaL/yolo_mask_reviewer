"""yolo_mask_reviewer 웹 서버 (여러 작업자가 브라우저로 각자 프로젝트를 검수).

저장소 루트의 mask_reviewer 패키지(dataset·maskops·export·codeclass·holes, Qt 없음)를 그대로 쓴다.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
