import csv
import json
import os
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conftest import hdr, make_dataset

KEYS = ["stem", "status", "src", "ex", "code", "ocode", "asrc", "score", "diff", "note", "flags", "split", "upd", "by"]


def _rows(client, pid, user="가"):
    r = client.post(f"/api/projects/{pid}/poll", json={"since": 0}, headers=hdr(user))
    assert r.status_code == 200, r.text
    return [dict(zip(KEYS, x)) for x in r.json()["rows"]]


def _create(client, source, user="가", **kw):
    r = client.post("/api/projects", json={"source": str(source), **kw}, headers=hdr(user))
    assert r.status_code == 200, r.text
    return r.json()["items"]


def test_sources_list(client, source):
    r = client.get("/api/sources")
    assert r.status_code == 200
    assert any(it["path"] == str(source) for it in r.json()["items"])
    info = client.get("/api/sources/info", params={"path": str(source)}).json()
    assert {c["code"] for c in info["codes"]} == {"AAA", "BBB", "CCC"}


def test_source_outside_roots_refused(client, tmp_root):
    r = client.post("/api/projects", json={"source": "/etc"}, headers=hdr("가"))
    assert r.status_code in (400, 403, 404)


def test_create_parts_by_code(client, source):
    items = _create(client, source, name="나눔", parts=2, part_owners=["가", "나"], with_exemplars=False)
    assert [m["owner"] for m in items] == ["가", "나"]
    assert sum(m["n_images"] for m in items) == 8
    codes = [{r["code"] for r in _rows(client, m["id"])} for m in items]
    assert codes[0] == codes[1] == {"AAA", "BBB", "CCC"}          # 제품마다 고르게
    # 원본은 그대로 (심볼릭 링크로 이미지 공유)
    d = os.path.join(os.environ["MR_WEB_PROJECTS"], items[0]["id"])
    imgs = os.listdir(os.path.join(d, "images"))
    assert all(os.path.islink(os.path.join(d, "images", f)) for f in imgs)


def test_exemplars_included_as_refs(client, source):
    # 원본에서 AAA 대표 하나 지정
    st = {"img_000_AAA": {"status": "ok", "exemplar": True}}
    (source / "review_state.json").write_text(json.dumps(st))
    items = _create(client, source, statuses=["pending"], codes=["AAA"])
    m = items[0]
    assert m["n_refs"] == 1 and m["n_images"] == 3
    rows = {r["stem"]: r for r in _rows(client, m["id"])}
    assert rows["img_000_AAA"]["ex"] == 1 and rows["img_000_AAA"]["status"] == "ok"


def test_save_conflict_and_poll(client, source):
    pid = _create(client, source)[0]["id"]
    stem = "img_001_AAA"
    a = client.get(f"/api/projects/{pid}/item/{stem}", headers=hdr("가")).json()
    assert a["w"] == 96 and a["h"] == 72 and len(a["instances"]) == 1
    v0 = client.post(f"/api/projects/{pid}/poll", json={"since": 0}, headers=hdr("나")).json()["version"]
    r = client.put(f"/api/projects/{pid}/item/{stem}", headers=hdr("가"),
                   json={"instances": a["instances"], "base_rev": a["rev"], "status": "ok"})
    assert r.status_code == 200, r.text
    assert r.json()["src"] == "reviewed"
    # 같은 rev 로 다른 사람이 저장 → 409
    r2 = client.put(f"/api/projects/{pid}/item/{stem}", headers=hdr("나"),
                    json={"instances": [], "base_rev": a["rev"]})
    assert r2.status_code == 409
    # force 면 덮어씀
    r3 = client.put(f"/api/projects/{pid}/item/{stem}", headers=hdr("나"),
                    json={"instances": a["instances"], "base_rev": a["rev"], "force": True})
    assert r3.status_code == 200
    p = client.post(f"/api/projects/{pid}/poll", json={"since": v0, "stem": stem}, headers=hdr("나")).json()
    assert not p["reset"] and [x[0] for x in p["rows"]] == [stem]
    assert p["viewers"].get("가") == stem


def test_saved_mask_matches(client, source):
    pid = _create(client, source)[0]["id"]
    stem = "img_002_AAA"
    a = client.get(f"/api/projects/{pid}/item/{stem}", headers=hdr("가")).json()
    client.put(f"/api/projects/{pid}/item/{stem}", headers=hdr("가"), json={"instances": a["instances"], "base_rev": a["rev"]})
    b = client.get(f"/api/projects/{pid}/item/{stem}", headers=hdr("가")).json()
    ia, ib = a["instances"][0], b["instances"][0]
    assert abs(ia["area"] - ib["area"]) <= 0.03 * ia["area"]
    assert abs(ia["x"] - ib["x"]) <= 1 and abs(ia["y"] - ib["y"]) <= 1


def test_bulk_and_revert(client, source):
    pid = _create(client, source)[0]["id"]
    stems = ["img_000_AAA", "img_003_BBB"]
    r = client.post(f"/api/projects/{pid}/bulk", headers=hdr("가"), json={"stems": stems, "action": "status", "value": "reject"})
    assert r.status_code == 200 and r.json()["result"]["changed"] == 2
    rows = {x["stem"]: x for x in _rows(client, pid)}
    assert rows["img_000_AAA"]["status"] == "reject" and rows["img_000_AAA"]["by"] == "가"
    r = client.post(f"/api/projects/{pid}/bulk", headers=hdr("가"), json={"stems": stems[:1], "action": "code", "value": "ZZZ"})
    assert r.status_code == 200
    assert {x["stem"]: x for x in _rows(client, pid)}["img_000_AAA"]["code"] == "ZZZ"


def test_ops(client, source):
    pid = _create(client, source)[0]["id"]
    a = client.get(f"/api/projects/{pid}/item/img_000_AAA", headers=hdr("가")).json()
    r = client.post(f"/api/projects/{pid}/ops", json={"stem": "img_000_AAA", "op": "fill_holes", "inst": a["instances"][0]})
    assert r.status_code == 200 and len(r.json()["masks"]) == 1
    i = a["instances"][0]
    cx = i["x"] + i["w"] / 2
    r = client.post(f"/api/projects/{pid}/ops", json={"stem": "img_000_AAA", "op": "cut", "inst": i,
                                                       "line": [[cx, i["y"] - 5], [cx, i["y"] + i["h"] + 5]]})
    assert r.status_code == 200 and len(r.json()["masks"]) == 2


def test_sam_without_model_server(client, source):
    pid = _create(client, source)[0]["id"]
    r = client.post(f"/api/projects/{pid}/sam", json={"stem": "img_000_AAA", "points": [[20, 20]], "labels": [1]})
    assert r.status_code in (501, 503)
    assert "모델" in r.json()["detail"]


def test_merge_three_way(client, source):
    pid = _create(client, source)[0]["id"]
    a = client.get(f"/api/projects/{pid}/item/img_001_AAA", headers=hdr("가")).json()
    client.put(f"/api/projects/{pid}/item/img_001_AAA", headers=hdr("가"),
               json={"instances": a["instances"], "base_rev": a["rev"], "status": "ok"})
    client.patch(f"/api/projects/{pid}/item/img_002_AAA", headers=hdr("가"), json={"status": "reject", "note": "흐림"})
    # 원본에서 img_002 를 따로 고침 → 충돌
    st = json.loads((source / "review_state.json").read_text()) if (source / "review_state.json").exists() else {}
    st["img_002_AAA"] = {"status": "ok", "note": "원본"}
    (source / "review_state.json").write_text(json.dumps(st))
    plan = client.post(f"/api/projects/{pid}/merge", json={"dry_run": True}, headers=hdr("가")).json()
    assert plan["apply_stems"] == ["img_001_AAA"] and plan["conflict_stems"] == ["img_002_AAA"]
    res = client.post(f"/api/projects/{pid}/merge", json={"dry_run": False}, headers=hdr("가")).json()
    assert res["applied"] == 1
    assert (source / "labels_reviewed" / "img_001_AAA.txt").exists()
    st = json.loads((source / "review_state.json").read_text())
    assert st["img_001_AAA"]["status"] == "ok" and st["img_001_AAA"]["merged_from"]
    assert st["img_002_AAA"]["note"] == "원본"                     # 충돌은 건드리지 않음
    again = client.post(f"/api/projects/{pid}/merge", json={"dry_run": True}, headers=hdr("가")).json()
    assert again["apply"] == 0 and again["conflicts"] == 1
    res = client.post(f"/api/projects/{pid}/merge", json={"dry_run": False, "overwrite": True}, headers=hdr("가")).json()
    assert res["applied"] == 1
    st = json.loads((source / "review_state.json").read_text())
    assert st["img_002_AAA"]["status"] == "reject"


def test_delete_moves_to_trash(client, source):
    pid = _create(client, source)[0]["id"]
    r = client.delete(f"/api/projects/{pid}", headers=hdr("가"))
    assert r.status_code == 200
    assert client.get(f"/api/projects/{pid}").status_code == 404
    assert any(pid in n for n in os.listdir(os.path.join(os.environ["MR_WEB_PROJECTS"], ".trash")))


class _Fake:
    """GPU 대신 시간만 쓰는 처리기 — 대기열 순서를 본다."""
    order: list = []
    lock = threading.Lock()

    @classmethod
    def run(cls, j, stem, ctx):
        time.sleep(0.01)
        with cls.lock:
            cls.order.append(j["user"])
        return {"count": {"written": 1}}

    @staticmethod
    def finish(j):
        pass


def test_queue_round_robin(client, source, monkeypatch):
    from mrweb import jobs
    pid = _create(client, source)[0]["id"]
    monkeypatch.setitem(jobs.HANDLERS, "fake", _Fake)
    _Fake.order = []
    jobs.set_paused(True, "시험")
    big = jobs.submit(pid, "p", "큰작업", "fake", "가짜", {}, ["img_000_AAA"] * 20)
    small = jobs.submit(pid, "p", "작은작업", "fake", "가짜", {}, ["img_001_AAA"] * 3)
    jobs.set_paused(False, "시험")
    t0 = time.time()
    while time.time() - t0 < 10:
        st = {j["id"]: j["state"] for j in jobs.overview()["jobs"]}
        if st[big["id"]] == "done" and st[small["id"]] == "done":
            break
        time.sleep(0.05)
    assert st[big["id"]] == "done" and st[small["id"]] == "done"
    # 작은 작업 3장은 큰 작업 사이사이로 바로 끝난다 (FIFO 면 마지막 3개)
    last_small = max(i for i, u in enumerate(_Fake.order) if u == "작은작업")
    assert last_small <= 6, _Fake.order


def test_queue_cancel(client, source, monkeypatch):
    from mrweb import jobs
    pid = _create(client, source)[0]["id"]
    monkeypatch.setitem(jobs.HANDLERS, "fake", _Fake)
    jobs.set_paused(True, "시험")
    j = jobs.submit(pid, "p", "가", "fake", "가짜", {}, ["img_000_AAA"] * 50)
    jobs.cancel(j["id"], "가")
    jobs.set_paused(False, "시험")
    time.sleep(0.2)
    jj = next(x for x in jobs.overview()["jobs"] if x["id"] == j["id"])
    assert jj["state"] == "cancelled" and jj["done"] == 0


def test_ops_polys_keeps_holes(client, source):
    import numpy as np
    from mrweb import rle
    pid = _create(client, source)[0]["id"]
    W, H = 96, 72
    full = np.zeros((H, W), bool)
    full[10:50, 10:60] = True
    full[20:30, 25:40] = False                       # 구멍
    inst = {"cls": 0, **rle.pack_local(full, 0, 0)}
    polys = client.post(f"/api/projects/{pid}/ops", json={"stem": "img_000_AAA", "op": "contours", "inst": inst}).json()["polys"]
    assert len(polys) == 1                            # 외곽선만
    moved = [[x + (3 if x > 50 else 0), y] for x, y in polys[0]]   # 오른쪽 변을 3px 밀기
    r = client.post(f"/api/projects/{pid}/ops", json={"stem": "img_000_AAA", "op": "polys", "inst": inst, "polys": [moved]}).json()
    m = r["masks"][0]
    out = np.zeros((H, W), bool)
    out[m["y"]:m["y"] + m["h"], m["x"]:m["x"] + m["w"]] = rle.decode(m["rle"], m["h"], m["w"])
    assert out[30, 61] and out[30, 62] and not out[25, 30]       # 넓어졌고 구멍은 그대로


def test_discussion_gather_and_writeback(client, source):
    """경계: 두 작업자가 각자 경계로 둔 이미지를 논의 프로젝트로 모으고, 정한 결과를 원래 프로젝트로 돌려보낸다."""
    a_pid, b_pid = [m["id"] for m in _create(client, source, name="일", parts=2, part_owners=["가", "나"], with_exemplars=False)]
    ra, rb = _rows(client, a_pid), _rows(client, b_pid)
    s1, s2 = ra[0]["stem"], ra[1]["stem"]
    s3 = rb[0]["stem"]
    # 가: s1 은 라벨을 고치고(클래스 2) 경계, s2 는 메모와 함께 경계. 나: s3 경계
    it = client.get(f"/api/projects/{a_pid}/item/{s1}", headers=hdr("가")).json()
    inst = dict(it["instances"][0], cls=2)
    assert client.put(f"/api/projects/{a_pid}/item/{s1}", headers=hdr("가"),
                      json={"instances": [inst], "base_rev": it["rev"], "status": "discuss", "note": "dirt↔stain"}).status_code == 200
    assert client.patch(f"/api/projects/{a_pid}/item/{s2}", headers=hdr("가"), json={"status": "discuss"}).status_code == 200
    r = client.post(f"/api/projects/{b_pid}/bulk", headers=hdr("나"), json={"stems": [s3], "action": "status", "value": "discuss"})
    assert r.status_code == 200
    summ = {m["id"]: m["summary"] for m in client.get("/api/projects").json()["items"]}
    assert summ[a_pid]["discuss"] == 2 and summ[b_pid]["discuss"] == 1

    cand = [c for c in client.get("/api/discussions/candidates").json()["items"] if c["source"] == str(source)][0]
    assert cand["n"] == 3 and cand["n_new"] == 3 and {p["id"]: p["n"] for p in cand["projects"]} == {a_pid: 2, b_pid: 1}

    d = client.post("/api/discussions", headers=hdr("다"), json={"source": str(source)})
    assert d.status_code == 200, d.text
    dm = d.json()
    assert dm["kind"] == "discuss" and dm["n_images"] == 3 and dm["owner"] == "다"
    did = dm["id"]
    rows = {x["stem"]: x for x in _rows(client, did)}
    assert set(rows) == {s1, s2, s3} and all(x["status"] == "discuss" for x in rows.values())
    i1 = client.get(f"/api/projects/{did}/item/{s1}", headers=hdr("다")).json()
    assert i1["instances"][0]["cls"] == 2 and i1["note"] == "dirt↔stain"          # 원래 프로젝트의 편집본·메모
    assert [o["id"] for o in i1["origins"]] == [a_pid] and i1["origins"][0]["owner"] == "가"
    # 다시 모으면 이미 논의 중이라 없음
    assert client.post("/api/discussions", headers=hdr("다"), json={"source": str(source)}).status_code == 400
    # 원본 반영은 논의 프로젝트에서 막는다
    assert client.post(f"/api/projects/{did}/merge", headers=hdr("다"), json={"dry_run": True}).status_code == 400

    # 논의: s1 클래스 0 으로 정해 확정, s2 제외, s3 는 아직
    inst0 = dict(i1["instances"][0], cls=0)
    assert client.put(f"/api/projects/{did}/item/{s1}", headers=hdr("다"),
                      json={"instances": [inst0], "base_rev": i1["rev"], "status": "ok"}).status_code == 200
    client.patch(f"/api/projects/{did}/item/{s2}", headers=hdr("다"), json={"status": "reject"})
    # 그 사이 가가 s2 메모를 고침 → 충돌
    client.patch(f"/api/projects/{a_pid}/item/{s2}", headers=hdr("가"), json={"note": "다시 봄"})

    plan = client.post(f"/api/projects/{did}/writeback", headers=hdr("다"), json={"dry_run": True}).json()
    assert plan["apply"] == 1 and plan["conflicts"] == 1 and plan["undecided"] == 1
    assert plan["apply_stems"] == [s1] and plan["conflict_stems"] == [s2]
    res = client.post(f"/api/projects/{did}/writeback", headers=hdr("다"), json={"dry_run": False}).json()
    assert res["applied"] == 1
    a_rows = {x["stem"]: x for x in _rows(client, a_pid)}
    assert a_rows[s1]["status"] == "ok" and a_rows[s2]["status"] == "discuss" and a_rows[s2]["note"] == "다시 봄"
    a1 = client.get(f"/api/projects/{a_pid}/item/{s1}", headers=hdr("가")).json()
    assert a1["instances"][0]["cls"] == 0 and a1["discussed_in"] == dm["name"]
    # 덮어쓰기
    res = client.post(f"/api/projects/{did}/writeback", headers=hdr("다"), json={"dry_run": False, "overwrite": True}).json()
    assert res["applied"] == 1
    assert {x["stem"]: x for x in _rows(client, a_pid)}[s2]["status"] == "reject"
    # 돌려보낸 뒤 작업자가 또 고친 것은 충돌도 아니고 다시 보내지도 않는다 (논의 쪽은 그대로이므로)
    client.patch(f"/api/projects/{a_pid}/item/{s1}", headers=hdr("가"), json={"note": "확인함"})
    plan = client.post(f"/api/projects/{did}/writeback", headers=hdr("다"), json={"dry_run": True}).json()
    assert plan["apply"] == 0 and plan["conflicts"] == 0
    # 원래 프로젝트에서 원본에 반영하면 논의 결과가 원본으로
    client.post(f"/api/projects/{a_pid}/merge", headers=hdr("가"), json={"dry_run": False})
    st = json.loads((source / "review_state.json").read_text())
    assert st[s1]["status"] == "ok" and st[s2]["status"] == "reject"


def test_discuss_status_in_core():
    from mask_reviewer.dataset import STATUSES, STATUS_LABEL
    assert "discuss" in STATUSES and STATUS_LABEL["discuss"] == "경계"


def _raw_folder(root):
    """이미지만 든 폴더 (하위 폴더·같은 이름·YOLO 상자 라벨 섞임)."""
    import cv2
    for rel in ("a/x_20G012000NT9.png", "a/dup.png", "b/dup.jpg"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), np.full((40, 60, 3), 90, np.uint8))
    (root / "b" / "dup.txt").write_text("1 0.5 0.5 0.2 0.2\n")
    return root


def test_import_folder(client, tmp_root):
    raw = _raw_folder(tmp_root / "data" / "raw_imgs")
    b = client.get("/api/browse", params={"path": str(tmp_root / "data")}).json()
    assert any(d["name"] == "raw_imgs" and d["n_dirs"] == 2 for d in b["dirs"])
    assert client.get("/api/browse", params={"path": "/etc"}).status_code == 400
    ins = client.post("/api/import/inspect", json={"path": str(raw)}).json()
    assert ins["n_images"] == 3 and ins["prefixed"] and ins["n_code_from_stem"] == 1
    out = ins["default_out"]
    assert out.startswith(str(tmp_root / "data"))
    t = client.post("/api/import", headers=hdr("가"), json={"src": str(raw), "out": out, "names": {0: "dirt", 1: "stain"},
                                                          "code_from": "folder"}).json()
    for _ in range(100):
        t = client.get(f"/api/tasks/{t['id']}").json()
        if t["state"] != "running":
            break
        time.sleep(0.05)
    assert t["state"] == "done", t
    assert t["result"]["n_yolo"] == 1 and t["result"]["n_boxes"] == 1
    # 원본 목록에 보이고 프로젝트를 만들 수 있다
    assert any(it["path"] == out for it in client.get("/api/sources", params={"force": True}).json()["items"])
    info = client.get("/api/sources/info", params={"path": out}).json()
    assert info["names"] == {"0": "dirt", "1": "stain"} and {c["code"] for c in info["codes"]} == {"a", "b"}
    m = _create(client, out)[0]
    assert m["n_images"] == 3
    # 같은 곳에 다시 → 거절
    r = client.post("/api/import", headers=hdr("가"), json={"src": str(raw), "out": out})
    assert r.status_code == 409


def _wait_task(client, t):
    for _ in range(200):
        t = client.get(f"/api/tasks/{t['id']}").json()
        if t["state"] != "running":
            break
        time.sleep(0.05)
    return t


def test_import_labels_dir(client, tmp_root):
    """SEGMENTATION 같은 YOLO 학습 폴더: images/{train,val} + labels/{train,val}. 라벨 폴더를 따로 지정."""
    root = tmp_root / "data" / "seg"
    for split, stems in (("train", ["a1", "a2", "dup"]), ("val", ["b1", "dup"])):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for s in stems:
            Image.new("L", (40, 30), 128).save(root / "images" / split / f"{s}.png")
            if s != "a2":                                            # a2 는 라벨 없음
                (root / "labels" / split / f"{s}.txt").write_text("0 0.1 0.1 0.5 0.1 0.5 0.6 0.1 0.6\n")
    (root / "labels" / "train" / "orphan.txt").write_text("0 0.1 0.1 0.5 0.1 0.5 0.6\n")    # 이미지 없는 라벨
    # images/ 를 고르면 옆 labels/ 를 권하고, 기본 출력 이름은 그 위 폴더 이름
    ins = client.post("/api/import/inspect", json={"path": str(root / "images")}).json()
    assert ins["suggest_labels_dir"] == str(root / "labels") and ins["default_out"].endswith("/seg_ds")
    assert ins["splits"] == {"train": 3, "val": 2} and ins["folder_codes"] == []      # train/val 은 제품코드가 아님
    ins = client.post("/api/import/inspect", json={"path": str(root / "images"), "labels_dir": str(root / "labels")}).json()
    m = ins["labels_dir"]
    assert (m["n_files"], m["n_matched"], m["n_images_without"], m["n_labels_without"]) == (5, 4, 1, 1)
    # 데이터 폴더 밖의 라벨 폴더는 거절
    assert client.post("/api/import/inspect", json={"path": str(root / "images"), "labels_dir": "/etc"}).status_code == 400
    out = ins["default_out"]
    t = client.post("/api/import", headers=hdr("가"), json={"src": str(root / "images"), "out": out, "code_from": "none",
                                                          "labels_dir": str(root / "labels")}).json()
    t = _wait_task(client, t)
    assert t["state"] == "done", t
    r = t["result"]
    assert (r["n_images"], r["n_yolo"], r["n_none"], r["n_labels_unused"]) == (5, 4, 1, 1)
    assert r["splits"] == {"train": 3, "val": 2} and r["prefixed"]          # dup 이 train·val 에 겹침
    rows = list(csv.DictReader(open(Path(out) / "manifest.csv", encoding="utf-8")))
    assert {(x["split"], x["label_src"]) for x in rows if x["stem"].endswith("dup")} == {("train", "yolo"), ("val", "yolo")}
    assert sum(1 for x in Path(out, "labels").glob("*.txt") if x.read_text().strip()) == 4
    assert root.joinpath("labels", "train", "a1.txt").read_text().startswith("0 0.1")   # 원본 그대로


def test_broken_image_links(client, tmp_root):
    """다른 PC 에서 링크째 복사한 원본: images/ 가 없는 곳을 가리키는 링크뿐인 경우."""
    src = make_dataset(tmp_root / "data" / "broken_src")
    keep = tmp_root / "broken_keep"                       # 실제 파일은 데이터 밖에 숨겨 둔다 (나중에 '고칠' 때 씀)
    keep.mkdir()
    imgs = sorted((src / "images").glob("*.png"))
    for f in imgs:
        shutil.move(str(f), keep / f.name)
        os.symlink(tmp_root / "other_pc" / f.name, f)      # 없는 곳
    info = client.get("/api/sources/info", params={"path": str(src)}).json()
    assert info["missing_images"]["n"] == 8 and info["missing_images"]["target"].endswith("other_pc/" + imgs[0].name)
    r = client.post("/api/projects", json={"source": str(src)}, headers=hdr("가"))
    assert r.status_code == 400 and "깨진 링크" in r.json()["detail"]
    # 두 장만 실제 파일로 → 만들 수는 있고, 나머지는 경고·404
    for f in imgs[:2]:
        f.unlink()
        shutil.copy(keep / f.name, f)
    pid = _create(client, src)[0]["id"]
    pj = client.get(f"/api/projects/{pid}").json()
    assert pj["missing_images"]["n"] == 6
    assert client.get(f"/api/projects/{pid}/image/{imgs[0].stem}").status_code == 200
    r = client.get(f"/api/projects/{pid}/image/{imgs[5].stem}")
    assert r.status_code == 404 and "원본 이미지 파일이 없습니다" in r.json()["detail"]
    r = client.get(f"/api/projects/{pid}/item/{imgs[5].stem}")              # 라벨 정보도 500 이 아니라 404 + 까닭
    assert r.status_code == 404 and "깨진 링크" in r.json()["detail"]
    # 프로젝트 링크는 깨진 원본 링크를 가리킨다 (끝의 없는 경로가 아니라) → 원본만 고쳐도 산다
    plink = next((_pdir(pid) / "images").glob(imgs[5].stem + ".*"))
    assert os.readlink(plink) == str(imgs[5])
    # 원본을 고친다: 실제 파일로 바꿈
    for f in imgs[2:]:
        f.unlink()
        shutil.copy(keep / f.name, f)
    assert client.get(f"/api/projects/{pid}/image/{imgs[5].stem}").status_code == 200
    r = client.post(f"/api/projects/{pid}/reload").json()
    assert r["missing_images"]["n"] == 0
    # 가져오기: 전부 깨진 폴더는 미리 알려 주고, 변환은 거절
    raw = tmp_root / "data" / "broken_raw"
    raw.mkdir()
    for f in imgs[:3]:
        os.symlink(tmp_root / "other_pc" / f.name, raw / f.name)
    ins = client.post("/api/import/inspect", json={"path": str(raw)}).json()
    assert ins["n_broken"] == 3 and ins["broken_example"]["target"].endswith(imgs[0].name)
    t = _wait_task(client, client.post("/api/import", headers=hdr("가"), json={"src": str(raw), "out": ins["default_out"]}).json())
    assert t["state"] == "error" and "깨진 링크" in t["error"], t


def test_relink_old_project(client, tmp_root):
    """예전 방식(끝 경로를 바로 가리킴)으로 만든 프로젝트도, 원본을 고친 뒤 다시 읽기로 산다."""
    src = make_dataset(tmp_root / "data" / "relink_src", n=3)
    pid = _create(client, src)[0]["id"]
    links = sorted((_pdir(pid) / "images").glob("*.png"))
    for f in links:                                          # 예전에 다른 PC 경로를 가리키던 상태를 흉내
        f.unlink()
        os.symlink(tmp_root / "other_pc" / f.name, f)
    assert client.get(f"/api/projects/{pid}").json()["missing_images"]["n"] == 3
    r = client.post(f"/api/projects/{pid}/reload").json()
    assert r["relinked"] == 3 and r["missing_images"]["n"] == 0
    assert all(os.path.realpath(f) == str(src / "images" / f.name) for f in links)
    assert client.get(f"/api/projects/{pid}/image/{links[0].stem}").status_code == 200


def test_upload_folder(client, tmp_root):
    """작업자 PC → 서버 올리기: 시작·파일 받기·이어 올리기·끝내기, 남의 것·이상한 경로 거절."""
    import io
    buf = io.BytesIO()
    Image.new("L", (32, 24), 90).save(buf, "PNG")
    png = buf.getvalue()
    files = {"images/a.png": png, "images/b.png": png, "labels/a.txt": b"0 0.1 0.1 0.5 0.1 0.5 0.5\n",
             "dataset.yaml": b"names:\n  0: dirt\n"}
    total = sum(map(len, files.values()))
    r = client.post("/api/uploads", headers=hdr("가"), json={"name": "up/../x", "n_files": 4, "total_bytes": total})
    assert r.status_code == 200 and r.json()["name"] == "up_.._x"                    # 이름은 다듬는다
    client.delete("/api/uploads/up_.._x", headers=hdr("가"))
    r = client.post("/api/uploads", headers=hdr("가"), json={"name": "upl", "n_files": 4, "total_bytes": total}).json()
    assert r["have"] == {} and not r["resumed"]
    put = lambda rel, data, u="가": client.put("/api/uploads/upl/file", params={"path": rel}, content=data, headers=hdr(u))
    assert put("images/a.png", png).json()["size"] == len(png)
    for bad in ("../a.png", "/etc/a.png", ".hidden/a.png", "images/run.sh"):
        assert put(bad, b"x").status_code == 400, bad
    assert put("images/b.png", png, u="나").status_code == 409                       # 남이 올리는 중
    assert client.post("/api/uploads", headers=hdr("나"), json={"name": "upl", "n_files": 1, "total_bytes": 1}).status_code == 409
    # 끊겼다가 이어 올리기: 받은 것을 알려 준다
    r = client.post("/api/uploads", headers=hdr("가"), json={"name": "upl", "n_files": 4, "total_bytes": total}).json()
    assert r["resumed"] and r["have"] == {"images/a.png": len(png)}
    assert "upl" in [x["name"] for x in client.get("/api/uploads").json()["pending"]]
    for rel, data in files.items():
        if rel not in r["have"]:
            assert put(rel, data).status_code == 200
    # 받는 중에는 원본 목록에 안 보인다
    assert not any(it["path"].endswith("/upl") for it in client.get("/api/sources", params={"force": True}).json()["items"])
    f = client.post("/api/uploads/upl/finish", headers=hdr("가")).json()
    assert f["n_files"] == 4 and f["n_images"] == 2 and f["is_dataset"]
    assert Path(f["path"], "images", "a.png").read_bytes() == png
    assert any(it["path"] == f["path"] for it in client.get("/api/sources", params={"force": True}).json()["items"])
    m = _create(client, f["path"])[0]
    assert m["n_images"] == 2
    # 같은 이름은 다시 못 올림
    assert client.post("/api/uploads", headers=hdr("가"), json={"name": "upl", "n_files": 1, "total_bytes": 1}).status_code == 409
    # 가져오기 폴더가 데이터셋 안이면 올려도 목록에 안 보이므로 거절, 설정에서도 막는다
    from mrweb.config import CFG
    old = CFG.import_root
    CFG.import_root = f["path"]
    try:
        r = client.post("/api/uploads", headers=hdr("가"), json={"name": "x2", "n_files": 1, "total_bytes": 1})
        assert r.status_code == 400 and "데이터셋" in r.json()["detail"]
    finally:
        CFG.import_root = old
    r = client.put("/api/settings", headers=hdr("가"), json={"import_root": str(Path(f["path"]) / "sub")})
    assert r.status_code == 400 and "원본 목록에 보이지 않습니다" in r.json()["detail"]


def _pdir(pid):
    from mrweb.config import CFG
    return CFG.projects_dir / pid


def test_settings(client, tmp_root, monkeypatch):
    from mrweb import config
    s = client.get("/api/settings").json()
    assert "data_roots" in s["env_locked"]                          # 시험은 환경변수로 정함 → 화면에서 못 바꿈
    assert client.put("/api/settings", headers=hdr("가"), json={"data_roots": ["/tmp"]}).status_code == 400
    r = client.put("/api/settings", headers=hdr("가"), json={"scan_depth": 4, "import_root": str(tmp_root / "data" / "imported")})
    assert r.status_code == 200, r.text
    assert r.json()["values"]["scan_depth"] == 4 and (tmp_root / "data" / "imported").is_dir()
    saved = json.loads(config.CONFIG_PATH.read_text())
    assert saved["scan_depth"] == 4 and saved["_updated"]["by"] == "가"
    assert client.put("/api/settings", headers=hdr("가"), json={"import_root": "/var/tmp"}).status_code == 400   # 데이터 폴더 밖
    assert client.put("/api/settings", headers=hdr("가"), json={"model_url": "ftp://x"}).status_code == 400
    # 환경변수가 없을 때: 프로젝트 폴더 바꾸기 (데이터 폴더 안은 거절), 시스템 폴더 거절
    monkeypatch.setattr(config, "env_locked", lambda: [])
    old = str(config.CFG.projects_dir)
    assert client.put("/api/settings", headers=hdr("가"), json={"projects_root": str(tmp_root / "data" / "pp")}).status_code == 400
    assert client.put("/api/settings", headers=hdr("가"), json={"data_roots": ["/etc"]}).status_code == 400
    r = client.put("/api/settings", headers=hdr("가"), json={"projects_root": str(tmp_root / "projects2")})
    assert r.status_code == 200 and r.json()["resolved"]["projects_root"] == str(tmp_root / "projects2")
    assert client.get("/api/projects").json()["items"] == []
    assert client.put("/api/settings", headers=hdr("가"), json={"projects_root": old}).status_code == 200
    assert client.get("/api/projects").json()["items"]
    # 잠금
    monkeypatch.setattr(config.CFG, "settings_editable", False)
    assert client.put("/api/settings", headers=hdr("가"), json={"scan_depth": 3}).status_code == 403
    monkeypatch.setattr(config.CFG, "settings_editable", True)
    client.put("/api/settings", headers=hdr("가"), json={"scan_depth": 3, "import_root": ""})
