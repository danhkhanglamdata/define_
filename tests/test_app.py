"""Test tầng app với engine giả (tests/fake_engine.py)."""
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_engine  # noqa: E402


@pytest.fixture()
def folder(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "culler.engine", None)  # restored by monkeypatch
    for k in list(sys.modules):
        if k.startswith("culler.engine"):
            monkeypatch.delitem(sys.modules, k, raising=False)
    fake_engine.install()
    monkeypatch.setenv("CULLER_WORKERS", "0")
    f = tmp_path / "ảnh"
    (f / "sub").mkdir(parents=True)
    (f / ".hidden").mkdir()
    def mk(p, size=(100, 80)): Image.new("RGB", size, (200, 10, 10)).save(p)
    mk(f / "a_1.jpg", (200, 160)); mk(f / "a_2.jpg", (100, 80))          # nhóm scene
    mk(f / "sub" / "person_1.jpg"); mk(f / "sub" / "person_2.jpg")        # nhóm người -> cần duyệt
    mk(f / "blur_1.png"); mk(f / "ok_1.jpg"); mk(f / ".hidden" / "x_1.jpg")
    (f / "broken_1.jpg").write_bytes(b"not an image")
    (f / "note.txt").write_text("x")
    return f


def run(folder, mode="balanced", out=None):
    from culler.app import pipeline
    from culler.config import Settings
    return pipeline.analyze(folder, Settings(mode=mode), out_dir=out, workers=0)


def test_pipeline_merge_and_cache(folder):
    s = run(folder)
    assert len(s["groups"]) == 4 and len(s["errors"]) == 1
    assert sorted(g["use_case"] for g in s["groups"]) == ["UC2", "UC3", "UC5", "single"]
    pend = [g for g in s["groups"] if g["status"] == "pending"]
    assert len(pend) == 2
    from culler.app import pipeline
    cache = json.loads((folder / ".culler" / "features.json").read_text())
    assert len(cache) == 6 and not any("broken" in k for k in cache)
    g = next(g for g in pend if g["use_case"] == "UC3")
    pipeline.update_session(folder, lambda ss: ss["groups"][g["id"]].update(chosen=[1], status="reviewed"))
    s2 = run(folder)
    g2 = next(x for x in s2["groups"] if x["key"] == g["key"])
    assert g2["status"] == "reviewed" and g2["chosen"] == [1]
    assert s2["id"] == s["id"]


def test_export(folder, tmp_path):
    s = run(folder)
    from culler.app import export
    r = export.export(folder)
    out = Path(r["out"])
    assert out == folder.parent / (folder.name + "_da_loc")
    names = sorted(str(p.relative_to(out)) for p in out.rglob("*.jpg")) + \
            sorted(str(p.relative_to(out)) for p in out.rglob("*.png"))
    assert "a_1.jpg" in names and "a_2.jpg" not in names and "sub/person_1.jpg" in names
    assert "blur_1.png" not in names           # UC5 keep=None -> bỏ
    rows = list(csv.reader(open(r["report"], encoding="utf-8-sig")))
    assert rows[0][0] == "group" and len(rows) == 1 + 7   # + ảnh không đọc được: vẫn giữ, ghi rõ
    assert "broken_1.jpg" in names
    r2 = export.export(folder)                  # chạy lại: không nhân đôi
    assert r2["copied"] == 0 and not list(out.rglob("* (1)*"))
    # trùng tên khác nội dung -> hậu tố
    (out / "ok_1.jpg").write_bytes(b"other")
    r3 = export.export(folder)
    assert (out / "ok_1 (1).jpg").exists() and (out / "ok_1.jpg").read_bytes() == b"other"
    with pytest.raises(ValueError):
        export.export(folder, folder)
    with pytest.raises(ValueError):                # đầu ra nằm TRONG thư mục gốc
        export.export(folder, folder / "ket_qua")


def test_reexport_removes_unchosen_copies(folder):
    """Đổi lựa chọn rồi xuất lại: bản chép cũ không còn được chọn bị xoá -> vẫn 1 ảnh / cảnh.
    Ảnh gốc không bị đụng tới."""
    from culler.app import export, pipeline
    run(folder)
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file() and ".culler" not in p.parts}
    out = Path(export.export(folder)["out"])
    s = pipeline.load_session(folder)
    g = next(g for g in s["groups"] if len(g["members"]) > 1)
    other = next(i for i in range(len(g["members"])) if i != g["keep"])

    def pick(sess):
        sess["groups"][g["id"]]["chosen"] = [other]
        sess["groups"][g["id"]]["status"] = "reviewed"
    pipeline.update_session(folder, pick)
    r = export.export(folder)
    assert r["removed"] == 1
    kept = Path(g["members"][other]).name
    dropped = Path(g["members"][g["keep"]]).name
    names = {p.name for p in out.rglob("*") if p.is_file()}
    assert kept in names and dropped not in names
    after = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file() and ".culler" not in p.parts}
    assert before == after


def test_server_flow(folder):
    from culler.app.server import create_app
    app = create_app()
    c = app.test_client()
    assert c.get("/").status_code == 200
    assert c.post("/api/start", json={"folder": "/nonexistent"}).status_code == 400
    assert c.post("/api/start", json={"folder": str(folder), "mode": "balanced"}).status_code == 200
    for _ in range(100):
        st = c.get("/api/status").get_json()
        if st["job"]["state"] != "running":
            break
        time.sleep(0.1)
    assert st["job"]["state"] == "done", st
    assert st["summary"]["pending"] == 2 and st["summary"]["photos"] == 6
    gs = c.get("/api/groups?filter=pending&detail=1").get_json()["groups"]
    g3 = next(g for g in gs if g["use_case"] == "UC3")
    p = g3["members"][0]
    assert c.get("/img", query_string={"p": p, "s": "abc"}).status_code == 200
    assert c.get("/img", query_string={"p": p, "s": "99999"}).status_code == 200
    assert c.get("/img", query_string={"p": "/etc/passwd"}).status_code == 404
    assert c.get("/api/group/99").status_code == 404
    assert c.get("/api/group/x").status_code == 400
    assert c.post("/api/choose", json={"group": g3["id"], "chosen": [0, 1]}).status_code == 400
    assert c.post("/api/choose", json={"group": g3["id"], "chosen": []}).status_code == 400
    r = c.post("/api/choose", json={"group": g3["id"], "chosen": [g3["keep"]]}).get_json()
    assert r["agreed"] is True and len(fake_engine.CALLS["record"]) == 1
    g5 = next(g for g in gs if g["use_case"] == "UC5")
    r = c.post("/api/choose", json={"group": g5["id"], "chosen": []}).get_json()
    assert r["ok"] and r["agreed"] is True
    assert c.get("/api/status").get_json()["summary"]["pending"] == 0
    x = c.post("/api/export", json={}).get_json()
    assert x["copied"] == 4, x     # a_1, person_1 or 2 (chosen), ok_1, broken_1 (không đọc được)
    for _ in range(10):
        c.post("/api/choose", json={"group": g3["id"], "chosen": [0]})
    assert fake_engine.CALLS["train"] >= 1
