"""Test tầng app của tầng 2 (M5) với engine giả (tests/fake_stage2.py). Ảnh tổng hợp, không ảnh thật."""
import csv
import json
import sys
import time
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_stage2  # noqa: E402

# (tên, chuỗi, nhóm nhỏ, người, điểm, cờ)
SPEC = [("a1", 0, 0, 1, 0.9, {}), ("a2", 0, 0, 1, 0.7, {"close": True}), ("a3", 0, 1, 1, 0.6, {}),
        ("b1", 1, 0, 2, 0.8, {}), ("b2", 1, 1, 2, 0.4, {"blur": True}), ("b3", 1, 2, None, 0.5, {}),
        ("c1", 2, 0, None, 0.7, {"reject": True}), ("c2", 2, 1, 3, 0.65, {}),
        ("d1", 3, 0, 4, 0.55, {})]
STAGE2_KEYS = {"version", "stage1_fingerprint", "feature_version", "params", "items", "series",
               "pairs", "filter", "overrides"}
ITEM_KEYS = {"file", "series", "subgroup", "persons", "phase", "kind", "q", "q01", "parts",
             "rank_in_subgroup", "faults", "reject", "close", "stage1_manual"}


@pytest.fixture()
def album(tmp_path, monkeypatch):
    from culler.engine import learn
    monkeypatch.setattr(learn, "HOME_DIR", tmp_path / "home")
    f = tmp_path / "album"
    (f / ".culler").mkdir(parents=True)
    feats, groups = {}, []
    for k, (name, sc, sub, person, q, flags) in enumerate(SPEC):
        p = f / f"{name}.jpg"
        Image.new("RGB", (64, 48), (20 * k, 255 - 20 * k, 7 * k)).save(p)
        feats[f"{p}|1|2"] = {"path": str(p), "phash": f"{k:016x}", "scene": sc, "sub": sub,
                             "person": person, "q": q, **flags}
    # một nhóm tầng 1 có 2 ảnh: ảnh "x2" không được giữ ở tầng 1
    px = f / "x2.jpg"
    Image.new("RGB", (64, 48), (1, 2, 3)).save(px)
    feats[f"{px}|1|2"] = {"path": str(px), "phash": "f" * 16, "scene": 3, "sub": 1, "person": 4, "q": 0.2}
    for p in sorted(f.glob("*.jpg")):
        if p.name == "x2.jpg":
            continue
        members = [str(p)] + ([str(px)] if p.name == "d1.jpg" else [])
        groups.append({"id": len(groups), "key": f"k{len(groups)}", "members": members, "keep": 0,
                       "status": "auto", "chosen": None, "use_case": "single", "need_review": False,
                       "faults": [[] for _ in members], "reasons": []})
    (f / ".culler" / "features.json").write_text(json.dumps(feats))
    sess = {"id": "sid", "folder": str(f), "out_dir": str(tmp_path / "album_da_loc"), "groups": groups,
            "errors": {}, "mode": "auto"}
    (f / ".culler" / "session.json").write_text(json.dumps(sess))
    eng, calls, seen = fake_stage2.install(monkeypatch)
    return f, calls, seen


def heavy(calls):
    return {k: calls[k] for k in fake_stage2.HEAVY if calls[k]}


def snapshot(folder):
    return {p: p.read_bytes() for p in folder.rglob("*") if p.is_file() and ".culler" not in p.parts}


# ------------------------------------------------------------------ pipeline
def test_refine_contract_and_cache(album):
    from culler.app import stage2_pipeline as S2
    from culler.app.pipeline import load_session
    f, calls, _ = album
    blk = S2.refine(f, 2)
    st = load_session(f)["stage2"]
    assert STAGE2_KEYS <= set(st) and st["version"] == 1 and st["stale"] is False
    assert len(st["items"]) == 9                           # x2 không được giữ ở tầng 1
    for it in st["items"].values():
        assert ITEM_KEYS <= set(it) and Path(it["file"]).is_file()
    assert set(st["filter"]) >= {"level", "drop_rejects", "keep", "decisions", "queue"}
    assert st["filter"]["level"] == 2 and st["filter"]["counts"] == {"1": 8, "2": 5, "3": 4}
    assert set(st["overrides"]) >= {"pin", "ban", "keep", "drop", "pair_answers"}
    assert st["params"]["X"] == 1 and st["feature_version"] == "s2-test"
    assert all(isinstance(v, list) for v in st["pairs"].values())
    json.dumps(st)
    assert calls["structure"] == 1 and calls["evaluate"] == 1 and calls["person"] == 1
    assert (f / ".culler" / "stage2" / "core.json").is_file()
    assert not list((f / ".culler" / "stage2").glob("*.pkl"))
    # đổi mức: không tính lại bước nặng, < 1 s
    calls.clear()
    t0 = time.time()
    for lv in (1, 3, 2):
        S2.refine(f, lv)
    assert time.time() - t0 < 1.0
    assert heavy(calls) == {} and calls["select_level"] >= 3
    # sau khởi động lại (mất bộ nhớ): đọc cache đĩa, vẫn không tính lại
    S2.clear_memory()
    calls.clear()
    blk = S2.refine(f, 3, drop_rejects=True)
    assert heavy(calls) == {}
    assert len(blk["filter"]["keep"]) == 3                 # ảnh lỗi đại diện chuỗi bị bỏ


def test_topn_change_n_does_not_rerun(album):
    from culler.app import stage2_pipeline as S2
    f, calls, _ = album
    blk = S2.topn(f, n=3)
    t = blk["topn"]
    assert t["n"] == 3 and len(t["order"]) == 9 and calls["rank_topn"] == 1
    assert t["summary"]["selected"] == 3 and "Đã chọn 3/9 ảnh" in t["summary"]["line"]
    calls.clear()
    blk2 = S2.topn(f, n=5)
    assert calls["rank_topn"] == 0 and heavy(calls) == {}
    assert blk2["topn"]["order"][:3] == t["order"][:3]       # lồng nhau
    blk3 = S2.topn(f, pct=50)
    assert blk3["topn"]["n"] == 4 and calls["rank_topn"] == 0
    S2.topn(f, n=4, options={"balance": 1.5})
    assert calls["rank_topn"] == 1                           # đổi λ -> chạy lại bước 9 (rẻ)
    with pytest.raises(S2.Stage2Error):
        S2.topn(f, n=0)


def test_topn_edits_pin_ban_swap(album):
    from culler.app import stage2_pipeline as S2
    from culler.engine import learn
    f, calls, _ = album
    blk = S2.topn(f, n=3)
    order = blk["topn"]["order"]
    x = order[0]
    calls.clear()
    b = S2.topn_edit(f, {"ban": x})
    assert x not in b["topn"]["order"][:3] and calls["rank_topn"] == 1 and heavy(calls) == {}
    assert b["_extra"]["msg"].startswith("Đã thay bằng ảnh")
    last = b["topn"]["order"][-1]
    b = S2.topn_edit(f, {"pin": last})
    assert b["topn"]["order"][0] == last and last in b["overrides"]["pin"]
    sel, rest = b["topn"]["order"][:3], b["topn"]["order"][3:]
    b = S2.topn_edit(f, {"swap": [sel[1], rest[0]]})
    assert b["topn"]["order"][1] == rest[0] and len(b["topn"]["order"][:3]) == 3
    S2.topn(f, n=2)
    S2.topn_edit(f, {"pin": b["topn"]["order"][5]})
    with pytest.raises(S2.Stage2Error, match="ghim"):
        S2.topn_edit(f, {"pin": b["topn"]["order"][6]})
    b = S2.topn_edit(f, {"reset": True})
    assert b["overrides"]["pin"] == [] and b["overrides"]["ban"] == []
    assert isinstance(learn.stage2_counts(), dict)


def test_refine_edit_and_pair(album):
    from culler.app import stage2_pipeline as S2
    from culler.engine import learn
    f, calls, seen = album
    blk = S2.refine(f, 1)
    keep = blk["filter"]["keep"]
    dropped = [i for i in blk["items"] if i not in keep]
    b = S2.refine_edit(f, {"drop": keep[0]})
    assert keep[0] not in b["filter"]["keep"] and b["filter"]["decisions"][keep[0]]["keep"] is False
    b = S2.refine_edit(f, {"keep": dropped[0]})
    assert dropped[0] in b["filter"]["keep"]
    # đổi đại diện trong cùng nhóm nhỏ -> s2_pick
    sub = b["items"][dropped[0]]["subgroup"]
    rep = next(i for i in b["filter"]["keep"] if b["items"][i]["subgroup"] == sub and i != dropped[0])
    b = S2.refine_edit(f, {"swap_best": [rep, dropped[0]]})
    assert rep not in b["filter"]["keep"] and dropped[0] in b["filter"]["keep"]
    assert learn.stage2_counts().get("s2_pick") == 1
    b = S2.refine_edit(f, {"reset": True})
    assert sorted(b["filter"]["keep"]) == sorted(keep)
    # hàng đợi: trả lời "cùng" -> must-link -> dựng lại cấu trúc (không tính lại đặc trưng người)
    a, c, _ = b["filter"]["queue"][0]
    calls.clear()
    b = S2.refine_pair(f, a, c, "same")
    assert calls["structure"] == 1 and calls["person"] == 0 and calls["main_subjects"] == 0
    assert seen["must"] == [sorted([a, c])]
    assert b["filter"]["queue"] == []                        # đã trả lời -> ra khỏi hàng đợi
    assert b["items"][a]["series"] == b["items"][c]["series"]
    assert learn.stage2_counts().get("s2_pair") == 1
    b = S2.refine_pair(f, a, c, "diff")
    assert seen["cannot"] == [sorted([a, c])] and seen["must"] == []
    with pytest.raises(S2.Stage2Error):
        S2.refine_pair(f, a, c, "maybe")


def test_locked_album_not_learned(album, monkeypatch):
    from culler.app import stage2_pipeline as S2
    from culler.engine import learn
    f, _, _ = album
    monkeypatch.setattr(S2, "_is_locked", lambda folder: True)
    b = S2.refine(f, 1)
    a, c, _ = b["filter"]["queue"][0]
    S2.refine_pair(f, a, c, "same")
    assert learn.stage2_counts() == {}


def test_stale_when_stage1_changes(album):
    from culler.app import pipeline, stage2_pipeline as S2
    f, calls, _ = album
    S2.refine(f, 2)
    blk = S2.topn(f, n=3)
    pin = blk["topn"]["order"][4]
    S2.topn_edit(f, {"pin": pin})
    assert S2.check_stale(f) is False
    # đổi tên file: dấu vân tay nội dung không đổi -> không cũ
    sess = pipeline.load_session(f)
    assert S2.status(f)["stale"] is False

    def choose_other(s):          # người dùng chọn ảnh khác ở tầng 1
        g = next(g for g in s["groups"] if len(g["members"]) == 2)
        g["chosen"], g["status"] = [1], "reviewed"
    pipeline.update_session(f, choose_other)
    assert S2.check_stale(f) is True
    assert pipeline.load_session(f)["stage2"]["stale"] is True
    assert S2.series_view(f, "filter")["stale"] is True
    calls.clear()
    blk = S2.refine(f, 2)
    assert calls["structure"] == 1 and blk["stale"] is False
    assert pin in blk["overrides"]["pin"]                    # ghi đè tay giữ theo id
    assert any(Path(v["file"]).name == "x2.jpg" for v in blk["items"].values())


def test_quick_fp_rename_only(album):
    """Đổi đường dẫn nhưng nội dung y hệt: không dựng lại cấu trúc."""
    from culler.app import pipeline, stage2_pipeline as S2
    f, calls, _ = album
    S2.refine(f, 2)
    pipeline.update_session(f, lambda s: s["groups"][0].update(key="khac"))
    calls.clear()
    S2.refine(f, 2)
    assert calls["load_inputs"] == 1 and calls["structure"] == 0


# ------------------------------------------------------------------ xuất
def test_export_stage2(album):
    from culler.app import export, stage2_pipeline as S2
    f, _, _ = album
    before = snapshot(f)
    S2.refine(f, 2)
    r = export.export(f, stage="filter")
    out = Path(r["out"])
    assert out == f.parent / "album_loc_manh" and r["copied"] == 5
    assert len(list(out.glob("*.jpg"))) == 5
    rows = list(csv.reader(open(r["report"], encoding="utf-8-sig")))
    assert rows[0] == export.STAGE2_COLUMNS and len(rows) == 1 + 9
    S2.topn(f, n=4)
    r = export.export(f, stage="topn")
    out = Path(r["out"])
    assert out == f.parent / "album_top4" and len(list(out.glob("*.jpg"))) == 4
    rows = list(csv.reader(open(r["report"], encoding="utf-8-sig")))
    h = rows[0]
    assert sum(1 for x in rows[1:] if x[h.index("topn_selected")] == "có") == 4
    assert [x[h.index("topn_rank")] for x in rows[1:5]] == ["1", "2", "3", "4"]
    # trùng thư mục xuất tầng 1 -> từ chối; --force mới được
    s1 = f.parent / "album_da_loc"
    with pytest.raises(export.SameAsStage1Error):
        export.export(f, s1, stage="topn")
    assert not s1.exists()
    r = export.export(f, s1, stage="topn", force=True)
    assert r["copied"] == 4
    with pytest.raises(ValueError):
        export.export(f, f / "ben_trong", stage="topn")
    assert snapshot(f) == before                              # ảnh gốc không bị chạm


def test_export_requires_run(album):
    from culler.app import export
    f, _, _ = album
    with pytest.raises(FileNotFoundError):
        export.export(f, stage="filter")


# ------------------------------------------------------------------ API
def wait_job(c):
    for _ in range(200):
        st = c.get("/api/status").get_json()
        if st["job"]["state"] != "running":
            return st
        time.sleep(0.02)
    raise AssertionError("job treo")


def test_api_flow(album):
    from culler.app.server import create_app
    f, calls, _ = album
    c = create_app(f).test_client()
    assert c.get("/").status_code == 200
    assert c.get("/series").status_code == 200
    st = c.get("/api/stage2/status").get_json()
    assert st["stage1_done"] and st["engine"] and not st["has"]
    assert c.get("/api/series?view=filter").status_code == 404
    assert c.post("/api/refine", json={"level": 7}).status_code == 400
    r = c.post("/api/refine", json={"level": 2}).get_json()
    assert r["background"] is True
    assert wait_job(c)["job"]["state"] == "done"
    st = c.get("/api/stage2/status").get_json()
    assert st["filter"]["kept"] == 5 and st["filter"]["counts"]["3"] == 4
    calls.clear()
    r = c.post("/api/refine", json={"level": 1}).get_json()   # đổi mức: đồng bộ, không nặng
    assert r["background"] is False and r["status"]["filter"]["kept"] == 8 and heavy(calls) == {}
    v = c.get("/api/series?view=filter").get_json()
    assert len(v["items"]) == 9 and v["series"] and v["queue"] and v["filter"]["level"] == 1
    it = next(iter(v["items"].values()))
    assert {"file", "keep", "reason", "parts", "q01"} <= set(it)
    assert c.get("/img", query_string={"p": it["file"]}).status_code == 200
    kid = next(i for i, x in v["items"].items() if x["keep"])
    assert c.post("/api/refine/edit", json={"drop": kid}).get_json()["ok"]
    assert c.get("/api/series?view=filter").get_json()["items"][kid]["keep"] is False
    assert c.post("/api/refine/edit", json={"bogus": 1}).status_code == 400
    q = v["queue"][0]
    assert c.post("/api/refine/pair", json={"a": q["a"], "b": q["b"], "answer": "skip"}).get_json()["ok"]
    assert c.get("/api/series?view=filter").get_json()["queue"] == []
    r = c.post("/api/topn", json={"n": 3, "balance": 1.0, "options": {"per_person_min": True}}).get_json()
    assert r["background"] is False
    v = c.get("/api/series?view=topn").get_json()
    assert v["topn"]["n"] == 3 and len(v["topn"]["order"]) == 9
    calls.clear()
    assert c.post("/api/topn", json={"n": 5}).get_json()["status"]["topn"]["n"] == 5
    assert calls["rank_topn"] == 0
    x = v["topn"]["order"][0]
    r = c.post("/api/topn/edit", json={"ban": x}).get_json()
    assert r["ok"] and "Đã thay bằng ảnh" in r["msg"]
    assert c.post("/api/topn", json={"n": "abc"}).status_code == 400
    r = c.post("/api/export", json={"stage": "topn"}).get_json()
    assert r["copied"] == 5 and r["out"].endswith("album_top5")
    s1 = str(f.parent / "album_da_loc")
    r = c.post("/api/export", json={"stage": "filter", "out": s1})
    assert r.status_code == 409 and r.get_json()["need_confirm"]
    r = c.post("/api/export", json={"stage": "filter", "out": s1, "force": True})
    assert r.status_code == 200


# ------------------------------------------------------------------ CLI
def test_cli(album, capsys):
    from culler.app.cli import main
    f, _, _ = album
    main(["refine", str(f), "--level", "3"])
    out = capsys.readouterr().out
    assert "Rất mạnh" in out and "còn 4 / 9 ảnh" in out
    main(["topn", str(f), "--pct", "50", "--balance", "0.5"])
    assert "Đã chọn 4/9 ảnh" in capsys.readouterr().out
    main(["export", str(f), "--stage", "topn"])
    assert (f.parent / "album_top4").is_dir()
    with pytest.raises(SystemExit):
        main(["export", str(f), "--stage", "topn", "--out", str(f.parent / "album_da_loc")])
    main(["export", str(f), "--stage", "topn", "--out", str(f.parent / "album_da_loc"), "--force"])
    with pytest.raises(SystemExit):
        main(["topn", str(f)])                                # thiếu --n / --pct
    with pytest.raises(SystemExit):
        main(["refine", str(f), "--level", "5"])


def test_topn_within_filter_and_manual(album):
    from culler.app import pipeline, stage2_pipeline as S2
    f, calls, _ = album
    blk = S2.refine(f, 3)
    keep = set(blk["filter"]["keep"])
    b = S2.topn(f, n=2, options={"within_filter": True})
    assert set(b["topn"]["order"]) <= keep and b["topn"]["options"]["within_filter"] is True
    # ảnh chọn tay ở tầng 1 + "Luôn lấy ảnh tôi đã chọn tay" -> ghim
    pipeline.update_session(f, lambda s: s["groups"][-1].update(chosen=[0], status="reviewed"))
    b = S2.topn(f, n=2, options={"within_filter": False, "always_manual": True})
    man = [i for i, v in b["items"].items() if v["stage1_manual"]]
    assert man and set(man) <= set(b["topn"]["order"][:2])


def test_lockbox_blocks_learning(album, monkeypatch):
    """Album khoá theo sổ lockbox (stage2_labels.is_locked) -> không ghi learn."""
    from culler.app import stage2_labels, stage2_pipeline as S2
    from culler.engine import learn
    f, _, _ = album
    assert S2._is_locked(f) is False
    monkeypatch.setattr(stage2_labels, "load_registry",
                        lambda: {"albums": {"L1": {"role": "lock", "hash": "h"}}})
    monkeypatch.setattr(stage2_labels, "album_index", lambda folder, with_feats=False: {"hash": "h", "ids": []})
    monkeypatch.setattr(stage2_labels, "find_album", lambda h, ids, reg: reg["albums"]["L1"])
    assert S2._is_locked(f) is True
    b = S2.refine(f, 1)
    a, c, _ = b["filter"]["queue"][0]
    S2.refine_pair(f, a, c, "same")
    sub = next(v["subgroup"] for v in b["items"].values()
               if sum(1 for w in b["items"].values() if w["subgroup"] == v["subgroup"]) > 1)
    ids = [i for i, v in b["items"].items() if v["subgroup"] == sub]
    S2.refine_edit(f, {"swap_best": [ids[0], ids[1]]})
    assert learn.stage2_counts() == {}


def test_reason_tokens_rendered(album):
    """Token {#id} trong lý do của engine được thay bằng tên file ở API và report.csv."""
    from culler.app import export, stage2_pipeline as S2
    f, _, _ = album
    S2.refine(f, 1)
    v = S2.series_view(f, "filter")
    reasons = [x["reason"] for x in v["items"].values() if x.get("reason")]
    assert reasons and not any("{#" in r for r in reasons)
    assert any(".jpg" in r for r in reasons)
    r = export.export(f, stage="filter")
    text = Path(r["report"]).read_text(encoding="utf-8-sig")
    assert "{#" not in text and "Đã có ảnh đại diện a1.jpg" in text


# ------------------------------------------------------------------ sửa theo phản biện M6
def test_lock_check_fail_closed(album, monkeypatch):
    """Kiểm khoá bị lỗi -> coi như khoá -> không ghi learn."""
    from culler.app import stage2_labels, stage2_pipeline as S2
    from culler.engine import learn
    f, _, _ = album

    def boom():
        raise OSError("không đọc được sổ lockbox")
    monkeypatch.setattr(stage2_labels, "load_registry", boom)
    assert S2._is_locked(f) is True
    b = S2.refine(f, 1)
    a, c, _ = b["filter"]["queue"][0]
    S2.refine_pair(f, a, c, "same")
    assert learn.stage2_counts() == {}


def test_concurrent_edits_not_lost(album, monkeypatch):
    """Hai luồng "giữ A" và "bỏ B" song song: cả hai thay đổi đều còn."""
    import threading
    from culler.app import stage2_pipeline as S2
    from culler.app.pipeline import load_session
    f, _, _ = album
    S2.refine(f, 2)
    ids = sorted(load_session(f)["stage2"]["items"])
    orig = S2._overrides

    def slow(st):
        r = orig(st)
        time.sleep(0.2)
        return r
    monkeypatch.setattr(S2, "_overrides", slow)
    errs = []

    def run(d):
        try:
            S2.refine_edit(f, d)
        except Exception as e:       # pragma: no cover
            errs.append(e)
    t1 = threading.Thread(target=run, args=({"keep": ids[0]},))
    t2 = threading.Thread(target=run, args=({"drop": ids[1]},))
    t1.start(); time.sleep(0.05); t2.start(); t1.join(); t2.join()
    assert not errs
    st = load_session(f)["stage2"]
    assert ids[0] in st["overrides"]["keep"] and ids[1] in st["overrides"]["drop"]
    assert ids[0] in st["filter"]["keep"] and ids[1] not in st["filter"]["keep"]


def test_export_refuses_custom_stage1_dir(album, tmp_path):
    """Tầng 1 xuất ra thư mục TỰ CHỌN (--out) -> tầng 2 vẫn nhận ra (manifest tầng 1) và từ chối;
    có --force thì vẫn không xoá/ghi đè file nào của tầng 1."""
    from culler.app import export, stage2_pipeline as S2
    f, _, _ = album
    y = tmp_path / "tu_chon"
    r1 = export.export(f, y)                         # tầng 1, như cũ
    s1_files = {p.name: p.read_bytes() for p in y.glob("*.jpg")}
    s1_report = (y / "report.csv").read_bytes()
    assert len(s1_files) == 9 and r1["copied"] == 9
    S2.topn(f, n=3)
    with pytest.raises(export.SameAsStage1Error):
        export.export(f, y, stage="topn")
    r = export.export(f, y, stage="topn", force=True)
    assert r["removed"] == 0
    assert {p.name: p.read_bytes() for p in y.glob("*.jpg")} == s1_files   # dùng lại bản chép tầng 1
    assert (y / "report.csv").read_bytes() == s1_report and (y / "report_topn.csv").is_file()
    S2.topn(f, n=1)
    r = export.export(f, y, stage="topn", force=True)
    assert r["removed"] == 0 and {p.name for p in y.glob("*.jpg")} == set(s1_files)
    # thư mục riêng của tầng 2: manifest riêng, xuất lại không bị coi là thư mục tầng 1
    out = Path(export.export(f, stage="topn")["out"])
    assert (out / export.MANIFEST_S2).is_file() and not (out / export.MANIFEST).exists()
    export.export(f, stage="topn")


def test_label_get_does_not_change_folder(album, tmp_path):
    """GET /label?folder=… và /api/label?folder=… không đổi thư mục của server; chỉ POST JSON đổi."""
    from culler.app.server import create_app
    f, _, _ = album
    app = create_app(f)
    st = app.config["CULLER_STATE"]
    c = app.test_client()
    other = tmp_path / "khac"
    other.mkdir()
    assert c.get("/label", query_string={"folder": str(other)}).status_code == 200
    assert st["folder"] == f.resolve()
    r = c.get("/api/label", query_string={"folder": str(other)})
    assert r.status_code == 409 and r.get_json()["need_open"] and st["folder"] == f.resolve()
    r = c.post("/api/label", query_string={"folder": str(other)}, json={"labels": {}})
    assert r.status_code == 409 and st["folder"] == f.resolve()
    assert c.post("/api/label/open", data="folder=" + str(other)).status_code == 400   # không phải JSON
    assert c.post("/api/label/open", json={"folder": str(other)}).status_code == 404  # chưa có tầng 1
    assert st["folder"] == f.resolve()
    # thư mục có phiên tầng 1 -> POST JSON mới đổi được
    (other / ".culler").mkdir()
    (other / ".culler" / "session.json").write_text(json.dumps({"groups": [], "folder": str(other)}))
    assert c.post("/api/label/open", json={"folder": str(other)}).get_json()["ok"]
    assert st["folder"] == other.resolve()
