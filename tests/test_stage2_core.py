"""Tầng 2 — test đơn vị lõi: ids, items, subjects (không cần ảnh thật)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from culler.engine.stage2 import ids, items as items_mod, subjects  # noqa: E402
from stage2_fixtures import base_feat, make_album, make_face, make_pose  # noqa: E402

P = ids.load_params()


# ---------------------------------------------------------------- ids
def test_strip_forbidden_removes_all():
    feat = {k: 1 for k in ids.FORBIDDEN_KEYS}
    feat.update({"sharpness": 3.0, "faces": []})
    out = ids.strip_forbidden(feat)
    assert out == {"sharpness": 3.0, "faces": []}
    assert "path" in feat, "không được sửa dict gốc"
    for k in ("path", "timestamp", "mtime", "file_size"):
        assert k in ids.FORBIDDEN_KEYS


def test_content_id_stable_and_content_based(tmp_path):
    a = tmp_path / "a.jpg"
    a.write_bytes(b"\x00\x01noi dung" * 1000)
    cid = ids.content_id(a)
    assert len(cid) == 20 and all(c in "0123456789abcdef" for c in cid)
    b = tmp_path / "khac" / "ten_moi.JPG"
    b.parent.mkdir()
    b.write_bytes(a.read_bytes())
    import os
    os.utime(b, (1, 1))
    assert ids.content_id(b) == cid, "đổi tên/đổi mtime không được đổi id"
    assert ids.content_id(a, chunk=7) == cid, "id không phụ thuộc kích thước khối đọc"
    b.write_bytes(a.read_bytes() + b"x")
    assert ids.content_id(b) != cid


def test_rank01_ties_and_edges():
    r = ids.rank01([3.0, 1.0, 3.0, 2.0])
    assert r[0] == r[2]
    assert r[1] == 0.0
    assert r[0] == pytest.approx((3.5 - 1) / 3)
    assert r[3] == pytest.approx(1 / 3)
    assert list(ids.rank01([7.0])) == [0.5]
    assert len(ids.rank01([])) == 0
    assert list(ids.rank01([2, 2, 2])) == [0.5, 0.5, 0.5]


def test_rank01_permutation_equivariant():
    rng = np.random.default_rng(0)
    v = rng.integers(0, 5, 30).astype(float)
    perm = rng.permutation(30)
    assert np.allclose(ids.rank01(v)[perm], ids.rank01(v[perm]))


def test_tie_key_and_sort():
    its = [{"id": "b", "phash": "1"}, {"id": "a", "phash": "1"}, {"id": "c", "phash": "0"}]
    assert [it["id"] for it in sorted(its, key=ids.tie_key)] == ["c", "a", "b"]
    assert [it["id"] for it in ids.sort_items(its)] == ["a", "b", "c"]
    assert ids.tie_key({"id": "z"}) == ("", "z")


def test_load_params_nested_overrides():
    base = ids.load_params()
    p = ids.load_params({"W": {"size": 9.0}, "AUTODROP_P": {"2": 0.42}, "THETA_SEQ": 0.33})
    assert p["W"]["size"] == 9.0
    assert p["W"]["face"] == base["W"]["face"], "ghi đè lồng nhau phải giữ khoá anh em"
    assert p["AUTODROP_P"] == {**base["AUTODROP_P"], "2": 0.42}
    assert p["THETA_SEQ"] == 0.33
    assert ids.load_params()["W"]["size"] == base["W"]["size"], "overrides không làm bẩn mặc định"


# ---------------------------------------------------------------- items
def test_make_items_merges_duplicates_and_sorts(tmp_path):
    rng = np.random.default_rng(1)
    f1 = base_feat(rng, path="/x/1.jpg", timestamp=5)
    f2 = base_feat(rng, path="/x/2.jpg", timestamp=1)
    its = items_mod.make_items([("bb", f1, None, False), ("aa", f2, None, False), ("bb", f1, None, True)])
    assert [it["id"] for it in its] == ["aa", "bb"]
    assert its[1]["stage1_manual"] is True
    assert its[0]["tok"] is None and its[0]["cell"] is None
    assert np.linalg.norm(its[0]["emb"]) == pytest.approx(1.0, abs=1e-4)
    for it in its:
        assert not set(ids.FORBIDDEN_KEYS) & set(it["feat"])


def test_load_tokens_missing_or_bad(tmp_path):
    assert items_mod.load_tokens(None) == (None, None)
    assert items_mod.load_tokens(str(tmp_path / "khong_co.npz")) == (None, None)
    bad = tmp_path / "bad.npz"
    np.savez(bad, other=np.zeros(3))
    assert items_mod.load_tokens(str(bad)) == (None, None)


def test_matrices_on_album(tmp_path):
    records, truth = make_album(30, seed=3, geo_dir=tmp_path)
    its = items_mod.make_items(records)
    E = items_mod.emb_matrix(its)
    T = items_mod.tcell_matrix(its)
    assert E.shape == T.shape == (30, 30)
    assert np.allclose(np.diag(E), 1.0, atol=1e-3)
    sc = [truth[it["id"]]["scene"] for it in its]
    same = np.array([[a == b for b in sc] for a in sc]) & ~np.eye(30, dtype=bool)
    diff = ~np.array([[a == b for b in sc] for a in sc])
    assert E[same].mean() > E[diff].mean() + 0.3, "fixture: cùng cảnh phải gần nhau hơn"
    assert T[same].mean() > T[diff].mean()
    tb = items_mod.t_best(its[0], its[1])
    assert tb is not None and -1 <= tb <= 1


# ---------------------------------------------------------------- subjects
def test_edge_stranger_bigger_goes_to_edge_people():
    feat = {"faces": [make_face((0.4, 0.4), 120), make_face((0.6, 0.4), 115),
                      make_face((0.03, 0.5), 200)],
            "poses": [make_pose(0.4), make_pose(0.6)]}
    s = subjects.main_subjects(feat, P)
    assert len(s["people"]) == 2
    xs = sorted(q["face"]["center"][0] for q in s["people"])
    assert xs == [0.4, 0.6]
    assert len(s["edge_people"]) == 1 and s["edge_people"][0]["face"]["center"][0] == 0.03
    assert s["n_faces"] == 3 and s["body_only"] is False
    assert all(q["pose"] is not None for q in s["people"]), "mặt chính phải ghép được hộp Pose"
    assert [q["px"] for q in s["people"]] == [120, 115]   # thứ tự: cỡ giảm dần


def test_pose_only_is_body_only():
    s = subjects.main_subjects({"faces": [], "poses": [make_pose(0.5)]}, P)
    assert s["body_only"] is True
    assert len(s["people"]) == 1 and s["people"][0]["face"] is None and s["people"][0]["px"] == 0
    assert s["faces"] == []


def test_nothing_gives_empty_people():
    s = subjects.main_subjects({"faces": [], "poses": []}, P)
    assert s == {"people": [], "edge_people": [], "faces": [], "n_faces": 0, "body_only": False}
    assert subjects.main_subjects({}, P)["people"] == []


def test_tiny_faces_ignored():
    s = subjects.main_subjects({"faces": [make_face((0.5, 0.4), 20)], "poses": []}, P)
    assert s["people"] == [] and s["n_faces"] == 0


def test_subjects_on_album_match_truth(tmp_path):
    records, truth = make_album(60, seed=11)
    n_edge = 0
    for cid, feat, _, _ in records:
        s = subjects.main_subjects(feat, P)
        t = truth[cid]
        if not t["people"]:
            assert s["people"] == []
        else:
            assert 1 <= len(s["people"]) <= len(t["people"])
        if t["edge"] and s["faces"]:
            assert len(s["edge_people"]) == 1
            n_edge += 1
        if not t["edge"]:
            assert s["edge_people"] == []
    assert n_edge >= 1, "fixture phải có ảnh người lạ sát mép"
