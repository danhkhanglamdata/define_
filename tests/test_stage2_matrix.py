"""Tầng 2 — test đơn vị ma trận điểm (PLAN §7): criteria, cổng size×face_ok, flags 3 cấp, tier trong Top-N.

Chỉ dùng feat TỔNG HỢP (tests/stage2_fixtures.py), không ảnh thật.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from culler.engine.stage2 import (criteria as crit_mod, flags as fl, ids, items as items_mod,  # noqa: E402
                                  phase, score, structure, subjects, topn)
from culler.engine.stage2.select import GATED  # noqa: E402
from stage2_fixtures import base_feat, make_album, make_face, make_pose  # noqa: E402

P = ids.load_params()
IDENT = np.random.default_rng(11).standard_normal(128).astype(np.float32)


def _item(feat, cid="x0", cell=None, tok=None):
    it = items_mod.make_item(cid, feat)
    if cell is not None:
        it["cell"], it["tok"] = cell, tok
    return it


def _crit(feat, **kw):
    it = _item(feat, **kw)
    s = subjects.main_subjects(it["feat"], P)
    return crit_mod.criteria(it, s, None, P), it, s


# ---------------------------------------------------------------- criteria: None khi thiếu dữ liệu
def test_face_not_analyzed_gives_none():
    rng = np.random.default_rng(1)
    f = base_feat(rng, faces=[make_face((0.5, 0.4), 150, IDENT, analyzed=False)],
                  poses=[make_pose(0.5, 0.35, 0.6)])
    c, _, _ = _crit(f)
    assert c["kind"] == "người"
    for k in ("eyes", "eyes_min", "look", "smile", "sharp_face"):
        assert c[k] is None, k
    assert c["face_ok"] == pytest.approx(0.45)        # có mặt mà không đọc được
    assert c["face_readable"] == 0.0
    assert c["occluded"] == pytest.approx(1.0)
    assert c["sharp"] == c["sharp_global"]             # dự phòng toàn ảnh


def test_no_pose_gesture_none():
    rng = np.random.default_rng(2)
    f = base_feat(rng, faces=[make_face((0.5, 0.4), 150, IDENT)], poses=[])
    c, _, _ = _crit(f)
    assert c["kind"] == "người"
    assert c["gesture"] is None
    assert c["has_body"] == 0.0
    assert c["eyes"] is not None and c["face_ok"] is not None


def test_no_people_scene_values():
    rng = np.random.default_rng(3)
    c, _, _ = _crit(base_feat(rng, faces=[], poses=[]))
    assert c["kind"] == "cảnh"
    assert c["face_ok"] is None and c["occluded"] is None and c["group_ok"] is None
    assert c["eyes"] is None and c["look"] is None
    assert c["size"] == 0.0 and c["gesture"] == 0.0


def test_no_tokens_uniform_none():
    rng = np.random.default_rng(4)
    c, it, _ = _crit(base_feat(rng))
    assert it["cell"] is None and c["uniform"] is None


def test_no_emb_aes_none_in_evaluate():
    rng = np.random.default_rng(5)
    f1 = base_feat(rng, faces=[make_face((0.5, 0.4), 150, IDENT)], poses=[make_pose(0.5, 0.35, 0.6)])
    f2 = copy.deepcopy(f1)
    f2.pop("emb")
    its = items_mod.make_items([("a" * 8, f1, None, False), ("b" * 8, f2, None, False)])
    assert its[1]["emb"] is None
    E = score.evaluate(its, None, {}, _one_subgroup(its), {}, P)
    assert "aes" not in E["b" * 8]["parts"] and "aes" not in E["b" * 8]["parts_sub"]
    assert "aes" in E["a" * 8]["parts"]


# ---------------------------------------------------------------- cổng size × face_ok
def _one_subgroup(its):
    ids_ = [it["id"] for it in its]
    return {"series": {"s0": {"subgroups": ["s0.g0"], "persons": [], "confidence": 1.0,
                              "weak_links": [], "fragments": [["s0.g0"]]}},
            "subgroups": {"s0.g0": {"series": "s0", "members": ids_}},
            "persons": {}, "item": {i: {"series": "s0", "subgroup": "s0.g0", "persons": []} for i in ids_},
            "pairs": {}, "cannot": [], "neighbors": {}}


def test_gate_size_times_face_ok():
    """Ảnh mặt to hơn mà nhắm mắt thua ảnh mặt nhỏ hơn chút mà mở mắt/cười, các phần khác bằng nhau."""
    rng = np.random.default_rng(6)
    big_closed = base_feat(rng, faces=[make_face((0.5, 0.4), 150, IDENT, eyes=0.05, smile=0.1)], poses=[])
    small_open = copy.deepcopy(big_closed)
    small_open["faces"] = [make_face((0.5, 0.4), 135, IDENT, eyes=0.9, smile=0.8)]
    its = items_mod.make_items([("big0", big_closed, None, False), ("small", small_open, None, False)])
    E = score.evaluate(its, None, {}, _one_subgroup(its), {}, P)
    b, s = E["big0"], E["small"]
    assert b["crit"]["size"] > s["crit"]["size"]               # thô: ảnh nhắm mắt to hơn
    assert b["crit"]["face_ok"] < s["crit"]["face_ok"]
    assert b["parts"]["size"] < s["parts"]["size"]             # sau cổng: thua cả ở phần size
    assert s["q_sub"] > b["q_sub"] and s["q"] > b["q"]
    assert s["rank_in_subgroup"] == 0 and b["rank_in_subgroup"] == 1


def test_gate_only_size_differs_bigger_wins():
    """Đối chứng: cùng mở mắt, chỉ khác cỡ -> ảnh to hơn thắng (cổng không làm ngược)."""
    rng = np.random.default_rng(7)
    a = base_feat(rng, faces=[make_face((0.5, 0.4), 150, IDENT, eyes=0.9, smile=0.5)], poses=[])
    b = copy.deepcopy(a)
    b["faces"] = [make_face((0.5, 0.4), 135, IDENT, eyes=0.9, smile=0.5)]
    its = items_mod.make_items([("big0", a, None, False), ("small", b, None, False)])
    E = score.evaluate(its, None, {}, _one_subgroup(its), {}, P)
    assert E["big0"]["q_sub"] > E["small"]["q_sub"]


# ---------------------------------------------------------------- flags 3 cấp
def _c(**kw):
    c = {"subj_sharp": 8.0, "expo_abs": 0.9, "clip_hi": 0.0, "intruder": 0.0, "intruder_ratio": None,
         "has_face": 1.0, "has_body": 1.0}
    c.update(kw)
    return c


def _ctx(**kw):
    x = {"sub_n": 1, "drop": None, "intr_rel": 0, "dev_phase": 0.0, "junk": None, "sole_person_series": False}
    x.update(kw)
    return x


def test_fault_blur_absolute():
    r = fl.flags(_c(subj_sharp=P["SINGLE_BLUR"] - 0.5), _ctx(), P)
    assert fl.F_BLUR_ABS in r["faults"] and r["reject"] is None
    assert fl.flags(_c(), _ctx(), P)["faults"] == []


def test_fault_blur_relative_needs_group_of_two():
    hi = P["DROP_BLOCK"] + 0.2
    assert fl.F_BLUR_REL in fl.flags(_c(), _ctx(sub_n=2, drop=hi), P)["faults"]
    assert fl.F_BLUR_REL not in fl.flags(_c(), _ctx(sub_n=1, drop=hi), P)["faults"]
    assert fl.F_BLUR_REL not in fl.flags(_c(), _ctx(sub_n=3, drop=P["DROP_BLOCK"] - 0.2), P)["faults"]


def test_reject_junk_or_fault_without_people():
    assert fl.flags(_c(), _ctx(junk="ảnh trống, không có người"), P)["reject"] == "ảnh trống, không có người"
    blur = P["SINGLE_BLUR"] - 0.5
    r = fl.flags(_c(subj_sharp=blur, has_face=0.0, has_body=0.0), _ctx(), P)
    assert r["reject"] == fl.R_FAULT_EMPTY
    # có mặt hoặc có thân -> chỉ là fault
    assert fl.flags(_c(subj_sharp=blur, has_face=1.0, has_body=0.0), _ctx(), P)["reject"] is None
    assert fl.flags(_c(subj_sharp=blur, has_face=0.0, has_body=1.0), _ctx(), P)["reject"] is None
    # không người nhưng không lỗi -> không reject
    assert fl.flags(_c(has_face=0.0, has_body=0.0), _ctx(), P)["reject"] is None


def test_sole_person_series_exception_r3():
    blur = P["SINGLE_BLUR"] - 0.5
    r = fl.flags(_c(subj_sharp=blur, has_face=0.0, has_body=0.0), _ctx(sole_person_series=True), P)
    assert r["exception"] and r["reject"] is None and fl.R_FAULT_EMPTY in r["faults"]
    assert fl.tier(r, sub_has_clean=False) == "R3"
    r2 = fl.flags(_c(), _ctx(junk="chụp nhầm", sole_person_series=True), P)
    assert r2["reject"] is None and fl.tier(r2, False) == "R3"
    # ảnh sạch thì không gắn ngoại lệ
    assert not fl.flags(_c(), _ctx(sole_person_series=True), P)["exception"]


def test_tier_levels():
    rej = {"faults": [], "reject": "x", "exception": False}
    fault = {"faults": ["y"], "reject": None, "exception": False}
    clean = {"faults": [], "reject": None, "exception": False}
    assert fl.tier(rej, True) == "R2" and fl.tier(rej, False) == "R2"
    assert fl.tier(fault, True) == "R1"
    assert fl.tier(fault, False) is None        # cả nhóm nhỏ đều lỗi -> không xếp cuối
    assert fl.tier(clean, True) is None


def test_sole_person_series_in_evaluate():
    """Qua evaluate: ảnh duy nhất của chuỗi, có người, mờ tuyệt đối -> R3, không phạt cứng."""
    rng = np.random.default_rng(8)
    f = base_feat(rng, faces=[make_face((0.5, 0.4), 150, IDENT)], poses=[make_pose(0.5, 0.35, 0.6)])
    f["subject_sharpness"] = P["SINGLE_BLUR"] - 1.0
    its = items_mod.make_items([("solo", f, None, False)])
    E = score.evaluate(its, None, {}, _one_subgroup(its), {}, P)
    e = E["solo"]
    assert fl.F_BLUR_ABS in e["faults"] and e["reject"] is None and e["tier"] == "R3"
    assert e["parts"]["fault"] == 0.0


# ---------------------------------------------------------------- R1/R2 xếp cuối Top-N
@pytest.mark.parametrize("seed", [7, 21])
def test_gated_tiers_last_in_topn(seed, tmp_path):
    recs, _ = make_album(60, seed=seed, geo_dir=tmp_path)
    its = items_mod.make_items(recs)
    subj = {it["id"]: subjects.main_subjects(it["feat"], P) for it in its}
    ph = phase.phase_labels(its, P)
    S = structure.build_structure(its, subj, {}, ph, P)
    E = score.evaluate(its, subj, {}, S, ph, P)
    order = topn.rank_topn(S, E, P, [], [], {})["order"]
    gated = [k for k, i in enumerate(order) if E[i]["tier"] in GATED]
    clean = [k for k, i in enumerate(order) if E[i]["tier"] not in GATED]
    assert gated and clean, "album tổng hợp phải có cả ảnh R1/R2 và ảnh sạch"
    assert max(clean) < min(gated), "ảnh R1/R2 phải đứng sau mọi ảnh khác trong Top-N"
