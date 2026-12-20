"""Tầng 2 — test hồi quy trên album phát triển D1 (SPEC A14 + §7.7 + bất biến + hiệu năng).

Chỉ chạy khi biến môi trường S2_D1_DIR trỏ tới thư mục D1 đã chạy tầng 1 (ảnh KHÔNG nằm trong repo);
ngược lại skip. Đặc trưng người (person.npz) lấy từ cache `.culler/stage2` sẵn có.
Không tinh chỉnh tham số theo các ca này: test chỉ kiểm, đỏ thì báo lỗi.
Chỉ dùng tên file; không mô tả nội dung ảnh.
"""
from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

D1 = os.environ.get("S2_D1_DIR")
pytestmark = pytest.mark.skipif(not D1 or not Path(D1).is_dir(),
                                reason="đặt S2_D1_DIR=<thư mục album D1> để chạy test hồi quy")

from culler.engine.stage2 import (filter as flt, ids, person, phase, score, select,  # noqa: E402
                                  structure, subjects, topn)

PFX = "20261220_"
A_FILE = PFX + "063054(0).jpg"
B_FILES = [PFX + s + ".jpg" for s in ("064409(0)", "064409", "064410", "064411", "064412")]
C_BEST, C_WORSE = PFX + "060144.jpg", PFX + "060109.jpg"


def run_engine(items, files, folder, P):
    """Luồng chuẩn của engine tầng 2 (giống app: subjects -> person -> phase -> structure -> evaluate)."""
    from culler.app.stage2_io import stage2_dir
    subj = {it["id"]: subjects.main_subjects(it["feat"], P) for it in items}
    pf = person.compute_person_feats(items, files, stage2_dir(folder), params=P, subj=subj)
    ph = phase.phase_labels(items, P, pf)
    S = structure.build_structure(items, subj, pf, ph, P)
    E = score.evaluate(items, subj, pf, S, ph, P)
    return S, E


@pytest.fixture(scope="module")
def d1():
    from culler.app.stage2_io import load_inputs
    folder = Path(D1)
    P = ids.load_params()
    items, files, _fp, missing = load_inputs(folder)
    assert items and not missing
    S, E = run_engine(items, files, folder, P)
    ctx = select.Ctx(S, E, P)
    name = {i: Path(p).name for i, p in files.items()}
    byn = {v: k for k, v in name.items()}
    return dict(P=P, items=items, files=files, folder=folder, S=S, E=E, ctx=ctx, byn=byn)


def _keep(d, lv):
    return flt.select_level(d["S"], d["E"], d["P"], lv, ctx=d["ctx"])["keep"]


def _order(d, **opt):
    return topn.rank_topn(d["S"], d["E"], d["P"], [], [], opt, ctx=d["ctx"])["order"]


# ---------------------------------------------------------------- A14
def test_a14_case_a(d1):
    a = d1["byn"][A_FILE]
    assert a in set(_keep(d1, 3)), "A: không có trong keep mức 3"
    assert a in set(_order(d1)[:60]), "A: không có trong Top-N@60"


def test_a14_case_b(d1):
    byn, S, E = d1["byn"], d1["S"], d1["E"]
    top = set(_order(d1, per_person=True)[:100])
    assert any(byn[f] in top for f in B_FILES), "B: không ảnh nào trong Top-N@100 (w_per bật)"
    b0, b1 = byn[B_FILES[0]], byn[B_FILES[1]]
    if S["item"][b0]["subgroup"] == S["item"][b1]["subgroup"]:
        assert E[b0]["rank_in_subgroup"] == 0, "B: 064409(0) không xếp hạng 0 trong nhóm nhỏ"
    else:
        pytest.fail("B: 064409(0) và 064409 không cùng nhóm nhỏ "
                    f"({S['item'][b0]['subgroup']} / {S['item'][b1]['subgroup']})")


def test_a14_case_c(d1):
    byn, S, E = d1["byn"], d1["S"], d1["E"]
    c, w = byn[C_BEST], byn[C_WORSE]
    assert S["item"][c]["subgroup"] == S["item"][w]["subgroup"], "C: 060144 và 060109 khác nhóm nhỏ"
    assert E[c]["rank_in_subgroup"] == 0, "C: 060144 không xếp hạng 0"
    assert E[w]["faults"], "C: 060109 không có lỗi nào được nêu"


# ---------------------------------------------------------------- §7.7 nhất quán
@pytest.mark.parametrize("level,need", [(1, 0.90), (2, 0.80), (3, None)])
def test_consistency(d1, level, need):
    c = topn.consistency(d1["S"], d1["E"], d1["P"], level, ctx=d1["ctx"])
    if need is not None:
        assert c["overlap"] >= need, c
    assert c["gate_ok"], c


# ---------------------------------------------------------------- lồng nhau
def test_topn_nested(d1):
    full = _order(d1)
    n_all = len(full)
    for k in range(1, n_all):
        r = topn.rank_topn(d1["S"], d1["E"], d1["P"], [], [], {"n": k}, ctx=d1["ctx"])
        assert r["order"][:r["n"]] == full[:k], f"Top-N@{k} không phải tiền tố"


# ---------------------------------------------------------------- bất biến trên D1 thật
def _signature(d, items):
    S, E = run_engine(items, d["files"], d["folder"], d["P"])
    ctx = select.Ctx(S, E, d["P"])
    Ernd = {i: {k: (round(float(v), 4) if isinstance(v, float) else v)
                for k, v in e.items() if k in ("q", "q01", "q_sub", "rank_in_subgroup", "faults",
                                                "reject", "tier", "kind")}
            for i, e in E.items()}
    return {"series": S["series"], "subgroups": S["subgroups"], "item": S["item"], "E": Ernd,
            **{f"keep{lv}": flt.select_level(S, E, d["P"], lv, ctx=ctx)["keep"] for lv in (1, 2, 3)},
            "topn": topn.rank_topn(S, E, d["P"], [], [], {}, ctx=ctx)["order"]}


def test_invariance_real(d1):
    ref = _signature(d1, list(d1["items"]))
    rng = random.Random(2026)
    perms = [("đảo ngược", list(reversed(d1["items"])))]
    for k in range(2):
        x = list(d1["items"])
        rng.shuffle(x)
        perms.append((f"hoán vị {k}", x))
    for label, its in perms:
        got = _signature(d1, its)
        for key in ref:
            assert got[key] == ref[key], f"{key} đổi khi {label}"


# ---------------------------------------------------------------- hiệu năng
def test_perf_interactive(d1):
    for lv in (1, 2, 3):
        t = time.perf_counter()
        _keep(d1, lv)
        assert time.perf_counter() - t < 1.0, f"đổi mức {lv} > 1 s"
    t = time.perf_counter()
    _order(d1)
    assert time.perf_counter() - t < 1.0, "rank_topn > 1 s"


def test_levels_monotone(d1):
    """Mức mạnh hơn không giữ nhiều ảnh hơn mức nhẹ hơn (Gọn ≥ Mạnh ≥ Rất mạnh)."""
    n = [len(_keep(d1, lv)) for lv in (1, 2, 3)]
    assert n[0] >= n[1] >= n[2], n
