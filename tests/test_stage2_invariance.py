"""Tầng 2 — test bất biến (SPEC §1.4 R1, tiêu chí A1; PLAN §7).

Kết quả engine phải y hệt khi: xáo thứ tự records (× 5), đổi tên đường dẫn ngẫu nhiên (cả file geo),
đổi/xoá timestamp, đổi mtime/file_size. Không cần ảnh thật (dữ liệu tổng hợp ở stage2_fixtures).

Toàn bộ chuỗi engine chạy MỘT lần mỗi biến thể (full_pipeline); mỗi bước được so riêng (STEPS).
Biến thể thứ hai: có chỉnh tay của người dùng (must/cannot, ghim/cấm, giữ/bỏ, trả lời cặp).
"""
from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from culler.engine.stage2 import ids, items as items_mod, subjects  # noqa: E402
from stage2_fixtures import make_album  # noqa: E402

N_PERM = 5
P = ids.load_params()


# ---------------------------------------------------------------- chuẩn hoá kết quả
def normalize(x):
    """-> cấu trúc JSON thuần, float làm tròn 6 chữ số, mảng numpy -> list."""
    if isinstance(x, dict):
        return {str(k): normalize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [normalize(v) for v in x]
    if isinstance(x, np.ndarray):
        return normalize(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        if v != v:
            return "nan"
        r = round(v, 6)
        return 0.0 if r == 0 else r
    return x


def canon(result) -> str:
    return json.dumps(normalize(result), sort_keys=True, ensure_ascii=False)


# ---------------------------------------------------------------- biến đổi records
def _permuted(records, rng):
    out = list(records)
    rng.shuffle(out)
    return out


def _renamed(records, rng, tmp: Path, mode: str):
    """Đổi tên đường dẫn ngẫu nhiên (và chép geo sang tên mới); timestamp: 'shift' hoặc 'drop'."""
    tmp.mkdir(parents=True, exist_ok=True)
    out = []
    for cid, feat, geo, manual in records:
        f = dict(feat)
        name = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(10))
        f["path"] = f"/khac/{rng.randint(0, 999)}/{name}.JPG"
        if mode == "drop":
            f.pop("timestamp", None)
            f.pop("mtime", None)
        else:
            f["timestamp"] = rng.uniform(0, 2e9)
            f["mtime"] = rng.uniform(0, 2e9)
        f["file_size"] = rng.randint(1, 10 ** 8)
        new_geo = None
        if geo:
            new_geo = str(tmp / f"{name}.npz")
            shutil.copyfile(geo, new_geo)
            f["geo"] = Path(new_geo).name
        out.append((cid, f, new_geo, manual))
    rng.shuffle(out)
    return out


def variants(records, tmp_path: Path, seed: int = 123):
    rng = random.Random(seed)
    yield "gốc", list(records)
    for k in range(N_PERM):
        yield f"hoán vị {k}", _permuted(records, rng)
    yield "đổi tên + đổi giờ", _renamed(records, rng, tmp_path / "ren1", "shift")
    yield "đổi tên + xoá giờ", _renamed(records, rng, tmp_path / "ren2", "drop")


def assert_invariant(fn, records, tmp_path: Path):
    """fn(items) -> kết quả; so sánh canon(kết quả) trên mọi biến thể với bản gốc."""
    ref = None
    for label, recs in variants(records, tmp_path):
        out = canon(fn(items_mod.make_items(recs)))
        if ref is None:
            ref = out
        else:
            assert out == ref, f"kết quả đổi khi {label}"
    return ref


# ---------------------------------------------------------------- các hàm dưới test
# Mọi module tầng 2 đã có: import trực tiếp (thiếu -> lỗi, KHÔNG skip).
from culler.engine.stage2 import filter as flt, phase as phase_mod, score, structure, topn  # noqa: E402


def f_items(items):
    return [{k: it[k] for k in ("id", "phash", "feat", "emb", "tok", "cell", "stage1_manual")}
            for it in items]


def _subj(items):
    return {it["id"]: subjects.main_subjects(it["feat"], P) for it in items}


def f_rank01_ties(items):
    vals = [round(it["feat"]["sharpness"]) for it in items]   # nhiều giá trị bằng nhau
    r = ids.rank01(vals)
    return {it["id"]: float(x) for it, x in zip(items, r)}


def user_overrides(all_ids):
    """Chỉnh tay giả của người dùng, chọn theo id nội dung (bất biến với thứ tự/tên/giờ)."""
    s = sorted(all_ids)
    return {
        "must": [(s[0], s[5]), (s[7], s[11])],
        "cannot": [(s[1], s[2]), (s[3], s[9])],
        "pins": [s[4], s[13]],
        "bans": [s[6]],
        "filter": {"keep": [s[8]], "drop": [s[10]], "pair_answers": [[s[12], s[14], "same"],
                                                                   [s[15], s[16], "diff"]]},
    }


def full_pipeline(items, ov=None):
    """Chạy cả chuỗi engine tầng 2 một lần -> {tên bước: kết quả JSON-able}."""
    ov = ov or {}
    subj = _subj(items)
    ph = phase_mod.phase_labels(items, P)
    S = structure.build_structure(items, subj, {}, ph, P,
                                  must_link=ov.get("must", ()), cannot_link=ov.get("cannot", ()))
    E = score.evaluate(items, subj, {}, S, ph, P)
    out = {"phase": ph, "structure": S, "evaluate": E}
    keeps = {}
    for lv in (1, 2, 3):
        r = flt.select_level(S, E, P, lv, overrides=ov.get("filter"))
        keeps[lv] = r["keep"]
        out[f"filter{lv}"] = {k: r.get(k) for k in ("keep", "decisions", "queue", "per_series",
                                                     "stats", "reject_zone")}
    T = topn.rank_topn(S, E, P, ov.get("pins", []), ov.get("bans", []), {})
    out["topn"] = {k: T.get(k) for k in ("order", "reasons", "represented_by", "n", "summary")}
    T2 = topn.rank_topn(S, E, P, ov.get("pins", []), ov.get("bans", []),
                        {"n": 10, "filter_keep": keeps[2], "balance": 0.5})
    out["topn_n10_loc2"] = {k: T2.get(k) for k in ("order", "reasons", "represented_by", "n")}
    return out


# Khoá kiểm bắt buộc (task: series, subgroup, items, filter.keep mọi mức, topn.order).
STEPS = ["items", "subjects", "rank01", "phase", "structure", "structure.series",
         "structure.subgroups", "structure.item", "evaluate",
         "filter1", "filter2", "filter3", "filter1.keep", "filter2.keep", "filter3.keep",
         "topn", "topn.order", "topn_n10_loc2"]


def _extract(res, step):
    head, _, sub = step.partition(".")
    v = res[head]
    return v[sub] if sub else v


def _run_variants(records, tmp: Path, with_ov: bool):
    """{nhãn biến thể: {bước: canon}} — chạy toàn bộ engine một lần mỗi biến thể."""
    out = {}
    ov = None
    for label, recs in variants(records, tmp):
        its = items_mod.make_items(recs)
        if with_ov and ov is None:
            ov = user_overrides([it["id"] for it in its])
        res = full_pipeline(its, ov)
        res.update(items=f_items(its), subjects=_subj(its), rank01=f_rank01_ties(its))
        out[label] = {st: canon(_extract(res, st)) for st in STEPS}
        out[label]["_raw"] = res
    return out


@pytest.fixture(scope="module")
def album(tmp_path_factory):
    geo = tmp_path_factory.mktemp("geo")
    records, truth = make_album(48, seed=7, geo_dir=geo)
    return records


@pytest.fixture(scope="module")
def runs(album, tmp_path_factory):
    return _run_variants(album, tmp_path_factory.mktemp("var"), with_ov=False)


@pytest.fixture(scope="module")
def runs_ov(album, tmp_path_factory):
    return _run_variants(album, tmp_path_factory.mktemp("var_ov"), with_ov=True)


def _check(runs, step):
    ref = runs["gốc"][step]
    for label, r in runs.items():
        assert r[step] == ref, f"{step}: kết quả đổi khi {label}"


@pytest.mark.parametrize("step", STEPS)
def test_invariant(step, runs):
    _check(runs, step)


@pytest.mark.parametrize("step", STEPS)
def test_invariant_with_user_overrides(step, runs_ov):
    _check(runs_ov, step)


def test_pipeline_nontrivial(runs, runs_ov):
    """Chống test rỗng: có nhiều chuỗi/nhóm nhỏ, mức lọc giảm dần, Top-N đủ ảnh; chỉnh tay có tác dụng."""
    r = runs["gốc"]["_raw"]
    S, n = r["structure"], len(r["items"])
    assert 2 <= len(S["series"]) < n and len(S["subgroups"]) >= len(S["series"])
    k1, k2, k3 = (len(r[f"filter{lv}"]["keep"]) for lv in (1, 2, 3))
    assert n >= k1 >= k2 >= k3 >= 1 and k3 < n
    assert sorted(r["topn"]["order"]) == sorted(it["id"] for it in r["items"])
    o = runs_ov["gốc"]["_raw"]
    ov = user_overrides([it["id"] for it in o["items"]])
    So = o["structure"]
    for a, b in ov["must"]:
        assert So["item"][a]["subgroup"] == So["item"][b]["subgroup"]
    for a, b in ov["cannot"]:
        assert So["item"][a]["subgroup"] != So["item"][b]["subgroup"]
    for lv in (1, 2, 3):
        keep = set(o[f"filter{lv}"]["keep"])
        assert set(ov["filter"]["keep"]) <= keep and not set(ov["filter"]["drop"]) & keep
    order = o["topn"]["order"]
    assert set(order[:len(ov["pins"])]) == set(ov["pins"])
    assert ov["bans"][0] not in order


def test_items_drop_forbidden_and_sorted(album):
    its = items_mod.make_items(album)
    assert [it["id"] for it in its] == sorted(it["id"] for it in its)
    for it in its:
        assert not set(ids.FORBIDDEN_KEYS) & set(it["feat"]), "feat còn khoá cấm"
        assert it["tok"] is not None and it["tok"].shape == (256, 64)
        assert it["cell"].shape == (16, 64)
        assert it["emb"].shape == (384,)


def test_harness_detects_order_dependence(album, tmp_path, monkeypatch):
    """Tự kiểm harness: nếu make_items không sắp theo id, hàm phụ thuộc thứ tự phải bị bắt."""
    def first_ids(items):
        return [it["id"] for it in items][:3]

    assert_invariant(first_ids, album, tmp_path)          # make_items sắp theo id -> bất biến
    monkeypatch.setattr(items_mod, "sort_items", lambda xs: xs)
    with pytest.raises(AssertionError):
        assert_invariant(first_ids, album, tmp_path / "x")
