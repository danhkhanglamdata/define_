"""Test bộ chọn tầng 2 (select.py, filter.py, topn.py) trên S, E tổng hợp (tests/stage2_synth.py)."""
from __future__ import annotations

import random
import time

import pytest

from culler.engine.stage2.filter import select_level
from culler.engine.stage2.ids import load_params
from culler.engine.stage2.select import (GATED, UNITS_ALL, Ctx, _State, _weights, delta_gain,
                                         rank_album)
from culler.engine.stage2.topn import (TopNError, apply_swap, ban_replace, consistency, n_from_pct,
                                       rank_topn, summary, swap_candidates)
from tests.stage2_synth import make_synth, relabel, shuffle_dicts

P = load_params()


@pytest.fixture(scope="module")
def synth():
    return make_synth(160, seed=7)


# ----------------------------------------------------------------------------- lazy = greedy
@pytest.mark.parametrize("seed", range(8))
def test_lazy_equals_plain(seed):
    S, E = make_synth(70 + 10 * seed, seed=seed)
    rng = random.Random(seed)
    ids = sorted(E)
    pins = rng.sample(ids, 2) if seed % 2 else ()
    bans = rng.sample(ids, 3)
    for kw in ({}, {"pins": pins, "bans": bans}, {"budget": 15},
               {"units": ("subgroup", "person", "orient"), "quality": "q01"},
               {"lam": 0.3}, {"lam": 2.0, "pins": pins}):
        a = rank_album(None, S, E, P, lazy=True, **kw)
        b = rank_album(None, S, E, P, lazy=False, **kw)
        assert a["order"] == b["order"], kw
        assert a["gain"] == b["gain"]


# ----------------------------------------------------------------------------- lồng nhau
def test_nested_topn_all_n(synth):
    S, E = synth
    c = Ctx(S, E, P)
    base = rank_topn(S, E, P, options={}, ctx=c)["order"]
    for n in range(0, len(base) + 1, 7):
        o = rank_topn(S, E, P, options={"n": n}, ctx=c)["order"]
        assert o == base                     # đổi N không đổi thứ tự
    for n1 in range(0, len(base), 9):
        for n2 in range(n1, len(base) + 1, 13):
            assert set(base[:n1]) <= set(base[:n2])


# ----------------------------------------------------------------------------- luật thứ tự, cổng
def test_order_rule_and_gates(synth):
    S, E = synth
    c = Ctx(S, E, P)
    order = rank_album(None, S, E, P, ctx=c)["order"]
    pos = {i: k for k, i in enumerate(order)}
    assert sorted(order) == sorted(E)
    gated = [pos[i] for i in order if E[i]["tier"] in GATED]
    normal = [pos[i] for i in order if E[i]["tier"] not in GATED]
    if gated and normal:
        assert min(gated) > max(normal)
    for g, sg in S["subgroups"].items():
        mem = sg["members"]
        ok = sorted((i for i in mem if E[i]["tier"] not in GATED), key=lambda i: E[i]["rank_in_subgroup"])
        assert [i for i in order if i in set(ok)] == ok
    # mức 1: ảnh đầu của mỗi nhóm nhỏ = best
    assert consistency(S, E, P, 1, ctx=c)["first_is_best"] == 1.0


def test_order_rule_with_ban(synth):
    S, E = synth
    g = next(g for g, v in S["subgroups"].items()
             if len([i for i in v["members"] if E[i]["tier"] not in GATED]) >= 3)
    mem = sorted((i for i in S["subgroups"][g]["members"] if E[i]["tier"] not in GATED),
                 key=lambda i: E[i]["rank_in_subgroup"])
    order = rank_album(None, S, E, P, bans=[mem[0]])["order"]
    assert mem[0] not in order
    assert [i for i in order if i in set(mem)] == mem[1:]


# ----------------------------------------------------------------------------- ghim
def test_pins_first_and_too_many(synth):
    S, E = synth
    ids = sorted(E)
    pins = ids[:5]
    r = rank_topn(S, E, P, pins=pins, options={"n": 10})
    assert set(r["order"][:5]) == set(pins)
    assert all("ghim" in r["reasons"][p] for p in pins)
    with pytest.raises(TopNError) as ei:
        rank_topn(S, E, P, pins=pins, options={"n": 3})
    assert "ghim" in str(ei.value)


def test_bans_excluded(synth):
    S, E = synth
    bans = sorted(E)[:10]
    r = rank_topn(S, E, P, bans=bans, options={"n": 50})
    assert not set(bans) & set(r["order"])


# ----------------------------------------------------------------------------- φ/ψ lõm, submodular
def test_phi_psi_concave(synth):
    S, E = synth
    c = Ctx(S, E, P)
    inc = [c.phi[t] for t in range(1, 30)]
    assert inc[0] == 1.0 and abs(inc[1] - 0.25) < 1e-12
    assert all(a > b for a, b in zip(inc, inc[1:]))
    w, lam = _weights(P)
    st = _State(c, set(range(c.n)), UNITS_ALL, lam, w, "qstar")
    for h in c.phase_quota:
        ps = [st._psi(h, k) for k in range(20)]
        assert all(a >= b for a, b in zip(ps, ps[1:]))
    # φ_p: biên giảm dần khi danh sách trọng số tăng
    L = ()
    prev = None
    for wj in (1.0, 0.5, 1.0, 0.5, 0.5, 1.0):
        m = st._person_marg(L, 0.5)
        if prev is not None:
            assert m <= prev + 1e-12
        prev = m
        L = tuple(sorted(L + (wj,), reverse=True))


@pytest.mark.parametrize("seed", range(4))
def test_submodular_random(seed):
    S, E = make_synth(60, seed=100 + seed)
    c = Ctx(S, E, P)
    rng = random.Random(seed)
    ids = sorted(E)
    for _ in range(60):
        B = rng.sample(ids, rng.randint(1, 25))
        A = rng.sample(B, rng.randint(0, len(B)))
        j = rng.choice([i for i in ids if i not in B])
        ga, _ = delta_gain(c, A, j)
        gb, _ = delta_gain(c, B, j)
        assert ga >= gb - 1e-9


# ----------------------------------------------------------------------------- bất biến
def test_invariant_dict_order(synth):
    S, E = synth
    S2, E2 = shuffle_dicts(S, E, seed=3)
    assert rank_album(None, S, E, P)["order"] == rank_album(None, S2, E2, P)["order"]
    for lv in (1, 2, 3):
        a, b = select_level(S, E, P, lv), select_level(S2, E2, P, lv)
        assert a["keep"] == b["keep"] and a["queue"] == b["queue"]
        assert a["decisions"] == b["decisions"]


def test_invariant_id_relabel(synth):
    S, E = synth
    ids = sorted(E)
    rng = random.Random(5)
    new = list(ids)
    rng.shuffle(new)
    mp = dict(zip(ids, new))
    S2, E2 = relabel(S, E, mp)
    o1 = rank_topn(S, E, P, options={"n": 60})
    o2 = rank_topn(S2, E2, P, options={"n": 60})
    assert [mp[i] for i in o1["order"]] == o2["order"]
    assert {mp[k]: mp[v] for k, v in o1["represented_by"].items()} == o2["represented_by"]
    for lv in (1, 2, 3):
        a, b = select_level(S, E, P, lv), select_level(S2, E2, P, lv)
        assert sorted(mp[i] for i in a["keep"]) == sorted(b["keep"])
        assert sorted(tuple(sorted((mp[x], mp[y]))) + (p,) for x, y, p in a["queue"]) == \
            sorted(tuple(sorted((x, y))) + (p,) for x, y, p in b["queue"])


# ----------------------------------------------------------------------------- budget, scope
def test_budget_and_scope(synth):
    S, E = synth
    sid = max(S["series"], key=lambda s: len(S["series"][s]["subgroups"]))
    scope = [i for i, v in S["item"].items() if v["series"] == sid]
    r = rank_album(None, S, E, P, scope=scope, budget=2)
    assert len(r["order"]) == min(2, len(scope)) and set(r["order"]) <= set(scope)
    full = rank_album(None, S, E, P, scope=scope)
    assert sorted(full["order"]) == sorted(scope)
    assert full["order"][:2] == r["order"]          # budget chỉ là cách dừng
    pins = scope[:3]
    r2 = rank_album(None, S, E, P, scope=scope, budget=1, pins=pins)
    assert sorted(r2["order"]) == sorted(pins)      # ghim vượt ngân sách: giữ hết ghim
    assert all(isinstance(r["why"][i][0], str) for i in r["order"])


# ----------------------------------------------------------------------------- lọc mạnh
def test_filter_levels(synth):
    S, E = synth
    res = {lv: select_level(S, E, P, lv) for lv in (1, 2, 3)}
    for lv, f in res.items():
        thr = P["AUTODROP_P"][str(lv)]
        for i, d in f["decisions"].items():
            if S["item"][i]["stage1_manual"]:
                assert d["keep"]
            if not d["keep"]:
                assert d["replaced_by"] in set(f["keep"])
                assert d["p_same"] >= thr and isinstance(d["reason"], str) and d["reason"]
        assert set(f["keep"]) | {i for i, d in f["decisions"].items() if not d["keep"]} == set(E)
        # ảnh lỗi: mặc định vẫn giữ (khu ảnh lỗi)
        for i in f["reject_zone"]:
            assert i in set(f["keep"]) or S["item"][i]["stage1_manual"]
        q = f["queue"]
        assert len(q) <= P["QUEUE_MAX"]
        assert [abs(p - 0.5) for _, _, p in q] == sorted(abs(p - 0.5) for _, _, p in q)
        # mỗi chuỗi giữ ít nhất 1 ảnh
        kept_series = {S["item"][i]["series"] for i in f["keep"]}
        assert kept_series == set(S["series"])
        assert f["stats"]["text"].startswith("Còn ")
    # ngân sách mỗi chuỗi (chưa tính ảnh giữ vì an toàn / chọn tay)
    for lv in (1, 2, 3):
        for sid, ps in res[lv]["per_series"].items():
            assert ps["picked"] <= max(ps["budget"], ps["manual"])
    d = select_level(S, E, P, 2, drop_rejects=True)
    for i in d["reject_zone"]:
        if not S["item"][i]["stage1_manual"]:
            assert not d["decisions"][i]["keep"]


def test_filter_overrides(synth):
    S, E = synth
    f = select_level(S, E, P, 3)
    dropped = [i for i, d in f["decisions"].items() if not d["keep"]]
    kept = [i for i in f["keep"] if not S["item"][i]["stage1_manual"]][:2]
    g = select_level(S, E, P, 3, overrides={"keep": dropped[:2], "drop": kept})
    assert set(dropped[:2]) <= set(g["keep"]) and not set(kept) & set(g["keep"])
    if f["queue"]:
        a, b, p = f["queue"][0]
        h = select_level(S, E, P, 3, overrides={"pair_answers": [[a, b, "same"]]})
        assert [a, b, p] not in h["queue"]


# ----------------------------------------------------------------------------- Top-N phụ trợ
def test_topn_helpers(synth):
    S, E = synth
    c = Ctx(S, E, P)
    assert n_from_pct(25, 252) == 63
    r = rank_topn(S, E, P, options={"n": 10}, ctx=c)
    sm = summary(r["order"], 10, S, E, ctx=c)
    assert sm["case"] == "< chuỗi" and any("chuỗi" in m for m in sm["messages"])
    have = {p for i in r["order"][:10] for p in S["item"][i]["persons"]}
    assert set(sm["missing_persons"]) == set(S["persons"]) - have
    big = rank_topn(S, E, P, options={"n": 10_000}, ctx=c)
    nbad = sum(1 for i in E if E[i]["tier"] in GATED)
    assert big["n"] == len(E) - nbad
    # đổi
    tgt = r["order"][0]
    cands = swap_candidates(S, E, P, r["order"], 10, tgt, ctx=c)
    if cands:
        if any(x["where"] == "cùng nhóm nhỏ" for x in cands):
            assert cands[0]["where"] == "cùng nhóm nhỏ"
        o2 = apply_swap(r["order"], 10, tgt, cands[0]["id"])
        assert len(set(o2[:10])) == 10 and cands[0]["id"] in o2[:10] and tgt not in o2[:10]
    # không lấy
    b = ban_replace(S, E, P, r["order"], 10, r["order"][3], ctx=c)
    assert r["order"][3] not in b["order"][:10] and len(b["order"][:10]) == 10
    assert b["order"][:9] == [i for i in r["order"][:10] if i != r["order"][3]]
    # chỉ trong ảnh đã lọc
    f = select_level(S, E, P, 2, ctx=c)
    o = rank_topn(S, E, P, options={"n": 20, "only_filtered": 2}, ctx=c)
    assert set(o["order"]) <= set(f["keep"])
    # tắt người / pha, λ
    for opt in ({"per_person": False}, {"scene_per_phase": False}, {"balance": 0.0}, {"pin_manual": True}):
        o = rank_topn(S, E, P, options=dict(opt, n=30), ctx=c)
        assert len(o["order"][:30]) == 30
    # ảnh không chọn có lý do đại diện
    for i, j in r["represented_by"].items():
        assert j in set(r["order"][:10]) and r["reasons"][i].startswith("Đã có ảnh đại diện")


# ----------------------------------------------------------------------------- thời gian
def test_speed_2000():
    S, E = make_synth(2000, seed=11)
    c = Ctx(S, E, P)
    t = time.perf_counter()
    r = rank_topn(S, E, P, options={"n": 300}, ctx=c)
    t_topn = time.perf_counter() - t
    t = time.perf_counter()
    for lv in (1, 2, 3):
        select_level(S, E, P, lv, ctx=c)
    t_levels = (time.perf_counter() - t) / 3
    t = time.perf_counter()
    for n in (50, 100, 500, 1500):
        _ = r["order"][:n]
        summary(r["order"], n, S, E, ctx=c)
    t_n = (time.perf_counter() - t) / 4
    t = time.perf_counter()
    Ctx(S, E, P)
    t_ctx = time.perf_counter() - t
    print(f"\n|U|=2000 ctx={t_ctx:.3f}s topn={t_topn:.3f}s level={t_levels:.3f}s n={t_n:.4f}s")
    assert t_topn + t_ctx < 1.0 and t_levels + t_ctx < 1.0 and t_n < 1.0
