"""Các hàm chỉ số đánh giá tầng 2 (tools/eval_stage2.py) trên ví dụ nhỏ tính tay. Không cần ảnh."""
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import eval_stage2 as ev  # noqa: E402

LAB = {
    "album": "X1", "role": "dev", "labeler": "agent",
    "stars": {"a": 3, "b": 2, "c": 0, "d": 1, "e": 3, "f": 0},
    "series": [
        {"id": "S1", "importance": 3, "subgroups": [{"files": ["a", "b"], "best": "a", "best_reasons": ["mắt"]},
                                                    {"files": ["c"], "best": None, "best_reasons": []}]},
        {"id": "S2", "importance": 1, "subgroups": [{"files": ["d", "e"], "best": "e", "best_reasons": []}]},
        {"id": "S3", "importance": 2, "subgroups": [{"files": ["f"]}]},
    ],
    "persons": {"a": ["A"], "b": ["A"], "c": ["A"], "d": ["B"], "e": ["B", "C"]},
    "far": ["d"],
    "conflict_pairs": [{"a": "a", "b": "b", "winner": "b", "why": "x"}],
}


@pytest.fixture()
def G():
    return ev.gold_from_labels(LAB)


def test_gold_and_rename(G):
    assert G["series"]["e"] == "S2" and G["sub"]["c"] == "S1.g1"
    assert G["best"] == {"S1.g0": "a", "S2.g0": "e"}
    assert G["conflicts"] == [("a", "b", "b")]
    R = ev.gold_from_labels(LAB, rename={"a": "id_a", "b": "id_b"})
    assert set(R["stars"]) == {"id_a", "id_b"} and R["missing"] == 4
    assert R["best"] == {"S1.g0": "id_a"} and R["conflicts"] == [("id_a", "id_b", "id_b")]


def test_m1_m2(G):
    assert ev.m1_series_coverage(["a"], G) == pytest.approx(3 / 4)      # S3 chỉ có ✕ -> không tính
    assert ev.m1_series_coverage(["a", "d"], G) == 1.0
    assert ev.m2_keep3(["a"], G) == 1.0
    assert ev.m2_keep3(["a", "b"], G) == 0.5
    assert ev.m2_keep3(["a", "b", "c", "e"], G) == 1.0


def test_m3_m4(G):
    m = ev.m3_stars(["a", "c"], G)
    assert m["mean"] == 1.5
    assert m["ndcg"] == pytest.approx(7 / (7 + 7 / math.log2(3)))
    assert ev.m4_rejects(["a", "c", "f"], G) == 2


def test_m5_m6_m7_m8(G):
    m = ev.m5_persons(["a", "b", "d"], G)
    assert m["coverage"] == pytest.approx(2 / 3) and m["max_share"] == pytest.approx(2 / 3)
    assert m["gini"] == pytest.approx(4 / 9)
    assert ev.m6_redundant(["a", "b"], G) == 1
    assert ev.m6_redundant(["a", "c", "d"], G) == 0
    assert ev.m6_redundant(["a", "b", "c", "d", "e"], G) is None     # N > số nhóm nhỏ (4)
    assert ev.m7_best(["b", "d", "e"], G) == 0.5
    assert ev.m7_best(["c"], G) is None
    assert ev.m8_phase(["a"], {"a": "h0", "b": "h0", "d": "h1"}) == 0.5


def test_bcubed_and_heavy():
    b = ev.bcubed({"a": "x", "b": "y", "c": "y"}, {"a": 1, "b": 1, "c": 2})
    assert b["P"] == pytest.approx(2 / 3) and b["R"] == pytest.approx(2 / 3) and b["F1"] == pytest.approx(2 / 3)
    perfect = ev.bcubed({"a": 5, "b": 5}, {"a": 1, "b": 1})
    assert perfect["F1"] == 1.0
    h = ev.heavy_errors({"a": "g1", "d": "g1", "b": "g2", "c": "g2"},
                        {"a": {"A"}, "b": {"A"}, "c": {"A"}, "d": {"B"}})
    assert h["count"] == 1 and h["n"] == 2 and h["groups"] == ["g1"]
    # chung một mã -> không phải lỗi nặng; ảnh không mã -> bỏ qua
    assert ev.heavy_errors({"a": 1, "b": 1, "z": 1}, {"a": {"A", "B"}, "b": {"B"}})["count"] == 0


def test_filter_metrics(G):
    b = ev.f1b_lost_units(["a"], G)
    assert b["subgroups"] == {"lost": 1, "n": 2, "rate": 0.5}
    assert b["series"] == {"lost": 1, "n": 2, "rate": 0.5}
    assert ev.f1e_lost3(["a"], G) == ["e"]
    assert ev.f1c_ratio(["a", "b"], list("abcdef")) == pytest.approx(1 / 3)
    g = ev.f1g_person_loss(["a", "b", "c"], G)
    assert (g["n"], g["lost_near"], g["lost_far"]) == (2, 1, 0) and g["rate"] == 0.5
    assert ev.f1g_person_loss(["a", "e"], G)["rate"] == 0.0


def test_f1g_far_only():
    lab = dict(LAB, persons={"a": ["A"], "d": ["B"], "e": ["C"]}, far=["d"])
    G = ev.gold_from_labels(lab)
    g = ev.f1g_person_loss(["a", "e"], G)
    assert (g["lost_near"], g["lost_far"]) == (0, 1) and g["rate_far"] == 0.5 and g["series"] == ["S2"]


def test_matrix(G):
    score = {"a": .9, "b": .5, "c": .1, "d": .05, "e": .8}
    m = ev.mq1_pairwise(score, G, {})
    assert m["n"] == 9 and m["acc"] == pytest.approx(8 / 9)
    # khác pha -> không so
    ph = {"a": "h0", "b": "h0", "c": "h1", "d": "h1", "e": "h1"}
    m2 = ev.mq1_pairwise(score, G, ph)
    assert m2["n"] == 1 + 3 and m2["acc"] == pytest.approx(3 / 4)
    assert ev.mq1_conflicts(score, G) == {"acc": 0.0, "n": 1}
    assert ev.mq2_top1(score, G) == {"acc": 1.0, "n": 2}
    assert ev.mq2_top1({"a": .1, "b": .2, "d": .1, "e": .1}, G, tie=lambda f: f)["acc"] == 0.5
    assert ev.mq2_random(G) == {"acc": 0.5, "n": 2}


def test_stats():
    p, lo, hi = ev.wilson(13, 20)
    assert p == 0.65 and lo < p < hi and 0.40 < lo < 0.45
    assert ev.wilson(0, 0) == (None, None, None)
    a = {"x": 0, "y": 1, "z": 3}
    assert ev.weighted_kappa(a, a) == pytest.approx(1.0)
    assert ev.gini([1, 1, 1]) == 0.0
    assert ev.ns_for(253) == [50, 51, 100, 101, 152, 200]
    assert ev.ns_for(100) == [20, 40, 50, 60, 100]


def test_baselines(G):
    q = {"a": .9, "b": .5, "c": .1, "d": .05, "e": .8, "f": .95}
    assert ev.baseline_topq(q) == ["f", "a", "e", "b", "c", "d"]
    assert ev.baseline_oracle(G, q) == ["a", "f", "e", "b", "d", "c"]
    o = ev.baseline_random_strat({"a": 1, "b": 1, "c": 2, "d": 3}, seed=3)
    assert sorted(o) == ["a", "b", "c", "d"]
    assert len({ {"a": 1, "b": 1, "c": 2, "d": 3}[f] for f in o[:3]}) == 3
    assert o == ev.baseline_random_strat({"a": 1, "b": 1, "c": 2, "d": 3}, seed=3)
    e1, e2 = np.array([1, 0], np.float32), np.array([0, 1], np.float32)
    mmr = ev.baseline_mmr({"a": .9, "b": .85, "c": .5}, {"a": e1, "b": e1, "c": e2})
    assert mmr == ["a", "c", "b"]


def test_topn_metrics_row(G):
    r = ev.topn_metrics(["a", "e", "b", "c"], 2, G, {"a": "h0", "e": "h1"})
    assert r["M1"] == 1.0 and r["M2"] == 1.0 and r["M4"] == 0 and r["M8"] == 1.0 and r["M7"] == 1.0


def test_resample_and_bootstrap(G):
    rng = random.Random(1)
    H, s = ev.resample_album(G, {"S": ["a", "e", "zz"]}, rng)
    assert len(set(H["series"].values())) == 3                  # 3 chuỗi lấy lại có hoàn lại
    assert all("#" in f for f in H["series"])
    for f in s["S"]:
        assert f.split("#")[0] in ("a", "e")
    for gid, b in H["best"].items():
        assert H["sub"][b] == gid

    def stat(G, sets):
        return {"M1": ev.m1_series_coverage(sets["S"], G), "hằng": 1.0}
    out = ev.bootstrap([(G, {"S": ["a", "e"]})], stat, B=50)
    assert out["hằng"] == (1.0, 1.0, 1.0)
    m, lo, hi = out["M1"]
    assert m == 1.0 and lo <= hi <= 1.0


def test_clean_labels():
    from culler.app import stage2_labels as SL
    raw = {"labeler": "user", "stars": {"a": 3, "b": 7, "zz": 1},
           "series": [{"id": "S1", "importance": 9, "subgroups": [{"files": ["a", "b", "zz"], "best": "zz",
                                                                   "best_reasons": ["mắt"]}]},
                      {"id": "S2", "subgroups": [{"files": ["a", "c"], "best": "c", "best_reasons": ["x", "mờ"]}]}],
           "persons": {"a": ["b", "a"], "c": []}, "far": ["c", "q"], "l5_pick": ["a", "a", "q"]}
    c = SL.clean_labels(raw, {"a", "b", "c"})
    assert c["stars"] == {"a": 3}
    assert c["series"][0] == {"id": "S1", "importance": 2,
                              "subgroups": [{"files": ["a", "b"], "best": None, "best_reasons": []}]}
    assert c["series"][1]["subgroups"][0] == {"files": ["c"], "best": "c", "best_reasons": ["mờ"]}
    assert c["persons"] == {"a": ["A", "B"]} and c["far"] == ["c"] and c["l5_pick"] == ["a"]
    with pytest.raises(ValueError):
        SL.clean_labels([1], set())
    o = SL.similarity_order(["c", "a", "b", "d"], {"a": np.array([1, 0.]), "b": np.array([0, 1.]),
                                                   "c": np.array([.99, .14]), "d": None})
    assert o[-1] == "d" and abs(o.index("a") - o.index("c")) == 1
    assert SL.shuffled(list("abcdef"), "h") == SL.shuffled(list("fedcba"), "h")


def test_m7_ignores_singletons():
    lab = dict(LAB, series=[{"id": "S1", "importance": 2, "subgroups": [{"files": ["a"], "best": "a"},
                                                                        {"files": ["b", "c"], "best": "c"}]}])
    G = ev.gold_from_labels(lab)
    assert ev.m7_best(["a"], G) is None
    assert ev.m7_best(["a", "b"], G) == 0.0
