"""Unit test cho tầng engine (people / scoring / similarity / learn).

Không cần model: mọi đặc trưng là dict dựng tay, giống đầu ra của features.extract().
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import culler.config as config  # noqa: E402
from culler.config import Settings  # noqa: E402
from culler.engine import features, learn, people, scoring, similarity  # noqa: E402

TINY = features.TINY


# ---------------------------------------------------------------- dựng dữ liệu giả
def _emb(seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(384).astype(np.float32)
    v /= np.linalg.norm(v)
    return features.pack(v, np.float16)


def _tiny(seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    return features.pack(rng.integers(0, 256, (TINY, TINY), dtype=np.uint8), np.uint8)


def face(center=(0.5, 0.4), eyes=0.9, smile=0.5, yaw=0.0, look_away=0.0, jaw=0.0,
         mouth_odd=0.0, sharp=5.0, area=0.05) -> dict:
    cx, cy = center
    return {
        "box": [cx - 0.1, cy - 0.1, cx + 0.1, cy + 0.1], "center": [cx, cy], "area": area,
        "eyes_open": eyes, "smile": smile, "jaw_open": jaw, "mouth_odd": mouth_odd,
        "look_away": look_away, "yaw": yaw, "pitch": 0.0, "sharpness": sharp,
        "px": 120, "analyzed": True, "det_score": 0.9,
    }


def pose(rwr_x: float = 0.7) -> dict:
    """13 điểm theo thứ tự features.POSE_POINTS; vai cách nhau 0.2, thân 0.3; vis 0.95.
    Cổ tay phải (index 6) nằm tại rwr_x."""
    xy = [(0.5, 0.15),                     # 0 mũi
          (0.4, 0.3), (0.6, 0.3),          # 1-2 vai trái/phải
          (0.35, 0.45), (0.65, 0.45),      # 3-4 khuỷu
          (0.3, 0.6), (rwr_x, 0.45),       # 5-6 cổ tay
          (0.42, 0.6), (0.58, 0.6),        # 7-8 hông
          (0.42, 0.8), (0.58, 0.8),        # 9-10 gối
          (0.42, 0.95), (0.58, 0.95)]      # 11-12 cổ chân
    pts = [[x, y, 0.95] for x, y in xy]
    return {"points": pts, "box": [0.3, 0.15, max(rwr_x, 0.65), 0.95]}


def photo(name="a.jpg", ts=0.0, faces=(), poses=(), emb_seed=0, phash="0" * 16,
          dhash="0" * 16, w=4000, h=3000, size=2_000_000, subj=6.0, sharp=6.0,
          expo=0.8, bright=0.45, clip_hi=0.0, noise=1.0, tilt=0.0, tiny_seed=0) -> dict:
    return {
        "path": f"/anh/{name}", "timestamp": ts, "file_size": size,
        "width": w, "height": h, "aspect": round(w / h, 3),
        "sharpness": sharp, "subject_sharpness": subj,
        "exposure": expo, "brightness": bright, "clip_hi": clip_hi, "clip_lo": 0.0,
        "noise": noise, "tilt": tilt, "phash": phash, "dhash": dhash,
        "tiny": _tiny(tiny_seed), "emb": _emb(emb_seed),
        "faces": list(faces), "poses": list(poses),
    }


# ---------------------------------------------------------------- people.faults
def test_closed_eyes_in_one_photo_is_labelled():
    m1 = photo("1.jpg", faces=[face(eyes=0.7)])
    m2 = photo("2.jpg", ts=1, faces=[face(eyes=0.1)])
    labels, score, _ = people.faults([m1, m2])
    assert labels[0] == []
    assert any("nhắm mắt" in s for s in labels[1])
    assert score[1] >= people.MAJOR
    assert score[0] == 0.0


def test_person_missing_face_without_body_is_not_a_fault():
    # không thấy cả mặt lẫn thân: có thể máy dò sót -> không tính lỗi (tránh loại nhầm)
    m1 = photo("1.jpg", faces=[face()])
    m2 = photo("2.jpg", ts=1, faces=[])
    labels, score, _ = people.faults([m1, m2])
    assert labels[1] == []
    assert score[1] == 0.0


def test_person_missing_face_but_body_visible_is_turned_away():
    m1 = photo("1.jpg", faces=[face(center=(0.5, 0.4))])
    m2 = photo("2.jpg", ts=1, faces=[face(center=(0.5, 0.4))])
    body = {"points": [], "box": [0.3, 0.2, 0.7, 0.9]}   # thân vẫn thấy quanh vị trí mặt
    m3 = photo("3.jpg", ts=2, faces=[], poses=[body])
    labels, score, _ = people.faults([m1, m2, m3])
    assert labels[2] == ["Người: quay mặt đi / bị che"]
    assert score[2] == people.MAJOR


# ---------------------------------------------------------------- scoring.decide
def test_decide_people_group_keeps_eyes_open_photo():
    closed = photo("1.jpg", faces=[face(eyes=0.1)])
    opened = photo("2.jpg", ts=1, faces=[face(eyes=0.9)])
    d = scoring.decide([closed, opened], Settings(mode="auto"), scoring.DEFAULT_WEIGHTS)
    assert d["category"] == "people"
    assert d["use_case"] == "UC3"
    assert d["keep"] == 1
    assert d["rank"][0] == 1
    assert d["need_review"] is False


def test_balanced_asks_when_best_photo_still_has_major_fault():
    a = photo("1.jpg", faces=[face(eyes=0.1)])
    b = photo("2.jpg", ts=1, faces=[face(eyes=0.1)])
    d = scoring.decide([a, b], Settings(mode="balanced"), scoring.DEFAULT_WEIGHTS)
    assert d["need_review"] is True
    assert d["reasons"]
    assert scoring.decide([a, b], Settings(mode="auto"),
                          scoring.DEFAULT_WEIGHTS)["need_review"] is False


def test_balanced_does_not_ask_for_clean_people_group():
    a = photo("1.jpg", faces=[face(eyes=0.9)])
    b = photo("2.jpg", ts=1, faces=[face(eyes=0.9)])
    d = scoring.decide([a, b], Settings(mode="balanced"), scoring.DEFAULT_WEIGHTS)
    assert d["need_review"] is False


def test_careful_always_asks_for_people_group():
    a = photo("1.jpg", faces=[face(eyes=0.9)])
    b = photo("2.jpg", ts=1, faces=[face(eyes=0.9)])
    d = scoring.decide([a, b], Settings(mode="careful"), scoring.DEFAULT_WEIGHTS)
    assert d["need_review"] is True


@pytest.mark.parametrize("mode, need", [("auto", False), ("balanced", True), ("careful", True)])
def test_single_blurry_photo_is_uc5(mode, need):
    m = photo("solo.jpg", subj=2.0)
    d = scoring.decide([m], Settings(mode=mode), scoring.DEFAULT_WEIGHTS)
    assert d["use_case"] == "UC5"
    assert d["need_review"] is need
    assert d["keep"] == 0


def test_duplicate_keeps_largest_resolution():
    small = photo("small.jpg", w=2000, h=1500, size=300_000)
    large = photo("large.jpg", ts=1, w=4000, h=3000, size=2_000_000)
    d = scoring.decide([small, large], Settings(mode="balanced"), scoring.DEFAULT_WEIGHTS,
                       kind="duplicate")
    assert d["use_case"] == "UC1"
    assert d["keep"] == 1
    assert d["rank"] == [1, 0]
    assert d["need_review"] is False


def test_scene_group_auto_never_asks():
    a = photo("1.jpg", expo=0.80)
    b = photo("2.jpg", ts=1, expo=0.80)
    d = scoring.decide([a, b], Settings(mode="auto"), scoring.DEFAULT_WEIGHTS)
    assert d["use_case"] == "UC2"
    assert d["category"] == "scene"
    assert d["need_review"] is False


# ---------------------------------------------------------------- similarity
def test_identical_features_are_duplicate():
    """Bản lưu lại / resize: trùng. Không dùng giờ chụp; ảnh liên tiếp gần y hệt
    nhưng CÙNG cỡ vẫn được chấm lỗi (scoring chỉ coi là UC1 khi các bản khác cỡ)."""
    a = photo("a.jpg", ts=0.0)
    b = dict(a, path="/anh/b.jpg", timestamp=999.0, width=2000, height=1500)
    cmp = similarity.compare(a, b)
    assert cmp["duplicate"] is True
    assert cmp["same"] is True
    groups = similarity.build_groups([a, b], Settings())
    assert len(groups) == 1
    assert sorted(groups[0]["members"]) == [0, 1]
    assert groups[0]["kind"] == "duplicate"


def test_same_embedding_but_different_people_count_is_not_same():
    body = {"points": [], "box": [0.3, 0.2, 0.7, 0.9]}
    a = photo("1.jpg", faces=[face()], poses=[body], phash="0" * 16, dhash="0" * 16)
    b = photo("2.jpg", ts=1, faces=[face(), face(center=(0.2, 0.4))], poses=[body, body],
              phash="f" * 16, dhash="f" * 16)
    cmp = similarity.compare(a, b)
    assert cmp["sim"] > 0.99
    assert cmp["same"] is False
    assert cmp["duplicate"] is False
    assert cmp["why"] == "số người khác nhau"


def test_wrist_moved_more_than_torso_length_is_different_pose():
    a = photo("1.jpg", poses=[pose(rwr_x=0.7)], phash="0" * 16, dhash="0" * 16)
    b = photo("2.jpg", ts=1, poses=[pose(rwr_x=0.2)], phash="f" * 16, dhash="f" * 16)
    assert similarity.pose_change(a, b) > similarity.POSE_LIMB_DIFF
    cmp = similarity.compare(a, b)
    assert cmp["same"] is False
    assert cmp["why"].startswith("tư thế khác")


def test_small_wrist_move_keeps_same_pose():
    a = photo("1.jpg", poses=[pose(rwr_x=0.7)], phash="0" * 16, dhash="0" * 16)
    b = photo("2.jpg", ts=1, poses=[pose(rwr_x=0.72)], phash="f" * 16, dhash="f" * 16)
    assert similarity.pose_change(a, b) < similarity.POSE_LIMB_DIFF
    assert similarity.compare(a, b)["same"] is True


# ---------------------------------------------------------------- learn
@pytest.fixture()
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"
    monkeypatch.setattr(config, "HOME_DIR", d)
    monkeypatch.setattr(learn, "HOME_DIR", d)
    return d


def test_load_weights_returns_defaults_without_memory(home):
    w = learn.load_weights()
    assert w["people"] == list(scoring.DEFAULT_WEIGHTS["people"])
    assert w["scene"] == list(scoring.DEFAULT_WEIGHTS["scene"])


def test_training_raises_weight_of_preferred_feature(home):
    smile_idx = scoring.FEATURES["people"].index("smile_rel")
    rng = np.random.default_rng(0)
    for k in range(20):
        vecs = rng.standard_normal((2, len(scoring.FEATURES["people"])))
        smile = rng.uniform(0.0, 1.0, size=2)
        vecs[:, smile_idx] = smile                # user thích ảnh cười hơn
        chosen = int(np.argmax(smile))
        learn.record_choice(f"sess{k}", f"grp{k}", "people", [f"p{k}a", f"p{k}b"],
                            vecs.tolist(), [chosen])

    result = learn.train()
    assert result["people"]["status"] == "đã học"
    assert result["people"]["pairs"] == 20
    assert result["people"]["acc_learned"] >= result["people"]["acc_default"]

    prior = scoring.DEFAULT_WEIGHTS["people"][smile_idx]
    learned = learn.load_weights()["people"]
    assert learned[smile_idx] > prior
    assert len(learned) == len(scoring.FEATURES["people"])
    assert (home / "weights.json").exists()


def test_build_groups_ignores_time_name_and_order(monkeypatch):
    """Gom nhóm chỉ theo nội dung: đổi giờ chụp, đổi tên file, đảo thứ tự -> cùng kết quả.
    Không nối dây: 0~1, 1~2 nhưng 0 khác nội dung 2 -> 0 không chung nhóm với 2."""
    import random
    from culler.config import Settings
    from culler.engine import similarity as S
    sims = {(0, 1): 0.90, (1, 2): 0.95, (0, 2): 0.88, (2, 3): 0.20, (0, 3): 0.10, (1, 3): 0.15}
    not_same = {(0, 2)}

    def fake_compare(a, b):
        i, j = sorted((a["id"], b["id"]))
        return {"sim": sims.get((i, j), 0.0), "same": (i, j) not in not_same,
                "duplicate": False, "why": ""}

    monkeypatch.setattr(S, "compare", fake_compare)
    monkeypatch.setattr(S, "same_subjects", lambda a, b: False)

    def run(ts, names, order):
        feats = [{"id": k, "timestamp": ts[k], "path": names[k]} for k in order]
        gs = S.build_groups(feats, Settings())
        return sorted(sorted(feats[i]["id"] for i in g["members"]) for g in gs)

    base = run([0, 1, 2, 3], ["a", "b", "c", "d"], [0, 1, 2, 3])
    assert base == [[0], [1, 2], [3]]
    rnd = random.Random(1)
    for _ in range(5):
        ts = [rnd.uniform(0, 1e5) for _ in range(4)]
        names = rnd.sample(["x", "y", "z", "w"], 4)
        order = rnd.sample(range(4), 4)
        assert run(ts, names, order) == base


def test_identity_changed_detects_swapped_person():
    """Khách lần lượt chụp với cô dâu: cô dâu giữ nguyên, người đứng cạnh đổi -> khác cảnh."""
    import numpy as np
    from culler.engine import similarity as S
    from culler.engine.features import pack
    rng = np.random.default_rng(0)
    bride, friend_a, friend_b = (v / np.linalg.norm(v) for v in rng.normal(size=(3, 128)))

    def img(other):
        mk = lambda v, x: {"id": pack(v, np.float16), "px": 150, "yaw": 0.0, "det_score": 0.95,
                           "center": [x, 0.3]}
        return {"faces": [mk(bride, 0.4), mk(other, 0.6)]}

    assert S.identity_changed(img(friend_a), img(friend_a)) > 0.9
    assert S.identity_changed(img(friend_a), img(friend_b)) < S.ID_SAME


def test_aesthetic_is_neutral_without_embeddings():
    """Thiếu vector ảnh (vd. dữ liệu giả) -> điểm "gu" = 0, không làm lệch kết quả."""
    from culler.engine import scoring
    assert list(scoring.aesthetic([{"emb": None}, {"emb": None}])) == [0.0, 0.0]


# ---------------------------------------------------------------- mô hình cặp + dữ liệu hình học
def test_tree_model_runner_follows_splits():
    from culler.engine import pairmodel
    m = {"baseline": -1.0, "trees": [
        {"feat": [0, 0, 0], "thr": [0.5, 0, 0], "left": [1, 0, 0], "right": [2, 0, 0],
         "leaf": [0, 1, 1], "value": [0, -2.0, 3.0]}]}
    assert pairmodel._tree_score(m, np.array([0.2])) == -3.0
    assert pairmodel._tree_score(m, np.array([0.9])) == 2.0


def test_geo_sidecar_roundtrip_and_features(tmp_path):
    from culler.app import pipeline
    from culler.engine import pairmodel
    rng = np.random.default_rng(0)
    tok = rng.normal(size=(256, 64)).astype(np.float16)
    xy = rng.random((300, 2)).astype(np.float16)
    kd = rng.integers(0, 256, (300, 32), dtype=np.uint8)
    name = pipeline._save_geo(tmp_path, "k1", {"tok": tok, "kxy": xy, "kd": kd})
    f = {"geo": name}
    pipeline._attach_geo(f, tmp_path)
    g = pairmodel.geo_features(f, dict(f))
    assert g[-1] == 1.0                       # có dữ liệu
    assert g[0] == pytest.approx(1.0)         # chính nó: mọi mảnh khớp 2 chiều
    assert g[6] == pytest.approx(0.0, abs=1e-3)  # không zoom
    pipeline._prune_geo(tmp_path, set())
    assert not list(tmp_path.iterdir())
    assert pairmodel.geo_features({}, {}) == pairmodel.GEO_NEUTRAL
