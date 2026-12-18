"""Quyết định cho từng nhóm: use case, xếp hạng, ảnh đề xuất, có cần hỏi user không.

Điểm = w · x, trong đó x là vector đặc trưng *tương đối trong nhóm* và w là trọng số
theo thể loại ("people" / "scene"), khởi đầu bằng tiêu chuẩn chung và được học dần từ
các lựa chọn của user (learn.py).
"""
from __future__ import annotations

import math

from pathlib import Path

import numpy as np

from ..config import Settings
from . import people

# TẠM TẮT (người dùng 2026-12-17): "gu"/bố cục khác mục tiêu lọc ảnh trùng & ảnh giống nhau -> để giai đoạn sau.
# Bật lại: AESTHETIC_ENABLED = True (đã kiểm: Photo Triage 54% -> 64%, ảnh cưới không đổi).
AESTHETIC_ENABLED = False
AESTHETIC_W = 0.25  # trọng số điểm "gu" học từ Photo Triage (chọn để không làm kém bộ ảnh cưới)
AESTHETIC_SPREAD = 3.0      # ảnh khác bố cục nhiều -> trọng số "gu" gấp tới 4 lần
AESTHETIC_COS_HI = 0.92
AESTHETIC_COS_RANGE = 0.15
_AESTHETIC = None


def aesthetic(members: list[dict]) -> np.ndarray:
    """Điểm "gu" chung học từ hàng nghìn người chấm (Photo Triage): w · emb, trừ trung bình nhóm.
    Thiếu file trọng số hoặc thiếu emb -> 0 (không ảnh hưởng)."""
    global _AESTHETIC
    if not AESTHETIC_ENABLED:
        return np.zeros(len(members))
    if _AESTHETIC is None:
        f = Path(__file__).resolve().parents[1] / "data" / "aesthetic_dino.npy"
        _AESTHETIC = np.load(f) if f.exists() else False
    if _AESTHETIC is False or not all(m.get("emb") for m in members):
        return np.zeros(len(members))
    from .features import unpack
    E = np.stack([unpack(m["emb"], np.float16).astype(np.float32) for m in members])
    v = E @ _AESTHETIC
    # Ảnh gần như y hệt (chụp liên tiếp): khác biệt chủ yếu là lỗi (mắt, mờ) -> "gu" chỉ là phụ.
    # Ảnh khác bố cục/góc chụp: "gu" (bố cục, khung hình) mới là điều người chọn quan tâm.
    En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    n = len(members)
    cos = float(((En @ En.T).sum() - n) / max(n * (n - 1), 1))
    scale = 1.0 + AESTHETIC_SPREAD * float(np.clip((AESTHETIC_COS_HI - cos) / AESTHETIC_COS_RANGE, 0, 1))
    return (v - v.mean()) * scale


FEATURES = {
    "scene": ["subject_sharp_z", "global_sharp_z", "exposure", "noise_z", "tilt_abs", "resolution_z",
              "fault_score", "aesthetic"],
    "people": people.PICK_FEATURES + ["subject_sharp_z", "exposure", "fault_score", "aesthetic"],
}
DEFAULT_WEIGHTS = {
    "scene": [1.5, 0.5, 2.0, -0.5, -0.3, 0.3, -3.0, AESTHETIC_W],
    # people: học từ 257 nhóm có nhãn "ảnh nên giữ" (3 album; tools/train_pick.py) -> data/pick_weights.json
    "people": None,
}
# Dấu bắt buộc của trọng số (khi học theo user cũng không được lật): +1 >= 0, -1 <= 0, 0 tự do
SIGNS = {
    "scene": [1, 1, 1, -1, -1, 1, -1, 0],
    # mất mặt / không đọc được / quay đi / cúi / lỗi: chỉ được trừ; mở mắt / cười / nét / mặt to: chỉ được cộng
    "people": [-1, -1, 1, 1, -1, 1, 0, 1, 1, -1, 0, 0, -1, 0],
}

_PICK_FILE = Path(__file__).resolve().parents[1] / "data" / "pick_weights.json"


def _people_prior() -> list[float]:
    import json
    try:
        d = json.loads(_PICK_FILE.read_text(encoding="utf-8"))
        if d.get("features") == FEATURES["people"][:-1]:
            return list(d["weights"]) + [AESTHETIC_W]
    except (OSError, ValueError):
        pass
    return [-0.7, -0.35, 0.2, 0.55, -0.55, 0.45, 0.0, 0.15, 0.6, -0.1, 0.0, 0.1, -0.4, AESTHETIC_W]


DEFAULT_WEIGHTS["people"] = _people_prior()

# ngưỡng tuyệt đối cho ảnh đơn (UC5) — sẽ tinh chỉnh với dữ liệu thật
SINGLE_BLUR = 4.5        # subject_sharpness dưới mức này = ảnh mờ (SPAQ/KonIQ: bắt ~62% ảnh mờ, báo nhầm ~1.5%)
SINGLE_EXPOSURE = 0.35
CLOSE_MARGIN = 0.6       # 2 ảnh đầu chênh điểm ít hơn mức này = khó chọn
EXPRESSION_SPREAD = 0.45


def _z(vals) -> np.ndarray:
    a = np.asarray(vals, dtype=float)
    sd = a.std()
    return (a - a.mean()) / sd if sd > 1e-6 else np.zeros_like(a)


def _category(members: list[dict]) -> str:
    return "people" if any(m["faces"] for m in members) else "scene"


def _face_stats(m: dict):
    fs = m["faces"]
    if not fs:
        return None, None, m["subject_sharpness"]
    w = np.array([f["area"] for f in fs])
    w = w / w.sum()
    return (min(f["eyes_open"] for f in fs),
            float(sum(f["smile"] * wi for f, wi in zip(fs, w))),
            float(sum(f["sharpness"] * wi for f, wi in zip(fs, w))))


def vectors(members: list[dict], category: str, fault_score: list[float],
            pstats: dict | None = None) -> np.ndarray:
    subj = _z([m["subject_sharpness"] for m in members])
    glob = _z([m["sharpness"] for m in members])
    noise = _z([m["noise"] for m in members])
    res = _z([math.log(m["width"] * m["height"]) for m in members])
    if category == "scene":
        return np.column_stack([subj, glob, [m["exposure"] for m in members], noise,
                                [min(abs(m["tilt"]), 10) / 10 for m in members], res, fault_score,
                                aesthetic(members)])
    return np.column_stack([people.pick_features(members), subj, [m["exposure"] for m in members],
                            fault_score, aesthetic(members)])


def _single_faults(m: dict) -> list[str]:
    out = []
    if m["subject_sharpness"] < SINGLE_BLUR:
        out.append("ảnh bị mờ / rung")
    if m.get("exposure_abs", m["exposure"]) < SINGLE_EXPOSURE:
        out.append("cháy sáng" if m["clip_hi"] > 0.05 else "quá tối" if m["brightness"] < 0.2 else "phơi sáng kém")
    big = max((f.get("px", 999) for f in m["faces"]), default=0)
    for k, f in enumerate(m["faces"]):
        who = f"Người {k + 1}" if len(m["faces"]) > 1 else "Người"
        # chỉ mặt chính, đủ lớn, nhìn gần thẳng (mặt nghiêng / mặt người qua đường đọc mắt không tin cậy)
        if (not f.get("analyzed", True) or f.get("px", 999) < max(people.SINGLE_FACE_PX, 0.5 * big)
                or f.get("det_score", 1.0) < 0.8 or abs(f.get("yaw", 0.0)) > people.SINGLE_MAX_YAW):
            continue
        if f["eyes_open"] < people.EYES_CLOSED:
            out.append(f"{who}: nhắm mắt")
        elif f["eyes_open"] < people.EYES_CLOSED_SINGLE:
            out.append(f"{who}: nhắm mắt / nhìn xuống")
    return out


def _info(m: dict) -> dict:
    eyes, smile, _ = _face_stats(m)
    return {"sharpness": round(m["subject_sharpness"], 2), "exposure": round(m["exposure"], 2),
            "people": max(len(m["faces"]), len(m["poses"])),
            "eyes_open": None if eyes is None else round(eyes, 2),
            "smile": None if smile is None else round(smile, 2)}


def decide(members: list[dict], settings: Settings, weights: dict, kind: str | None = None) -> dict:
    n = len(members)
    category = _category(members)
    info = [_info(m) for m in members]
    mode = settings.mode

    # ---------------- ảnh đơn: "single" hoặc UC5
    if n == 1:
        f = _single_faults(members[0])
        need = bool(f) and mode != "auto"
        return {"use_case": "UC5" if f else "single", "category": category, "rank": [0], "keep": 0,
                "scores": [0.0], "faults": [f], "vectors": [[0.0] * len(FEATURES[category])],
                "info": info, "need_review": need,
                "reasons": (["Ảnh đơn có lỗi: " + ", ".join(f) + " — giữ hay bỏ?"] if f else [])}

    # ---------------- UC1: trùng y hệt -> giữ bản độ phân giải / dung lượng lớn nhất
    # chỉ khi các bản khác cỡ (bản resize / nén lại); cùng cỡ thì vẫn chấm lỗi như ảnh liên tiếp
    if kind == "duplicate" and len({(m["width"], m["height"]) for m in members}) > 1:
        rank = sorted(range(n), key=lambda i: (-members[i]["width"] * members[i]["height"],
                                               -members[i]["file_size"]))
        return {"use_case": "UC1", "category": category, "rank": rank, "keep": rank[0],
                "scores": [0.0] * n, "faults": [[] for _ in range(n)],
                "vectors": [[0.0] * len(FEATURES[category])] * n, "info": info,
                "need_review": False, "reasons": ["Ảnh trùng — giữ bản chất lượng cao nhất"]}

    # ---------------- UC2 / UC3
    if category == "people":
        labels, fscore, pstats = people.faults(members)
    else:
        labels, fscore = people.intruders(members)
        pstats = None
        for i, m in enumerate(members):
            if m.get("exposure_abs", m["exposure"]) < SINGLE_EXPOSURE:
                labels[i].append("phơi sáng kém")
    X = vectors(members, category, fscore, pstats)
    w = np.asarray(weights.get(category, DEFAULT_WEIGHTS[category]), dtype=float)
    scores = X @ w
    if category == "people":
        # điểm học từ nhãn đã gồm cả lỗi (mất mặt, quay đi, nhắm mắt...) dưới dạng mức độ liên tục;
        # xếp "ít lỗi trước" cứng làm chọn kém hơn (lỗi đếm theo ngưỡng hay báo nhầm)
        rank = sorted(range(n), key=lambda i: -float(scores[i]))
    else:
        # SPEC 4.2: ÍT LỖI NHẤT trước, điểm tổng chỉ phân định giữa các ảnh cùng mức lỗi
        rank = sorted(range(n), key=lambda i: (round(float(fscore[i]), 3), -float(scores[i])))
    # An toàn (người dùng chọn "chấm lỗi là chính"): điểm "gu" chỉ được đổi ảnh giữ lại khi
    # ảnh mới KHÔNG nhiều lỗi hơn ảnh máy chọn nếu bỏ "gu" ra.
    k_aes = FEATURES[category].index("aesthetic")
    base = scores - X[:, k_aes] * w[k_aes]
    safe = int(np.argmax(base))
    if fscore[rank[0]] > fscore[safe]:
        rank.remove(safe)
        rank.insert(0, safe)
    top, second = rank[0], rank[1]
    margin = float(scores[top] - scores[second])
    reasons: list[str] = []
    hard = False

    if category == "people":
        uc = "UC3"
        # 2 ảnh đầu cùng có lỗi và điểm sát nhau -> khó. (Cả hai không lỗi, gần giống nhau
        # thì chọn tấm nào cũng ổn -> máy tự chọn, không làm phiền user.)
        if fscore[top] > 0 and fscore[top] == fscore[second] and margin < CLOSE_MARGIN:
            hard = True
            reasons.append(f"2 ảnh tốt nhất cùng số lỗi và điểm gần bằng nhau (chênh {margin:.2f})")
        if fscore[top] >= 1.0:  # còn lỗi chính (nhắm mắt, quay đi, mặt mờ)
            hard = True
            reasons.append("ảnh tốt nhất vẫn còn lỗi: " + ", ".join(labels[top]))
        # lỗi có ở MỌI tấm (so tương đối không thấy): xét ảnh giữ lại như ảnh đơn
        sf = _single_faults(members[top])
        if sf:
            hard = True
            reasons.append("ảnh tốt nhất có lỗi (mọi tấm đều vậy): " + ", ".join(sf))
        # biểu cảm của CÙNG 1 người thay đổi rõ (cười tươi <-> nghiêm) giữa các tấm không lỗi chính
        # -> chọn theo gu, nhờ user. (Mắt nhắm / quay đi đã được tính ở phần lỗi.)
        clean = [i for i in range(n) if fscore[i] < 1.0]
        spread = 0.0
        for tr in pstats["tracks"]:
            vals = [members[i]["faces"][tr[i]]["smile"] for i in clean
                    if tr[i] is not None and members[i]["faces"][tr[i]]["analyzed"]
                    and members[i]["faces"][tr[i]]["px"] >= people.MIN_FACE_PX]
            if len(vals) >= 2:
                spread = max(spread, max(vals) - min(vals))
        if spread >= EXPRESSION_SPREAD:
            hard = True
            reasons.append(f"biểu cảm thay đổi rõ giữa các tấm đẹp (cười tươi / nghiêm: {spread:.2f})")
        need = {"auto": False, "balanced": hard, "careful": True}[mode]
    else:
        uc = "UC2"
        close = margin < CLOSE_MARGIN / 2
        if close:
            reasons.append(f"2 ảnh tốt nhất điểm gần bằng nhau (chênh {margin:.2f})")
        need = {"auto": False, "balanced": False, "careful": close}[mode]

    return {"use_case": uc, "category": category, "rank": rank, "keep": top,
            "scores": [round(float(x), 4) for x in scores], "faults": labels,
            "vectors": X.round(4).tolist(), "info": info, "need_review": bool(need),
            "reasons": reasons}
