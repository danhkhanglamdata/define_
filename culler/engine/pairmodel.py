"""Mô hình "2 ảnh có cùng cảnh không" học từ các cặp ảnh đã được duyệt bằng mắt.

Định nghĩa của user: CÙNG người chính, CÙNG chỗ, CÙNG tư thế, CÙNG vật đang cầm -> chỉ giữ 1 ảnh.
Bỏ qua: máy xê dịch, người bước lệch trong khung, người phía sau, nét mặt (chớp/cười).
Khác: người chính khác / thêm bớt, đổi cử chỉ (thả tim, che miệng, giơ ngón cái, cúi lạy...),
đổi vật cầm trên tay (bố mẹ bê lần lượt từng lẵng/mâm lễ: mỗi lẵng là 1 cảnh),
đổi chỗ/phông, ngang <-> dọc, cảnh rộng <-> cận.

Mọi số đo đều ĐỐI XỨNG (xét cả 2 chiều) và chỉ dựa vào nội dung ảnh.
Thêm 2 nhóm số đo "hình học" (đợt 1 của lộ trình nghiên cứu):
  - so khớp 256 mảnh ảnh (patch token DINOv2): tỉ lệ mảnh khớp 2 chiều, độ giống trung bình, độ
    giống từng ô 4x4 tại CÙNG vị trí, độ dịch chỗ của mảnh khớp -> bắt cảnh rộng/cận, đổi phông;
  - điểm ORB + RANSAC (dịch/xoay/co giãn): số điểm khớp, số điểm khớp hình học, mức zoom |log s|.
Mô hình: cây tăng cường (gradient boosting) xuất ra JSON, chạy bằng numpy (không cần sklearn).
Trọng số: culler/data/pair_model.json (huấn luyện bằng tools/train_pairs.py).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import cv2

from . import similarity as S

MODEL_FILE = Path(__file__).resolve().parents[1] / "data" / "pair_model.json"
FEATURES = ["sim", "pose", "hdy", "hface", "helb", "idall", "idc", "people", "region", "logscale",
            "aspect", "subj", "subj_id", "subj_wr", "nf",
            "t_mnn", "t_best", "t_cell", "t_disp", "o_good", "o_inl", "o_scale", "o_ratio", "geo_ok",
            "h_mouth", "h_hands", "h_bow"]
GEO_NEUTRAL = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]   # không có dữ liệu hình học


@lru_cache(maxsize=3000)
def _geo(path: str):
    d = np.load(path)
    t = d["tok"].astype(np.float32)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-6
    g = t.reshape(4, 4, 4, 4, -1).mean((1, 3))
    g /= np.linalg.norm(g, axis=-1, keepdims=True) + 1e-6
    return t, g, d["kxy"].astype(np.float32), d["kd"]


_YX = np.divmod(np.arange(256), 16)


def _tokens(ta, ga, tb, gb) -> list[float]:
    """So 256 mảnh ảnh hai chiều (ma trận giống nhau tính 1 lần, đối xứng)."""
    M = ta @ tb.T
    ab, ba = M.argmax(1), M.argmax(0)
    ya, xa = _YX
    mnn, disp = [], []
    for fwd, bwd in ((ab, ba), (ba, ab)):
        keep = bwd[fwd] == np.arange(256)
        yb, xb = np.divmod(fwd, 16)
        mnn.append(float(keep.mean()))
        disp.append(float(np.hypot(xa[keep] - xb[keep], ya[keep] - yb[keep]).mean() / 16) if keep.any() else 1.0)
    best = float((M.max(1).mean() + M.max(0).mean()) / 2)
    return [sum(mnn) / 2, best, float((ga * gb).sum(-1).mean()), sum(disp) / 2]


_BF = cv2.BFMatcher(cv2.NORM_HAMMING)


def _orb(xa, da, xb, db) -> list[float]:
    if len(da) < 10 or len(db) < 10:
        return [0.0, 0.0, 0.0, 0.0]
    m = _BF.knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.8 * x[1].distance]
    if len(good) < 8:
        return [len(good) / 1000, 0.0, 0.0, 0.0]
    A = xa[[g.queryIdx for g in good]]
    B = xb[[g.trainIdx for g in good]]
    cv2.setRNGSeed(0)   # RANSAC lặp lại được: cùng ảnh -> cùng kết quả
    T, inl = cv2.estimateAffinePartial2D(A, B, method=cv2.RANSAC, ransacReprojThreshold=0.01,
                                         maxIters=3000)
    if T is None:
        return [len(good) / 1000, 0.0, 0.0, 0.0]
    n = int(inl.sum())
    sc = float(np.hypot(T[0, 0], T[1, 0]))
    return [len(good) / 1000, n / 1000, float(abs(np.log(max(sc, 1e-3)))), n / max(1, len(good))]


def geo_features(a: dict, b: dict) -> list[float]:
    pa, pb = a.get("_geo_path"), b.get("_geo_path")
    if not pa or not pb:
        return list(GEO_NEUTRAL)
    try:
        (ta, ga, xa, da), (tb, gb, xb, db) = _geo(pa), _geo(pb)
    except (OSError, ValueError, KeyError):
        return list(GEO_NEUTRAL)
    # ORB không đối xứng (A->B khác B->A): luôn so theo 1 chiều cố định (đường dẫn nhỏ trước)
    # để kết quả không phụ thuộc thứ tự truyền vào; 1 chiều = nửa thời gian so với 2 chiều.
    o = _orb(xa, da, xb, db) if pa <= pb else _orb(xb, db, xa, da)
    t = _tokens(ta, ga, tb, gb)
    return [*t, *o, 1.0]


def _bodies(f: dict):
    out = []
    for p in f.get("poses", []):
        P = np.asarray(p.get("points", []), float)
        if len(P) < 13 or min(P[1, 2], P[2, 2]) < 0.7:
            continue
        sw = float(np.linalg.norm(P[1, :2] - P[2, :2]))
        if sw >= 0.03:
            out.append((P, P[[1, 2], :2].mean(0), sw))
    return out


def _hands(a: dict, b: dict) -> tuple[float, float, float]:
    """Đổi tay của từng người (ghép theo vị trí vai): (độ cao cổ tay so vai, khoảng cách cổ tay-mũi,
    độ cao khuỷu tay), đơn vị = bề rộng vai. Bắt thả tim / che miệng / chỉ tay / chắp tay."""
    A, B = _bodies(a), _bodies(b)
    dy = dface = elb = 0.0
    for P, sh, sw in A:
        if not B:
            break
        Q, sh2, sw2 = min(B, key=lambda t: float(np.linalg.norm(t[1] - sh)))
        if np.linalg.norm(sh2 - sh) > 1.5 * max(sw, sw2):
            continue
        s = max(sw, sw2)
        for w, e in ((5, 3), (6, 4)):
            if P[w, 2] > 0.6 and Q[w, 2] > 0.6:
                dy = max(dy, abs((P[w, 1] - sh[1]) - (Q[w, 1] - sh2[1])) / s)
                if P[0, 2] > 0.5 and Q[0, 2] > 0.5:
                    dface = max(dface, abs(np.linalg.norm(P[w, :2] - P[0, :2])
                                           - np.linalg.norm(Q[w, :2] - Q[0, :2])) / s)
            if P[e, 2] > 0.6 and Q[e, 2] > 0.6:
                elb = max(elb, abs((P[e, 1] - sh[1]) - (Q[e, 1] - sh2[1])) / s)
    return float(dy), float(dface), float(elb)


# chỉ số trong "more" (features.POSE_MORE): 2,3 tai; 4,5 khoé miệng; 6..11 đầu ngón tay
def _fine(a: dict, b: dict) -> tuple[float, float, float]:
    """Cử chỉ tinh từ điểm phụ của từng người (ghép theo vai), đơn vị = bề rộng vai:
    đổi khoảng cách tay gần miệng nhất (che miệng/hôn tay), đổi khoảng cách 2 ngón trỏ (chắp tay,
    thả tim), đổi độ cao tai so với vai (cúi chào/cúi lạy)."""
    def bodies(f):
        out = []
        for p in f.get("poses", []):
            P = np.asarray(p.get("points", []), float)
            Q = np.asarray(p.get("more", []), float)
            if len(P) < 13 or len(Q) < 12 or min(P[1, 2], P[2, 2]) < 0.7:
                continue
            sw = float(np.linalg.norm(P[1, :2] - P[2, :2]))
            if sw >= 0.03:
                out.append((P, Q, P[[1, 2], :2].mean(0), sw))
        return out

    def stats(P, Q, sh, sw):
        hands = [x for x in (*Q[6:12], P[5], P[6]) if x[2] > 0.5]
        mouth = Q[4:6] if min(Q[4, 2], Q[5, 2]) > 0.5 else None
        hm = (min(float(np.linalg.norm(h[:2] - mouth[:, :2].mean(0))) for h in hands) / sw
              if hands and mouth is not None else None)
        hh = float(np.linalg.norm(Q[8, :2] - Q[9, :2])) / sw if min(Q[8, 2], Q[9, 2]) > 0.5 else None
        ears = [e for e in Q[2:4] if e[2] > 0.5]
        bow = (float(np.mean([e[1] for e in ears])) - sh[1]) / sw if ears else None
        return hm, hh, bow

    A, B = bodies(a), bodies(b)
    out = [0.0, 0.0, 0.0]
    for P, Q, sh, sw in A:
        if not B:
            break
        P2, Q2, sh2, sw2 = min(B, key=lambda t: float(np.linalg.norm(t[2] - sh)))
        if np.linalg.norm(sh2 - sh) > 1.5 * max(sw, sw2):
            continue
        s1, s2 = stats(P, Q, sh, sw), stats(P2, Q2, sh2, sw2)
        for k in range(3):
            if s1[k] is not None and s2[k] is not None:
                out[k] = max(out[k], min(abs(s1[k] - s2[k]), 3.0))
    return out[0], out[1], out[2]


def _id_all(a: dict, b: dict):
    """Độ giống thấp nhất của người chính tấm a với bất kỳ ai ở tấm b (mọi góc mặt, mặt >= 80px)."""
    fa = [x for x in a["faces"] if x.get("id") and x["px"] >= 80]
    fb = [x for x in b["faces"] if x.get("id") and x["px"] >= 80]
    if not fa or not fb:
        return None
    big = max(x["px"] for x in fa)
    return min(max(float(S._idv(x["id"]) @ S._idv(y["id"])) for y in fb)
               for x in fa if x["px"] >= 0.6 * big)


def _subj(a: dict, b: dict):
    sa, sb = S._subjects(a), S._subjects(b)
    if not sa or len(sa) != len(sb) or len(sa) > 4:
        return None
    used, idmin, wrist = set(), 1.0, 0.0
    for fa in sa:
        va = S._idv(fa["id"])
        c, k = max(((float(va @ S._idv(fb["id"])), j) for j, fb in enumerate(sb) if j not in used),
                   default=(-1.0, None))
        if k is None:
            return None
        used.add(k)
        idmin = min(idmin, c)
        A, B = S._pose_at(a, fa), S._pose_at(b, sb[k])
        if A is None or B is None or min(A[1, 2], A[2, 2], B[1, 2], B[2, 2]) < 0.7:
            continue
        ca, cb = A[[1, 2], :2].mean(0), B[[1, 2], :2].mean(0)
        size = max(np.linalg.norm(A[1, :2] - A[2, :2]), np.linalg.norm(B[1, :2] - B[2, :2]))
        if size < 0.04:
            continue
        for kk in (5, 6):
            if A[kk, 2] > 0.8 and B[kk, 2] > 0.8:
                wrist = max(wrist, float(np.linalg.norm((A[kk, :2] - ca) - (B[kk, :2] - cb)) / size))
    return idmin, wrist


def pair_features(a: dict, b: dict, sim: float | None = None) -> list[float]:
    if sim is None:
        sim = float(np.dot(S._emb(a), S._emb(b)))
    idcs = [x for x in (S.identity_changed(a, b), S.identity_changed(b, a)) if x is not None]
    reg = 0.0
    for x, y in ((a, b), (b, a)):
        rmax, rmed = S.region_change(x, y)
        if rmax / rmed > S.REGION_RATIO:
            reg = max(reg, rmax)
    h1, h2 = _hands(a, b), _hands(b, a)
    i1, i2 = _id_all(a, b), _id_all(b, a)
    s1, s2 = _subj(a, b), _subj(b, a)
    pa = max([x["px"] for x in a["faces"]], default=1)
    pb = max([x["px"] for x in b["faces"]], default=1)
    return [
        sim,
        min(max(S.pose_change(a, b), S.pose_change(b, a)), 3),
        min(max(h1[0], h2[0]), 3), min(max(h1[1], h2[1]), 3), min(max(h1[2], h2[2]), 3),
        1.0 if i1 is None or i2 is None else min(i1, i2),
        min(idcs) if idcs else 1.0,
        float(S.people_changed(a, b)),
        reg,
        float(abs(np.log(max(pa, 1) / max(pb, 1)))),
        float((a["aspect"] > 1.05) != (b["aspect"] > 1.05)),
        float(s1 is not None and s2 is not None),
        min(s1[0], s2[0]) if s1 and s2 else 0.0,
        min(max(s1[1], s2[1]), 3) if s1 and s2 else 0.0,
        min(max(len(a["faces"]), len(b["faces"])), 10) / 10,
        *geo_features(a, b),
        *np.maximum(_fine(a, b), _fine(b, a)).tolist(),
    ]


@lru_cache(maxsize=1)
def load() -> dict | None:
    try:
        m = json.loads(MODEL_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if m.get("features") != FEATURES:
        return None
    return m


def _tree_score(m: dict, x: np.ndarray) -> float:
    z = m["baseline"]
    for t in m["trees"]:
        i = 0
        while not t["leaf"][i]:
            i = t["left"][i] if x[t["feat"][i]] <= t["thr"][i] else t["right"][i]
        z += t["value"][i]
    return z


def prob_same(a: dict, b: dict, sim: float | None = None) -> float | None:
    m = load()
    if m is None:
        return None
    x = np.asarray(pair_features(a, b, sim))
    if m.get("kind") == "gbt":
        z = _tree_score(m, x)
    else:
        z = float(x @ np.asarray(m["coef"]) + m["intercept"])
    return 1.0 / (1.0 + np.exp(-z))
