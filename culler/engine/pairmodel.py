"""Mô hình "2 ảnh có cùng cảnh không" học từ các cặp ảnh đã được duyệt bằng mắt.

Định nghĩa của user: CÙNG người chính, CÙNG chỗ, CÙNG tư thế -> chỉ giữ 1 ảnh. Bỏ qua: máy xê dịch,
người bước lệch trong khung, vật cầm tay đổi (khay lễ), người phía sau, nét mặt (chớp/cười).
Khác: người chính khác / thêm bớt, đổi cử chỉ (thả tim, che miệng, giơ ngón cái, cúi lạy...),
đổi chỗ/phông, ngang <-> dọc, cảnh rộng <-> cận.

Mọi số đo đều ĐỐI XỨNG (xét cả 2 chiều) và chỉ dựa vào nội dung ảnh.
Trọng số: culler/data/pair_model.json (huấn luyện bằng tools/train_pairs.py).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import similarity as S

MODEL_FILE = Path(__file__).resolve().parents[1] / "data" / "pair_model.json"
FEATURES = ["sim", "pose", "hdy", "hface", "helb", "idall", "idc", "people", "region", "logscale",
            "aspect", "subj", "subj_id", "subj_wr", "nf"]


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


def prob_same(a: dict, b: dict, sim: float | None = None) -> float | None:
    m = load()
    if m is None:
        return None
    x = np.asarray(pair_features(a, b, sim))
    z = float(x @ np.asarray(m["coef"]) + m["intercept"])
    return 1.0 / (1.0 + np.exp(-z))
