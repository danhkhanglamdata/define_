"""Tầng 2 — tiêu chí tuyệt đối của một ảnh (SPEC §5.2, §5.3).

criteria(item, subj, pf, params) -> {"kind": "người|nhóm|thân|cảnh", <mã>: float|None, ...}

- Chỉ dùng đặc trưng của CHÍNH ảnh đó (không phụ thuộc album): cache được theo id nội dung.
- `None` = không đo được: bỏ khỏi tổng, không coi là 0 hay 1.
- `sharp_abs`, `aes`, `junk` (cần phân vị album) và mọi đại lượng theo ngữ cảnh (drop, expo,
  people_cov, người lạ tương đối) được tính ở score.evaluate.

Các khoá phụ (không phải mã §5.3, dùng cho evaluate/flags):
    sharp_face   nét mặt chính (0,5·face_sharp + 0,5·eye_sharp, mặt ≥ FACE_SFACE_PX và analyzed) | None
    sharp_body   nét vùng thân (person_feats.body_sharp; chỉ ảnh `thân`) | None
    sharp_global độ nét toàn ảnh (`sharpness` tầng 1)
    sharp_note   1.0 nếu ảnh `thân` không có person_feats -> nét lấy theo toàn ảnh (dự phòng)
    subj_sharp   `subject_sharpness` (chỉ cho sharp_abs và luật mờ tuyệt đối, không để so mờ)
    bright, expo_abs, clip_hi   phơi sáng thô
    conf         độ tin biểu cảm theo cỡ mặt chính lớn nhất
    n_main       số người chính; has_face, has_body: 1.0/0.0
    uniform      độ đồng nhất kết cấu (trung bình cosine 16 ô lưới token) | None
"""
from __future__ import annotations

import math

import numpy as np

KINDS = ("người", "nhóm", "thân", "cảnh")

# chỉ số điểm Pose (tầng 1): 0 mũi, 1/2 vai, 3/4 khuỷu, 5/6 cổ tay, 7/8 hông, ...
_SHOULDERS = (1, 2)
_WRISTS = (5, 6)


def _p(params, k, d):
    return params.get(k, d) if params else d


def _clip(x, lo=0.0, hi=1.0):
    return float(min(hi, max(lo, x)))


def conf_px(px, params=None) -> float:
    lo, hi = _p(params, "CONF_PX", (40, 120))
    return _clip((float(px) - lo) / max(hi - lo, 1e-9))


def _wmean(vals, ws):
    vals = np.asarray(vals, float)
    ws = np.asarray(ws, float)
    if len(vals) == 0:
        return None
    if ws.sum() <= 1e-9:
        return float(vals.mean())
    return float((vals * ws).sum() / ws.sum())


def _touches(box, m=0.02) -> bool:
    return box[0] < m or box[1] < m or box[2] > 1 - m or box[3] > 1 - m


def _touches_lr(box, m=0.02) -> bool:
    return box[0] < m or box[2] > 1 - m


def _kind(subj, params) -> str:
    people = subj.get("people") or []
    if not people:
        return "cảnh"
    if subj.get("body_only") or not subj.get("faces"):
        return "thân"
    fmin = _p(params, "FACE_MIN_PX", 40)
    n_main = sum(1 for f in subj["faces"] if f.get("px", 0) >= fmin)
    return "nhóm" if n_main >= 3 else "người"


def _uniform(item) -> float | None:
    C = item.get("cell")
    if C is None:
        return None
    M = np.asarray(C, float) @ np.asarray(C, float).T
    n = M.shape[0]
    return float((M.sum() - np.trace(M)) / (n * (n - 1)))


def criteria(item: dict, subj: dict, pf: dict | None, params: dict | None) -> dict:
    f = item["feat"]
    kind = _kind(subj, params)
    fmin = _p(params, "FACE_MIN_PX", 40)
    fsf = _p(params, "FACE_SFACE_PX", 100)
    W, H = float(f.get("width") or 1), float(f.get("height") or 1)
    long_side = max(W, H)

    people = subj.get("people") or []
    mfaces = [q["face"] for q in people if q.get("face") is not None]
    an = [fc for fc in mfaces if fc.get("analyzed")]
    pxmax = max((fc["px"] for fc in mfaces), default=0)
    conf = conf_px(pxmax, params) if mfaces else 0.0
    hmax = max((q.get("height") or 0.0 for q in people), default=0.0)

    c: dict = {"kind": kind}

    # --- cut (§5.3): mặt chính chạm mép -> 1; thân to (≥ 60% người cao nhất) chạm mép trái/phải -> 0,5
    cut = 0.0
    if kind != "cảnh":
        if any(_touches(fc["box"]) for fc in mfaces):
            cut = 1.0
        else:
            for q in people:
                pose = q.get("pose")
                if pose and hmax > 0 and q["height"] >= 0.6 * hmax and _touches_lr(pose["box"]):
                    cut = 0.5
                    break
    c["cut"] = cut

    # --- size: log, bão hoà. Hệ số cắt khung áp ở công thức §5.5 (một lần, không nhân hai lần)
    if kind == "cảnh":
        c["size"] = 0.0
    else:
        scale = max(6.0 * pxmax / long_side, hmax)
        if scale <= 0:
            c["size"] = None
        else:
            c["size"] = _clip((math.log(scale) - math.log(0.08)) / (math.log(0.75) - math.log(0.08)))

    # --- intruder tuyệt đối: mặt to nhất sát mép trong khi có mặt gần giữa ≥ 50% cỡ nó.
    # Dùng đúng `edge_people` của main_subjects (§5.1: một định nghĩa "sát mép" dùng chung).
    intr = 0.0
    intr_ratio = None
    edge = [q for q in (subj.get("edge_people") or []) if q.get("face") is not None]
    if kind != "cảnh" and edge and mfaces:
        epx = max(q["face"]["px"] for q in edge)
        if pxmax >= 0.5 * epx:
            intr_ratio = float(epx) / float(pxmax)
            intr = 1.0
            if _p(params, "INTRUDER_MODE", "binary") == "graded":
                # (đề xuất, xem proposals.md) theo mức "ở trước" mặt chính: 1 khi mặt chính chỉ còn
                # MAIN_FACE_RATIO_KEEP cỡ mặt người lạ, 0 khi bằng cỡ (cùng tầm xa)
                fg = 1.0 / _p(params, "MAIN_FACE_RATIO_KEEP", 0.6)
                intr = _clip((intr_ratio - 1.0) / (fg - 1.0))
    c["intruder"] = intr
    c["intruder_ratio"] = intr_ratio

    # --- mắt, nhìn, cười (chỉ mặt chính analyzed; trọng số conf(px))
    if an:
        ws = [conf_px(fc["px"], params) for fc in an]
        ev = [_clip((float(fc.get("eyes_open") or 0.0) - 0.2) / 0.55) for fc in an]
        lv = [1.0 - _clip((abs(float(fc.get("yaw") or 0.0)) - 15.0) / 40.0) for fc in an]
        sv = [_clip(float(fc.get("smile") or 0.0) / 0.6) * conf_px(fc["px"], params) for fc in an]
        c["eyes"] = _wmean(ev, ws)
        c["eyes_min"] = float(min(ev))
        c["look"] = _wmean(lv, ws)
        c["smile"] = _wmean(sv, ws)
    else:
        c["eyes"] = c["eyes_min"] = c["look"] = None
        c["smile"] = 0.0 if kind == "cảnh" else None

    # --- occluded: tỉ lệ mặt chính không đọc được; cổ tay trong hộp mặt -> 0,7
    if mfaces:
        occ = sum(1 for fc in mfaces if not fc.get("analyzed")) / len(mfaces)
        for pose in f.get("poses", []):
            pts = pose.get("points") or []
            for wi in _WRISTS:
                if wi < len(pts) and pts[wi][2] > 0.5:
                    x, y = pts[wi][0], pts[wi][1]
                    if any(fc["box"][0] <= x <= fc["box"][2] and fc["box"][1] <= y <= fc["box"][3]
                           for fc in mfaces):
                        occ = max(occ, 0.7)
        c["occluded"] = float(occ)
    else:
        c["occluded"] = None

    # --- face_ok (cổng)
    if not mfaces:
        c["face_ok"] = None
    elif not an:
        c["face_ok"] = 0.45
    else:
        c["face_ok"] = float((0.50 * c["eyes_min"] + 0.20 * c["eyes"] + 0.30 * c["look"])
                             * (1.0 - 0.6 * c["occluded"]))

    # --- gesture: cổ tay cao hơn vai ≥ 1% khung (người chính)
    if kind == "cảnh":
        c["gesture"] = 0.0
    else:
        poses = [q["pose"] for q in people if q.get("pose")]
        if not poses:
            c["gesture"] = None
        else:
            g = 0.0
            for pose in poses:
                pts = pose.get("points") or []
                if len(pts) <= max(_WRISTS):
                    continue
                sh = [pts[i][1] for i in _SHOULDERS if pts[i][2] > 0.5]
                if not sh:
                    continue
                ys = min(sh)
                for wi in _WRISTS:
                    if pts[wi][2] > 0.5 and pts[wi][1] < ys - 0.01:
                        g = 1.0
            c["gesture"] = g

    # --- group_ok (≥ 3 mặt chính)
    if kind == "nhóm":
        ws, ok = [], []
        for fc in mfaces:
            ws.append(conf_px(fc["px"], params))
            ok.append(1.0 if (fc.get("analyzed") and float(fc.get("eyes_open") or 0) >= 0.4
                              and abs(float(fc.get("yaw") or 0)) < 40) else 0.0)
        c["group_ok"] = _wmean(ok, ws)
    else:
        c["group_ok"] = None

    # --- nét (§5.3): mặt ≥ 100 px analyzed; ảnh thân: vùng thân; còn lại toàn ảnh
    big_an = [fc for fc in an if fc["px"] >= fsf and fc.get("face_sharp") is not None
              and fc.get("eye_sharp") is not None]
    c["sharp_face"] = (float(np.mean([0.5 * fc["face_sharp"] + 0.5 * fc["eye_sharp"] for fc in big_an]))
                       if big_an else None)
    c["sharp_global"] = float(f.get("sharpness") or 0.0)
    c["sharp_body"] = None
    c["sharp_note"] = 0.0
    if kind == "thân":
        bs = (pf or {}).get("body_sharp")
        if bs is not None:
            c["sharp_body"] = float(bs)
        else:
            c["sharp_note"] = 1.0   # thiếu person_feats: dùng nét toàn ảnh (dự phòng)
    if c["sharp_face"] is not None:
        c["sharp"] = c["sharp_face"]
    elif c["sharp_body"] is not None:
        c["sharp"] = c["sharp_body"]
    else:
        c["sharp"] = c["sharp_global"]
    c["subj_sharp"] = float(f.get("subject_sharpness") or 0.0)

    # --- phơi sáng thô (expo theo ngữ cảnh tính ở evaluate)
    c["bright"] = float(f.get("brightness") or 0.0)
    c["expo_abs"] = float(f.get("exposure_abs") if f.get("exposure_abs") is not None else 1.0)
    c["clip_hi"] = float(f.get("clip_hi") or 0.0)

    c["conf"] = conf
    c["n_main"] = float(len(people))
    c["has_face"] = 1.0 if any(fc.get("px", 0) >= fmin for fc in f.get("faces", [])) else 0.0
    c["has_body"] = 1.0 if f.get("poses") else 0.0
    c["face_readable"] = 1.0 if an else 0.0
    c["uniform"] = _uniform(item)
    return c
