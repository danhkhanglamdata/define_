"""Tầng 2 — luật chặn `flags()` (SPEC §5.7): một hàm, hai cấp (fault / reject) + ngoại lệ.

flags(c, ctx, params) -> {"faults": [str], "reject": str|None, "exception": bool}
    c   : tiêu chí của ảnh (criteria + phần album: aes, junk...)
    ctx : {"sub_n": cỡ nhóm nhỏ, "drop": float|None, "intr_rel": 0/1, "dev_phase": |sáng − trung vị pha|,
           "junk": str|None (lý do), "sole_person_series": ảnh duy nhất của chuỗi có người chính}
tier(flag, sub_has_clean) -> None|"R1"|"R2"|"R3"   (cấp xếp hạng Top-N, cần biết cả nhóm nhỏ)

Lý do bằng tiếng Việt (hiện cho người dùng).
"""
from __future__ import annotations

F_BLUR_ABS = "mờ (chủ thể không đủ nét)"
F_BLUR_REL = "mờ hơn hẳn ảnh cùng nhóm"
F_EXPO = "phơi sáng hỏng"
F_INTR = "người lạ chen tiền cảnh"
R_FAULT_EMPTY = "lỗi nặng và không có người"
EXC_NOTE = "ảnh duy nhất của chuỗi có người: giữ lại dù có lỗi"


def _p(params, k, d):
    return params.get(k, d) if params else d


def flags(c: dict, ctx: dict, params: dict | None) -> dict:
    faults: list[str] = []
    if c.get("subj_sharp") is not None and c["subj_sharp"] < _p(params, "SINGLE_BLUR", 4.5):
        faults.append(F_BLUR_ABS)
    drop = ctx.get("drop")
    if ctx.get("sub_n", 1) >= 2 and drop is not None and drop >= _p(params, "DROP_BLOCK", 1.0):
        faults.append(F_BLUR_REL)
    if c.get("expo_abs", 1.0) < _p(params, "EXPO_BAD", 0.35) and (
            (ctx.get("dev_phase") or 0.0) > 0.10 or c.get("clip_hi", 0.0) > 0.05):
        faults.append(F_EXPO)
    # người lạ chen TIỀN CẢNH (fault) khác với người lạ sát mép (chỉ trừ điểm `intr`): mặt người lạ lớn tới
    # mức mặt chính không còn đạt tỉ lệ "giữ" so với nó (px_chính < MAIN_FACE_RATIO_KEEP · px_lạ).
    fg = 1.0 / _p(params, "MAIN_FACE_RATIO_KEEP", 0.6)
    if ((c.get("intruder") or 0.0) > 0 and (c.get("intruder_ratio") or 0.0) >= fg) or (
            ctx.get("sub_n", 1) >= 3 and ctx.get("intr_rel")):
        faults.append(F_INTR)

    reject = ctx.get("junk")
    if reject is None and faults and not c.get("has_face") and not c.get("has_body"):
        reject = R_FAULT_EMPTY

    exception = False
    if (faults or reject) and ctx.get("sole_person_series"):
        # ngoại lệ §5.7: hạ xuống fault, gắn cờ
        exception = True
        if reject is not None:
            if reject not in faults:
                faults.append(reject)
            reject = None
    return {"faults": faults, "reject": reject, "exception": exception}


def tier(flag: dict, sub_has_clean: bool) -> str | None:
    if flag["exception"]:
        return "R3"
    if flag["reject"] is not None:
        return "R2"
    if flag["faults"] and sub_has_clean:
        return "R1"
    return None
