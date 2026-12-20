"""Tầng 2 — điểm đẹp theo hai ngữ cảnh (SPEC §5.4–5.7).

evaluate(items, subj, pfeat, S, phase, params) -> E
E = {id: {"kind", "q", "q01", "q_sub", "parts", "parts_sub", "crit", "rank_in_subgroup", "r_sub",
          "drop", "faults", "reject", "tier", "close"}}

- `q`   : ngữ cảnh album (sharp_abs, sáng so pha), sau hiệu chỉnh pha, sau phạt lỗi (FAULT_PENALTY).
- `q01` : tuyến tính bền theo p5/p95 của q trong album (§5.6).
- `q_sub`: ngữ cảnh nhóm nhỏ (nét tương đối cùng thang, sáng so trung vị nhóm, người lạ tương đối khi
           nhóm ≥ 3, people_cov). Xếp hạng trong nhóm: (có_lỗi, −q_sub, phash, id).
Bất biến thứ tự: mọi thống kê là trung vị/phân vị/hạng trung bình; láng giềng phá hoà bằng tie_key.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .criteria import criteria
from .flags import flags as _flags, tier as _tier
from .ids import rank01, tie_key
from .items import _unpack
from .subjects import main_subjects

_AES_W = None
SFACE_SAME_DEFAULT = 0.363   # ngưỡng cosine SFace "cùng người" (OpenCV)
UNIFORM_CELL_DEFAULT = 0.70  # trung bình cosine 16 ô lưới: kết cấu đồng nhất


def _p(params, k, d):
    return params.get(k, d) if params else d


def _aes_w():
    global _AES_W
    if _AES_W is None:
        f = Path(__file__).resolve().parents[2] / "data" / "aesthetic_dino.npy"
        _AES_W = np.load(f).astype(np.float32) if f.exists() else False
    return _AES_W


def _sface(fc):
    if not fc.get("id"):
        return None
    v = _unpack(fc["id"], np.float16).astype(np.float32)
    n = np.linalg.norm(v)
    return v / n if n > 0 else None


# ------------------------------------------------------------------ các thành phần của q (§5.5)
def _terms(c: dict, ctx: dict, W: dict, context: str) -> dict:
    kind = c["kind"]
    out = {}
    fo = c.get("face_ok")
    if fo is None:
        fo = 0.45   # có mặt mà không đọc được (đã 0,45 trong criteria) hoặc ảnh thân: không thấy mặt
    cut = c.get("cut") or 0.0
    if c.get("size") is not None:
        out["size"] = W["size"] * c["size"] * (0.35 + 0.65 * fo) * (1 - 0.5 * cut)
    if kind in ("người", "nhóm") and c.get("face_ok") is not None:
        out["face"] = W["face"] * (c["face_ok"] - 0.6) * max(c.get("conf", 0.0), 0.3)
    if kind in ("người", "nhóm") and c.get("smile") is not None:
        out["expr"] = W["expr"] * c["smile"]          # smile đã nhân conf(px) trong criteria
    if c.get("gesture") is not None and kind != "cảnh":
        out["gest"] = W["gest"] * c["gesture"]
    if kind == "nhóm" and c.get("group_ok") is not None:
        out["group"] = W["group"] * (c["group_ok"] - 0.7)
    if context == "subgroup" and ctx.get("people_cov") is not None:
        out["pcov"] = W["pcov"] * (ctx["people_cov"] - 1.0)
    sa = ctx.get("sharp_abs")
    if context == "subgroup":
        st = 0.0
        if ctx.get("drop") is not None:
            st += -0.6 * min(ctx["drop"], 2.0)
        if sa is not None:
            st += 0.3 * (sa - 0.5)
        out["sharp"] = W["sharp"] * st
        out["expo"] = W["expo"] * (-2.0 * abs(c["bright"] - ctx["br_sub"]))
    else:
        if sa is not None:
            out["sharp"] = W["sharp"] * (sa - 0.5)
        out["expo"] = W["expo"] * (1.5 * (c["expo_abs"] - 1.0)
                                   - 2.0 * max(0.0, abs(c["bright"] - ctx["br_ref"]) - 0.08))
    if ctx.get("aes") is not None:
        wa = W["aes"] + (0.8 if kind == "cảnh" else 0.0)
        out["aes"] = wa * (ctx["aes"] - 0.5)
    if kind != "cảnh":
        out["cut"] = W["cut"] * cut
        intr = c.get("intruder") or 0.0
        if context == "subgroup":
            intr = max(intr, ctx.get("intr_rel", 0.0))
        out["intr"] = W["intr"] * intr
        if c.get("occluded") is not None:
            out["occl"] = W["occl"] * c["occluded"]
    out["kind"] = W.get("kind_" + kind, 0.0)
    return out


# ------------------------------------------------------------------ ngữ cảnh nhóm nhỏ
def _drops(mem: list[str], crit: dict, params) -> dict:
    """drop = chênh nét so với ảnh nét nhất nhóm trên CÙNG thang / SH_SCALE (§5.4)."""
    sh = _p(params, "SH_SCALE", {"face": 0.8, "global": 1.3})
    out = {}
    if len(mem) < 2:
        return {m: None for m in mem}
    faces = [m for m in mem if crit[m]["sharp_face"] is not None]
    bodies = [m for m in mem if crit[m]["sharp_body"] is not None]
    gmax = max(crit[m]["sharp_global"] for m in mem)
    fmax = max((crit[m]["sharp_face"] for m in faces), default=None)
    bmax = max((crit[m]["sharp_body"] for m in bodies), default=None)
    for m in mem:
        c = crit[m]
        if c["sharp_face"] is not None and len(faces) >= 2:
            out[m] = (fmax - c["sharp_face"]) / sh.get("face", 0.8)
        elif c["sharp_body"] is not None and len(bodies) >= 2:
            out[m] = (bmax - c["sharp_body"]) / sh.get("body", sh.get("global", 1.3))
        else:
            out[m] = (gmax - c["sharp_global"]) / sh.get("global", 1.3)
    return out


def _intr_rel(mem: list[str], subj: dict, params) -> dict:
    """Người lạ tương đối (nhóm ≥ 3): mặt chính đủ to để nhận dạng (≥ FACE_SFACE_PX) mà gần như không
    xuất hiện ở các ảnh khác trong nhóm, trong khi ảnh có ít nhất một mặt chính khác xuất hiện thường."""
    out = {m: 0.0 for m in mem}
    if len(mem) < 3:
        return out
    fsf = _p(params, "FACE_SFACE_PX", 100)
    fmin = _p(params, "FACE_MIN_PX", 40)
    thr = _p(params, "SFACE_SAME", SFACE_SAME_DEFAULT)
    allv = {}
    for m in mem:
        vs = [_sface(fc) for fc in subj[m].get("_faces_all", []) if fc.get("px", 0) >= fmin]
        allv[m] = np.stack([v for v in vs if v is not None]) if any(v is not None for v in vs) else None
    for m in mem:
        mains = [fc for fc in subj[m].get("faces", []) if fc.get("px", 0) >= fsf]
        if len(mains) < 2:
            continue
        pxmax = max(fc["px"] for fc in mains)
        freq = []
        for fc in mains:
            v = _sface(fc)
            if v is None:
                freq.append(None)
                continue
            hit = sum(1 for o in mem if o != m and allv[o] is not None and float((allv[o] @ v).max()) >= thr)
            freq.append(hit / (len(mem) - 1))
        known = [f for f in freq if f is not None]
        if not known or max(known) < 0.5:
            continue
        for fc, fr in zip(mains, freq):
            if fr is not None and fr < 1 / 3 and fc["px"] >= 0.5 * pxmax:
                out[m] = 1.0
    return out


def _people_cov(mem: list[str], S: dict, crit: dict) -> dict:
    if len(mem) < 2:
        return {m: 1.0 for m in mem}
    per = {m: set((S.get("item", {}).get(m) or {}).get("persons") or []) for m in mem}
    cnt: dict = {}
    for m in mem:
        for p in per[m]:
            cnt[p] = cnt.get(p, 0) + 1
    core = {p for p, k in cnt.items() if k >= len(mem) / 2} or set(cnt)
    if core:
        return {m: len(per[m] & core) / len(core) for m in mem}
    nmax = max(crit[m]["n_main"] for m in mem)
    if nmax <= 0:
        return {m: None for m in mem}
    return {m: min(1.0, crit[m]["n_main"] / nmax) for m in mem}


# ------------------------------------------------------------------ chính
def evaluate(items: list[dict], subj: dict | None, pfeat: dict | None, S: dict, phase: dict | None,
             params: dict) -> dict:
    items = sorted(items, key=lambda it: it["id"])
    ids = [it["id"] for it in items]
    byid = {it["id"]: it for it in items}
    pfeat = pfeat or {}
    phase = phase or {}
    W = params["W"]
    subj = dict(subj or {})
    for it in items:
        if it["id"] not in subj:
            subj[it["id"]] = main_subjects(it["feat"], params)
    # bản sao nhẹ kèm toàn bộ mặt (cho người lạ tương đối)
    sj = {i: dict(subj[i], _faces_all=byid[i]["feat"].get("faces", [])) for i in ids}

    crit = {i: criteria(byid[i], subj[i], pfeat.get(i), params) for i in ids}

    # --- phân vị album
    sharp_abs = dict(zip(ids, rank01([crit[i]["subj_sharp"] for i in ids]).tolist()))
    w = _aes_w()
    with_emb = [i for i in ids if byid[i].get("emb") is not None]
    aes = {i: None for i in ids}
    if w is not False and with_emb:
        raw = [float(np.asarray(byid[i]["emb"], np.float32) @ w) for i in with_emb]
        aes.update(zip(with_emb, rank01(raw).tolist()))

    # --- tập tham chiếu pha (§5.4): pha ≥ PHASE_MIN -> cả pha; ngược lại 12 láng giềng CLS
    pmin = _p(params, "PHASE_MIN", 8)
    knb = _p(params, "PHASE_NEIGHBORS", 12)
    by_phase: dict = {}
    for i in ids:
        by_phase.setdefault(phase.get(i), []).append(i)
    ref = {}
    need_nb = [i for i in ids if phase.get(i) is None or len(by_phase[phase.get(i)]) < pmin]
    if need_nb:
        Em = np.stack([np.asarray(byid[i]["emb"], np.float32) if byid[i].get("emb") is not None
                       else np.zeros(384, np.float32) for i in ids])
        tk = [tie_key(byid[i]) for i in ids]
        pos = {i: k for k, i in enumerate(ids)}
        for i in need_nb:
            sims = Em @ Em[pos[i]]
            order = sorted((j for j in range(len(ids)) if ids[j] != i),
                           key=lambda j: (-round(float(sims[j]), 6), tk[j]))
            ref[i] = [ids[j] for j in order[:knb]] or [i]
    for i in ids:
        if i not in ref:
            ref[i] = by_phase[phase.get(i)]

    # --- nhóm nhỏ
    sitem = S.get("item", {}) if S else {}
    subs: dict = {}
    for i in ids:
        g = (sitem.get(i) or {}).get("subgroup") or ("_solo." + i)
        subs.setdefault(g, []).append(i)
    gid_of = {i: g for g, mem in subs.items() for i in mem}
    series_n: dict = {}
    for i in ids:
        s = (sitem.get(i) or {}).get("series") or ("_solo." + i)
        series_n.setdefault(s, []).append(i)
    ser_of = {i: s for s, mem in series_n.items() for i in mem}

    drop, intr_rel, pcov, br_sub = {}, {}, {}, {}
    for g, mem in subs.items():
        drop.update(_drops(mem, crit, params))
        intr_rel.update(_intr_rel(mem, sj, params))
        pcov.update(_people_cov(mem, S or {}, crit))
        med = float(np.median([crit[m]["bright"] for m in mem]))
        for m in mem:
            br_sub[m] = med

    # --- junk (§5.3) cần aes album
    p15_a = 0.15
    uthr = _p(params, "UNIFORM_CELL", UNIFORM_CELL_DEFAULT)
    junk = {}
    for i in ids:
        c = crit[i]
        a = aes[i]
        r = None
        if c["kind"] == "cảnh" and a is not None and a < p15_a:
            r = "ảnh trống, không có người"
        elif not c["has_face"] and not c["has_body"] and c["uniform"] is not None and c["uniform"] >= uthr:
            r = "chụp nhầm (không người, nền đồng nhất)"
        elif (c["kind"] != "cảnh" and not c["face_readable"] and (c["cut"] or 0) > 0
              and (c["size"] or 0) >= 0.5 and a is not None and a < 0.5):
            r = "người bị cắt khung, không thấy rõ mặt"
        junk[i] = r

    # --- q album thô
    br_ref = {i: float(np.median([crit[j]["bright"] for j in ref[i]])) for i in ids}
    parts, parts_sub, q_raw, q_sub = {}, {}, {}, {}
    for i in ids:
        ctx = {"sharp_abs": sharp_abs[i], "aes": aes[i], "br_ref": br_ref[i]}
        parts[i] = _terms(crit[i], ctx, W, "album")
        q_raw[i] = float(sum(parts[i][k] for k in sorted(parts[i])))
        ctxs = {"sharp_abs": sharp_abs[i], "aes": aes[i], "br_sub": br_sub[i], "drop": drop[i],
                "intr_rel": intr_rel[i], "people_cov": pcov[i]}
        parts_sub[i] = _terms(crit[i], ctxs, W, "subgroup")
        q_sub[i] = float(sum(parts_sub[i][k] for k in sorted(parts_sub[i])))

    # --- flags
    fl = {}
    for i in ids:
        sole = (len(series_n[ser_of[i]]) == 1 and
                (bool(subj[i].get("people")) or bool(((S or {}).get("series", {}).get(ser_of[i]) or {})
                                                     .get("persons"))))
        ctx = {"sub_n": len(subs[gid_of[i]]), "drop": drop[i], "intr_rel": intr_rel[i],
               "dev_phase": abs(crit[i]["bright"] - br_ref[i]), "junk": junk[i],
               "sole_person_series": sole}
        fl[i] = _flags(crit[i], ctx, params)

    # --- hiệu chỉnh pha + phạt lỗi
    coef = _p(params, "PHASE_COEF", 0.6)
    pen = _p(params, "FAULT_PENALTY", 2.0)
    med_all = float(np.median([q_raw[i] for i in ids]))
    q = {}
    for i in ids:
        adj = -coef * (float(np.median([q_raw[j] for j in ref[i]])) - med_all)
        parts[i]["phase"] = adj
        # R3 (ngoại lệ ảnh duy nhất của chuỗi có người): không phạt cứng, Top-N phạt mềm PEN_R3
        bad = bool(fl[i]["faults"] or fl[i]["reject"]) and not fl[i]["exception"]
        parts[i]["fault"] = -pen if bad else 0.0
        q[i] = q_raw[i] + adj + parts[i]["fault"]
    qa = np.array([q[i] for i in ids])
    p5, p95 = (float(np.percentile(qa, 5)), float(np.percentile(qa, 95))) if len(ids) else (0.0, 1.0)
    span = max(p95 - p5, 1e-9)
    q01 = {i: float(np.clip((q[i] - p5) / span, 0.0, 1.0)) for i in ids}

    # --- xếp hạng trong nhóm nhỏ, tier, close
    E = {}
    cm = _p(params, "CLOSE_MARGIN", 0.05)
    for g, mem in subs.items():
        bad = {m: bool(fl[m]["faults"] or fl[m]["reject"]) for m in mem}
        order = sorted(mem, key=lambda m: (bad[m], -q_sub[m]) + tie_key(byid[m]))
        has_clean = not all(bad.values())
        n = len(order)
        win = order[0]
        for r, m in enumerate(order):
            close = False
            if n >= 2 and not bad[m]:
                if m == win:
                    close = any(not bad[o] and abs(q_sub[win] - q_sub[o]) / span < cm for o in order[1:])
                else:
                    close = not bad[win] and abs(q_sub[win] - q_sub[m]) / span < cm
            E[m] = {"kind": crit[m]["kind"], "q": q[m], "q01": q01[m], "q_sub": q_sub[m],
                    "parts": parts[m], "parts_sub": parts_sub[m], "crit": crit[m],
                    "rank_in_subgroup": r, "r_sub": (-r / (n - 1)) if n > 1 else 0.0,
                    "drop": drop[m], "faults": list(fl[m]["faults"]), "reject": fl[m]["reject"],
                    "tier": _tier(fl[m], has_clean), "close": close}
            if fl[m]["exception"]:
                E[m]["note"] = "ảnh duy nhất của chuỗi có người: giữ lại dù có lỗi"
    return {i: E[i] for i in ids}
