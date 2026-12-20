"""Tầng 2 — Lọc mạnh hơn (SPEC §6): ba mức Gọn / Mạnh / Rất mạnh.

Mỗi chuỗi: rank_album(scope=chuỗi, budget=b, đơn vị: nhóm nhỏ, người chính, hướng ảnh, điểm q01).
An toàn trước: ảnh chỉ tự bị bỏ khi p_same với ảnh thay thế ≥ AUTODROP_P[mức]; dưới ngưỡng thì
GIỮ và đưa cặp vào hàng đợi "Cần bạn xem". Ảnh chọn tay tầng 1 không bao giờ tự bị bỏ.
"""
from __future__ import annotations

import math

import numpy as np

from .select import Ctx, UNITS_FILTER, pair_p, rank_album

try:  # kỹ sư ma trận viết explain.py; dự phòng nếu chưa có
    from .explain import explain as _explain
except Exception:  # pragma: no cover - phụ thuộc module song song
    _explain = None

LEVEL_NAMES = {1: "Gọn", 2: "Mạnh", 3: "Rất mạnh"}
LEVEL_DESC = {1: "Mỗi nhóm nhỏ giữ 1 ảnh", 2: "Mỗi chuỗi giữ vài ảnh tiêu biểu",
              3: "Mỗi chuỗi chỉ giữ 1 ảnh, có thể bỏ sót người"}

PART_LABELS = {"size": "chủ thể to hơn", "face": "mặt rõ hơn", "expr": "biểu cảm đẹp hơn",
               "gest": "động tác đẹp hơn", "group": "đủ người hơn", "pcov": "thấy người rõ hơn",
               "sharp": "nét hơn", "expo": "sáng đẹp hơn", "aes": "bố cục đẹp hơn",
               "cut": "ít bị cắt hơn", "intr": "ít người lạ chen hơn", "occl": "ít bị che hơn"}


def _fallback_explain(E, winner, other, context="subgroup"):
    pw = (E.get(winner) or {}).get("parts_sub" if context == "subgroup" else "parts") or {}
    po = (E.get(other) or {}).get("parts_sub" if context == "subgroup" else "parts") or {}
    diff = sorted(((float(pw.get(k, 0.0)) - float(po.get(k, 0.0)), k) for k in set(pw) | set(po)),
                  key=lambda t: (-t[0], t[1]))
    labs = [PART_LABELS.get(k, k) for d, k in diff if d > 0.02][:3]
    return ("hơn: " + ", ".join(labs)) if labs else "điểm tổng cao hơn"


def explain(E, winner, other, context="subgroup"):
    if _explain is not None:
        try:
            return _explain(E, winner, other, context)
        except Exception:
            pass
    return _fallback_explain(E, winner, other, context)


def level_budget(params, level, k):
    rule = (params.get("LEVEL_BUDGET") or {}).get(str(level), {1: "k", 2: "ceil_sqrt_k", 3: 1}[level])
    if rule == "k":
        return k
    if rule == "ceil_sqrt_k":
        return int(math.ceil(math.sqrt(k)))
    return int(rule)


def _autodrop(params, level):
    d = params.get("AUTODROP_P") or {}
    return float(d.get(str(level), {1: 0.7, 2: 0.5, 3: 0.3}[level]))


def select_level(S, E, params, level, drop_rejects=False, overrides=None, *, ctx=None):
    """Chọn ảnh giữ cho một mức. Trả {"level", "keep", "decisions", "queue", "per_series", "stats",
    "reject_zone"} — khớp session["stage2"]["filter"] (§3.1)."""
    level = int(level)
    c = ctx if ctx is not None else Ctx(S, E, params)
    ov = overrides or {}
    force_keep = set(ov.get("keep") or ())
    force_drop = set(ov.get("drop") or ())
    answers = {}
    for a, b, ans in ov.get("pair_answers") or ():
        answers[(min(a, b), max(a, b))] = ans

    def p_same(a, b, same_sub):
        ans = answers.get((min(a, b), max(a, b)))
        if ans == "same":
            return 1.0
        if ans == "diff":
            return 0.0
        ps, pq = pair_p(S, a, b)
        return ps if same_sub else pq

    thr = _autodrop(params, level)
    q01_all = np.array(c.q01, dtype=float)
    floor_pct = float(np.percentile(q01_all, float(params.get("L2_FLOOR_PCT", 30)))) if c.n else 0.0
    margin = float(params.get("L2_FLOOR_MARGIN", 0.15))

    item = S.get("item") or {}
    keep, decisions, per_series, reject_zone = set(), {}, {}, []
    queue = {}
    ids_by_series = {}
    for i in c.ids:
        sid = (item.get(i) or {}).get("series")
        ids_by_series.setdefault(sid, []).append(i)

    def is_reject(i):
        e = E.get(i) or {}
        return bool(e.get("reject")) or e.get("tier") == "R2"

    for sid in sorted(ids_by_series, key=lambda s: (s is None, str(s))):
        members = ids_by_series[sid]
        rej = [i for i in members if is_reject(i)]
        normal = [i for i in members if not is_reject(i)]
        for i in rej:
            reject_zone.append(i)
            why = (E.get(i) or {}).get("reject") or "ảnh lỗi"
            if drop_rejects and not c.manual[c.ix[i]] and i not in force_keep:
                decisions[i] = {"keep": False, "replaced_by": None, "p_same": None,
                                "reason": f"Ảnh lỗi: {why} (đã bật “Bỏ luôn ảnh lỗi”)", "zone": "lỗi"}
            else:
                keep.add(i)
                decisions[i] = {"keep": True, "replaced_by": None, "p_same": None,
                                "reason": f"Khu “Ảnh lỗi”: {why}", "zone": "lỗi"}
        if not normal:
            continue
        subs = sorted({(item.get(i) or {}).get("subgroup") for i in normal}, key=str)
        k = len(subs)
        b = level_budget(params, level, k)
        manual = [i for i in normal if c.manual[c.ix[i]]]
        r = rank_album(normal, S, E, params, pins=manual, budget=b, units=UNITS_FILTER,
                       quality="q01", ctx=c)
        sel = list(r["order"])
        chosen = []
        for pos, i in enumerate(sel):
            if level == 2 and pos > 0 and not c.manual[c.ix[i]] and i not in force_keep:
                q = c.q01[c.ix[i]]
                if not (q >= floor_pct or q >= c.q01[c.ix[sel[0]]] - margin):
                    continue
            chosen.append(i)
        note = None
        if len(manual) > b:
            note = f"chuỗi này có {len(manual)} ảnh bạn đã chọn tay"
        per_series[sid] = {"subgroups": k, "budget": b, "picked": len(chosen), "manual": len(manual),
                           "note": note}
        chosen_set = set(chosen)
        for pos, i in enumerate(chosen):
            keep.add(i)
            decisions[i] = {"keep": True, "replaced_by": None, "p_same": None,
                            "reason": _keep_reason(r, i, pos), "zone": None}
        # ảnh không được chọn: tìm ảnh thay thế trong chuỗi. Mọi ảnh ĐÃ giữ (kể cả ảnh giữ vì chưa chắc)
        # đều làm được ảnh thay thế; xét theo q01 giảm dần (phá hoà theo id) để tất định và để mức
        # mạnh hơn không giữ nhiều hơn chỉ vì ít ảnh được chọn hơn.
        holders = list(chosen)
        rest = sorted((i for i in normal if i not in chosen_set),
                      key=lambda i: (-c.q01[c.ix[i]], c.ix[i]))
        for i in rest:
            gi = (item.get(i) or {}).get("subgroup")
            best = None
            for j in holders:
                same = (item.get(j) or {}).get("subgroup") == gi
                p = p_same(i, j, same)
                key = (-p, not same, -c.q01[c.ix[j]], c.ix[j])
                if best is None or key < best[0]:
                    best = (key, j, p, same)
            if c.manual[c.ix[i]] or i in force_keep:
                keep.add(i)
                holders.append(i)
                decisions[i] = {"keep": True, "replaced_by": None, "p_same": None,
                                "reason": "Ảnh bạn đã chọn tay ở tầng 1" if c.manual[c.ix[i]]
                                else "Bạn đã chọn giữ", "zone": None}
                continue
            if best is None:
                keep.add(i)
                holders.append(i)
                decisions[i] = {"keep": True, "replaced_by": None, "p_same": None,
                                "reason": "Không có ảnh thay thế trong chuỗi", "zone": None}
                continue
            _, j, p, same = best
            p = round(float(p), 4)
            if p >= thr or i in force_drop:
                ctxname = "subgroup" if same else "album"
                where = "cùng nhóm nhỏ" if same else "cùng chuỗi"
                decisions[i] = {"keep": False, "replaced_by": j, "p_same": p,
                                "reason": f"Đã có ảnh {where} đẹp hơn ({explain(E, j, i, ctxname)})",
                                "zone": None}
            else:
                keep.add(i)
                holders.append(i)
                decisions[i] = {"keep": True, "replaced_by": j, "p_same": p,
                                "reason": "Giữ lại vì chưa chắc cùng người/cùng lúc với ảnh thay thế",
                                "zone": None, "uncertain": True}
                key = (min(i, j), max(i, j))
                if key not in answers:
                    queue[key] = (i, j, p, True)
    # ghi đè cuối: keep/drop của người dùng
    for i in force_drop:
        if i in decisions and decisions[i]["keep"]:
            decisions[i] = dict(decisions[i], keep=False, reason="Bạn đã chọn bỏ")
            keep.discard(i)
    for i in force_keep:
        if i in decisions and not decisions[i]["keep"]:
            decisions[i] = dict(decisions[i], keep=True, reason="Bạn đã chọn giữ")
            keep.add(i)

    # hàng đợi: thêm cặp láng giềng gần nhất (khác chuỗi) có p trong dải mơ hồ
    lo, hi = (params.get("QUEUE_BAND") or [0.3, 0.7])
    nb = S.get("neighbors") or {}
    cannot = set(S.get("cannot") or ())
    for i in c.ids:
        lst = nb.get(i) or []
        for j, ps, pq in lst:
            key = (min(i, j), max(i, j))
            if f"{key[0]}|{key[1]}" in cannot:
                continue
            if (item.get(i) or {}).get("series") != (item.get(j) or {}).get("series") \
                    and lo <= float(pq) <= hi and key not in answers and key not in queue:
                queue[key] = (i, j, round(float(pq), 4), False)
            break   # chỉ láng giềng gần nhất
    qmax = int(params.get("QUEUE_MAX", 30))
    qlist = [v for v in queue.values() if lo <= v[2] <= hi]
    qlist.sort(key=lambda v: (abs(v[2] - 0.5), min(c.ix[v[0]], c.ix[v[1]]), max(c.ix[v[0]], c.ix[v[1]])))
    qlist = qlist[:qmax]
    maybe_more = sum(1 for v in qlist if v[3])
    keep_list = [i for i in c.ids if i in keep]
    stats = {"keep": len(keep_list), "total": c.n, "maybe_more": maybe_more,
             "text": f"Còn {len(keep_list)} ảnh" + (f" · giảm thêm tối đa khoảng {maybe_more} nếu bạn "
                                                    f"xác nhận các cặp" if maybe_more else "")}
    return {"level": level, "name": LEVEL_NAMES[level], "drop_rejects": bool(drop_rejects),
            "keep": keep_list, "decisions": decisions,
            "queue": [[a, b, p] for a, b, p, _ in qlist],
            "per_series": per_series, "stats": stats, "reject_zone": reject_zone,
            "warning": "Có thể bỏ sót người" if level == 3 else None}


def _keep_reason(r, i, pos):
    if pos == 0 and (r["why"].get(i) or ("",))[0] != "pin":
        return "Ảnh đẹp nhất của chuỗi"
    unit = (r["why"].get(i) or ("quality", 0))[0]
    return {"pin": "Ảnh bạn đã chọn tay ở tầng 1",
            "quality": "Ảnh đẹp nhất của chuỗi",
            "subgroup": "Ảnh tốt nhất của một nhóm nhỏ khác trong chuỗi",
            "person": "Thêm ảnh có người chính chưa có ảnh",
            "orient": "Thêm ảnh hướng khác (ngang/dọc)"}.get(unit, "Ảnh tiêu biểu của chuỗi")


def level_stats(S, E, params, drop_rejects=False, overrides=None, *, ctx=None):
    """Thống kê cả ba mức: {mức: {"keep", "maybe_more", "text"}}."""
    c = ctx if ctx is not None else Ctx(S, E, params)
    return {lv: select_level(S, E, params, lv, drop_rejects, overrides, ctx=c)["stats"]
            for lv in (1, 2, 3)}
