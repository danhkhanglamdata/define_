"""Tầng 2 — Chọn N ảnh đẹp (SPEC §7).

rank_topn tính MỘT thứ tự R toàn album (lồng nhau); đổi N chỉ cắt R[:N] (không chạy lại).
Ghim / không lấy / đổi / % → N / thông báo theo N (§7.4) / lý do (§7.6) / nhất quán (§7.7).
"""
from __future__ import annotations

import math

from .filter import explain, select_level
from .select import GATED, UNITS_ALL, Ctx, rank_album


class TopNError(ValueError):
    """Lỗi người dùng (thông báo tiếng Việt)."""


HIGHLIGHT = {"size": "chủ thể to", "face": "mặt rõ", "expr": "biểu cảm đẹp", "gest": "động tác đẹp",
             "group": "đủ người", "pcov": "thấy rõ người", "sharp": "nét", "expo": "sáng đẹp",
             "aes": "bố cục đẹp"}


def n_from_pct(pct, total):
    """N = round(p·|U|) (làm tròn nửa lên, p theo phần trăm 0..100)."""
    return int(math.floor(float(pct) / 100.0 * int(total) + 0.5))


def _highlights(E, i, k=3):
    parts = (E.get(i) or {}).get("parts") or {}
    top = sorted(((float(v), m) for m, v in parts.items() if m in HIGHLIGHT and float(v) > 0),
                 key=lambda t: (-t[0], t[1]))[:k]
    return ", ".join(HIGHLIGHT[m] for _, m in top)


def _units(options):
    u = list(UNITS_ALL)
    if options.get("per_person") is False:
        u.remove("person")
    if options.get("scene_per_phase") is False:
        u.remove("phase")
    return tuple(u)


def rank_topn(S, E, params, pins=(), bans=(), options=None, *, ctx=None):
    """Trả {"order", "reasons", "represented_by", "n", "messages", "summary", "gain", "why"}.

    options: n (int) hoặc pct (0..100); balance (λ, 0..2); per_person (bool, mặc định bật);
    scene_per_phase (bool, mặc định bật); only_filtered (mức 1/2/3 hoặc None) hoặc filter_keep
    (danh sách keep đã tính); drop_rejects; overrides; pin_manual (bool, mặc định tắt).
    """
    o = dict(options or {})
    c = ctx if ctx is not None else Ctx(S, E, params)
    cands = list(c.ids)
    msgs = []
    if o.get("filter_keep") is not None or o.get("only_filtered"):
        keep = o.get("filter_keep")
        if keep is None:
            keep = select_level(S, E, params, int(o["only_filtered"]), o.get("drop_rejects", False),
                                o.get("overrides"), ctx=c)["keep"]
        cands = list(keep)
    pins = [p for p in (pins or ()) if p in c.ix]
    if o.get("pin_manual"):
        pins = pins + [c.ids[k] for k in range(c.n) if c.manual[k] and c.ids[k] in set(cands)]
    pins = sorted(set(pins) - set(bans or ()), key=lambda i: c.ix[i])
    total = len(cands)
    n = o.get("n")
    if n is None and o.get("pct") is not None:
        n = n_from_pct(o["pct"], total)
    if n is not None:
        n = int(n)
        if len(pins) > n:
            raise TopNError(f"Bạn đã ghim {len(pins)} ảnh, nhiều hơn số ảnh cần chọn (N = {n}). "
                            f"Hãy bỏ bớt ghim hoặc tăng N.")
        if o.get("filter_keep") is not None or o.get("only_filtered"):
            if n > total:
                msgs.append(f"N = {n} lớn hơn số ảnh đã lọc ({total}); chỉ chọn được {total} ảnh.")
    r = rank_album(cands, S, E, params, pins=pins, bans=bans, units=_units(o),
                   lam=o.get("balance"), ctx=c)
    order = r["order"]
    if n is None:
        n = len(order)
    reasons = _reasons(S, E, c, r)
    eff_n, smsg = _effective_n(c, order, n)
    msgs += smsg
    rep, rep_reason = represented(S, E, c, order, eff_n)
    reasons.update(rep_reason)
    summ = summary(order, eff_n, S, E, ctx=c)
    msgs += summ["messages"]
    return {"order": order, "reasons": reasons, "represented_by": rep, "n": eff_n, "n_asked": n,
            "messages": msgs, "summary": summ, "gain": r["gain"], "why": r["why"]}


def _effective_n(c, order, n):
    """§7.4: N ≥ |U| → trả toàn bộ trừ R1/R2."""
    if n >= len(order):
        bad = sum(1 for i in order if c.tier[c.ix[i]] in GATED)
        good = len(order) - bad
        msg = [f"Album chỉ còn {len(order)} ảnh sau bước lọc trùng; đã giữ {good}, "
               f"bỏ {bad} ảnh lỗi."] if bad else []
        return good, msg
    return n, []


def _reasons(S, E, c, r):
    seen_series, seen_sub, seen_person, seen_phase, seen_ori = set(), set(), set(), set(), set()
    out = {}
    for i in r["order"]:
        k = c.ix[i]
        comps = r["comps"][i]
        unit = r["why"][i][0]
        cand = []
        hl = _highlights(E, i)
        if unit == "pin":
            cand.append((9.0, "Bạn đã ghim ảnh này"))
        t = c.tier[k]
        if t == "R1":
            f = "; ".join((E.get(i) or {}).get("faults") or []) or "kém hơn ảnh cùng nhóm"
            cand.append((8.0, f"Xếp cuối: {f}"))
        elif t == "R2":
            cand.append((8.0, f"Xếp cuối: ảnh lỗi ({(E.get(i) or {}).get('reject') or 'không có chủ thể'})"))
        elif t == "R3":
            cand.append((0.05, "Ảnh duy nhất của chuỗi (có lỗi nhẹ)"))
        if c.sid[k] not in seen_series:
            cand.append((comps.get("series", 0) + 1.0,
                         "Ảnh đẹp nhất của chuỗi" + (f": {hl}" if hl else "")))
        elif c.gid[k] not in seen_sub:
            cand.append((comps.get("subgroup", 0), "Thêm hậu cảnh khác của cùng chuỗi"))
        new_p = [p for p in c.persons[k] if p not in seen_person]
        if new_p:
            cand.append((comps.get("person", 0), "Người này chưa có ảnh nào khác"))
        if c.phase[k] is not None and c.phase[k] not in seen_phase:
            cand.append((comps.get("phase", 0), "Thêm một phần khác của buổi chụp"))
        if (c.gid[k], c.orient[k]) not in seen_ori and c.gid[k] in seen_sub:
            cand.append((comps.get("orient", 0), "Thêm ảnh hướng khác (ngang/dọc)"))
        if unit == "quality" and c.sid[k] in seen_series:
            cand.append((comps.get("quality", 0), "Ảnh rất đẹp" + (f": {hl}" if hl else "")))
        if unit == "fl":
            cand.append((comps.get("fl", 0), "Đại diện cho nhiều ảnh tương tự chưa có"))
        if not cand:
            cand.append((0.0, "Thêm biến thể của chuỗi" + (f": {hl}" if hl else "")))
        cand.sort(key=lambda t: -t[0])
        out[i] = " · ".join(s for _, s in cand[:3])
        seen_series.add(c.sid[k])
        seen_sub.add(c.gid[k])
        seen_person.update(c.persons[k])
        if c.phase[k] is not None:
            seen_phase.add(c.phase[k])
        seen_ori.add((c.gid[k], c.orient[k]))
    return out


def represented(S, E, c, order, n):
    """Ảnh không chọn → ảnh đại diện trong Top-N (cùng nhóm nhỏ, rồi cùng chuỗi, rồi sim lớn nhất)."""
    top = order[:n]
    topk = {c.ix[i] for i in top}
    simk = {}
    rep, why = {}, {}
    by_sub, by_series = {}, {}
    for j in top:
        kj = c.ix[j]
        by_sub.setdefault(c.gid[kj], []).append(kj)
        by_series.setdefault(c.sid[kj], []).append(kj)
    for i in c.ids:
        k = c.ix[i]
        if k in topk:
            continue
        simk = dict(c.adj[k])
        cand = set(by_sub.get(c.gid[k], ())) | set(by_series.get(c.sid[k], ()))
        cand |= {j for j in simk if j in topk and j != k}
        if not cand:
            continue
        best = min(cand, key=lambda j: (c.gid[j] != c.gid[k], c.sid[j] != c.sid[k],
                                        -simk.get(j, 0.0), -c.q01[j], j))
        jid = c.ids[best]
        rep[i] = jid
        ctxn = "subgroup" if c.gid[best] == c.gid[k] else "album"
        why[i] = f"Đã có ảnh đại diện ({explain(E, jid, i, ctxn)})"
    return rep, why


def summary(order, n, S, E, *, ctx=None, params=None):
    """Thông báo §7.4 cho N cho trước: chuỗi không có ảnh (ước tính), người chính chưa có ảnh."""
    c = ctx if ctx is not None else Ctx(S, E, params or {})
    top = order[:n]
    series_all = set(s for s in c.sid if s is not None)
    subs_all = set(g for g in c.gid if g is not None)
    persons_all = set((S.get("persons") or {}).keys()) or {p for ps in c.persons for p in ps}
    have_series = {c.sid[c.ix[i]] for i in top}
    have_person = {p for i in top for p in c.persons[c.ix[i]]}
    missing_p = sorted(persons_all - have_person)
    no_series = len(series_all - have_series)
    msgs = []
    if n < len(series_all):
        msgs.append(f"Với {n} ảnh, khoảng {no_series} chuỗi (ước tính) không có ảnh. "
                    f"Người chưa có ảnh: {len(missing_p)} ▸")
    elif missing_p:
        msgs.append(f"Người chưa có ảnh: {len(missing_p)} ▸")
    if n < len(persons_all):
        msgs.append("N nhỏ hơn số người chính; ưu tiên ảnh nhóm")
    if len(subs_all) <= n:
        case = "≥ nhóm nhỏ"
    elif len(series_all) <= n:
        case = "≥ chuỗi"
    else:
        case = "< chuỗi"
    return {"messages": msgs, "missing_persons": missing_p, "series_without": no_series,
            "n_series": len(series_all), "n_subgroups": len(subs_all), "n_persons": len(persons_all),
            "case": case}


# ----------------------------------------------------------------------------- ⇄ Đổi, ✕ Không lấy
def swap_candidates(S, E, params, order, n, target, *, ctx=None, limit=8):
    """Ứng viên đổi cho `target` (đang trong Top-N): cùng nhóm nhỏ trước, rồi cùng chuỗi,
    kèm chênh từng tiêu chí (crit của ứng viên − crit của target)."""
    c = ctx if ctx is not None else Ctx(S, E, params)
    top = set(order[:n])
    kt = c.ix[target]
    out = []
    for i in c.ids:
        k = c.ix[i]
        if i in top or c.sid[k] != c.sid[kt]:
            continue
        same = c.gid[k] == c.gid[kt]
        ct = (E.get(target) or {}).get("crit") or {}
        ci = (E.get(i) or {}).get("crit") or {}
        diff = {m: round(float(ci[m]) - float(ct[m]), 3) for m in sorted(set(ci) & set(ct))
                if isinstance(ci.get(m), (int, float)) and isinstance(ct.get(m), (int, float))}
        out.append(((not same, -c.q01[k], k),
                    {"id": i, "where": "cùng nhóm nhỏ" if same else "cùng chuỗi", "diff": diff,
                     "q01": c.q01[k]}))
    out.sort(key=lambda t: t[0])
    return [d for _, d in out[:limit]]


def apply_swap(order, n, a, b):
    """Hoán 1–1: a (trong Top-N) đổi chỗ với b (ngoài Top-N); giữ N, không chạy lại."""
    o = list(order)
    ia, ib = o.index(a), o.index(b)
    if ia >= n or ib < n:
        raise TopNError("Chỉ đổi được một ảnh đang chọn với một ảnh chưa chọn.")
    o[ia], o[ib] = o[ib], o[ia]
    return o


def ban_replace(S, E, params, order, n, x, pins=(), bans=(), options=None, *, ctx=None):
    """✕ Không lấy x: giữ Top-N còn lại (đúng thứ tự cũ), thêm ảnh có ΔG lớn nhất.
    Trả {"order", "added", "message"}."""
    c = ctx if ctx is not None else Ctx(S, E, params)
    o = dict(options or {})
    keep = [i for i in order[:n] if i != x]
    cands = list(c.ids)
    if o.get("filter_keep") is not None:
        cands = list(o["filter_keep"])
    r = rank_album(cands, S, E, params, pins=keep, bans=set(bans or ()) | {x}, units=_units(o),
                   lam=o.get("balance"), ctx=c)
    rest = [i for i in r["order"] if i not in set(keep)]
    new = keep + rest
    added = rest[0] if rest and len(keep) < n else None
    msg = "Đã bỏ ảnh; không còn ảnh nào để thay." if added is None else "Đã thay bằng ảnh khác (ảnh mới ở cuối danh sách)."
    return {"order": new, "added": added, "message": msg}


# ----------------------------------------------------------------------------- §7.7
def consistency(S, E, params, level, *, ctx=None):
    """% trùng giữa Top-N (N = |K_mức|) và K_mức; kiểm mức 1 (ảnh đầu mỗi nhóm nhỏ = best) và cổng an toàn."""
    c = ctx if ctx is not None else Ctx(S, E, params)
    level = int(level)
    K = select_level(S, E, params, level, ctx=c)["keep"]
    K3 = K if level == 3 else select_level(S, E, params, 3, ctx=c)["keep"]
    R = rank_album(None, S, E, params, ctx=c)["order"]
    N = len(K)
    top = set(R[:N])
    overlap = len(top & set(K)) / max(1, N)
    need = {1: 0.9, 2: 0.8}.get(level)
    # mức 1: ảnh đầu tiên của mỗi nhóm nhỏ trong R = best (hạng thấp nhất) của nhóm
    first = {}
    for i in R:
        g = c.gid[c.ix[i]]
        first.setdefault(g, i)
    def best_of(g):
        mem = c.sub_members[g]
        ok = [k for k in mem if c.tier[k] not in GATED]
        return (ok or mem)[0]
    best_ok = sum(1 for g, i in first.items() if best_of(g) == c.ix[i]) / max(1, len(first))
    # cổng an toàn: chuỗi có ảnh trong K3 phải có ảnh trong Top-N, trừ 10% imp thấp nhất
    imp = {}
    for k in range(c.n):
        s = c.sid[k]
        v = c.q01[k] if not c.bad[k] else None
        if v is not None:
            imp[s] = max(imp.get(s, 0.0), 0.5 + 0.5 * v)
        else:
            imp.setdefault(s, 0.0)
    gate_ok, missing = True, []
    if N >= len(K3):
        sk3 = {c.sid[c.ix[i]] for i in K3}
        vals = sorted(imp[s] for s in sk3)
        m = int(math.ceil(0.1 * len(vals)))
        cut = vals[m - 1] if m > 0 else -1.0
        have = {c.sid[c.ix[i]] for i in top}
        missing = sorted(s for s in sk3 if s not in have and imp[s] > cut)
        gate_ok = not missing
    return {"level": level, "n": N, "overlap": round(overlap, 4), "need": need,
            "ok": (overlap >= need) if need is not None else None,
            "first_is_best": round(best_ok, 4), "gate_ok": gate_ok, "gate_missing": missing}
