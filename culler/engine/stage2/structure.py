"""Tầng 2 — dựng cấu trúc chuỗi / nhóm nhỏ / người chính (SPEC §4.4–4.5).

build_structure(items, subj, pfeat, phase, params, must_link=(), cannot_link=()) -> S (JSON-serializable)
    xem docs/ARCHITECTURE.md (mục Tầng 2). pair_p(S, a, b) -> (p_sub, p_seq).

Gom cụm: average linkage có ràng buộc (tự viết), gộp tham lam cặp cụm có trung bình p cao nhất
cho tới khi < ngưỡng; KHÔNG BAO GIỜ gộp hai cụm có một cặp cấm nối giữa chúng (ở mọi mức).
Cặp ngoài đồ thị ứng viên có p = 0 (vẫn tính vào mẫu số trung bình).
Người dùng:
- must_link (a, b): cùng nhóm nhỏ (nên cùng chuỗi); thắng cấm nối của máy.
- cannot_link (a, b): khác nhóm nhỏ ("không phải cùng lúc"); không ép khác chuỗi.
Tên cụm tất định: sắp cụm theo id nhỏ nhất của thành viên, đánh số từ 1 (s1, s1.g1, p1).
"""
from __future__ import annotations

import numpy as np

from .ids import tie_key
from .pairs import compute_pairs


# ---------------------------------------------------------------- average linkage có ràng buộc
def constrained_average(W: np.ndarray, theta: float, CN: np.ndarray, init: list[list[int]] | None = None):
    """W: n×n độ giống (đối xứng, 0 = không cạnh). CN: n×n bool cấm nối.
    -> (clusters [[idx]], heights [độ cao gộp thấp nhất của mỗi cụm hoặc None])."""
    n = len(W)
    if n == 0:
        return [], []
    groups = [list(g) for g in (init or [[i] for i in range(n)])]
    m = len(groups)
    A = np.zeros((m, n))
    for c, g in enumerate(groups):
        A[c, g] = 1.0
    S = A @ W @ A.T
    C = (A @ CN.astype(float) @ A.T) > 0
    size = A.sum(1)
    active = np.ones(m, bool)
    low = [None] * m
    with np.errstate(invalid="ignore", divide="ignore"):
        avg = np.where(C, -np.inf, S / np.outer(size, size))
    np.fill_diagonal(avg, -np.inf)
    rb = avg.max(1)
    # mỗi bước: cặp (a<b) có trung bình lớn nhất; hoà -> a nhỏ nhất rồi b nhỏ nhất (thứ tự chỉ số)
    while m > 1:
        a = int(np.argmax(rb))
        h = float(rb[a])
        if not np.isfinite(h) or h < theta:
            break
        b = int(np.argmax(avg[a]))
        old_a, old_b = avg[:, a].copy(), avg[:, b].copy()
        S[a, :] += S[b, :]
        S[:, a] += S[:, b]
        C[a, :] |= C[b, :]
        C[:, a] |= C[:, b]
        size[a] += size[b]
        groups[a] += groups[b]
        low[a] = min(x for x in (low[a], low[b], h) if x is not None)
        active[b] = False
        avg[b, :] = -np.inf
        avg[:, b] = -np.inf
        row = S[a] / (size[a] * size)
        row[C[a] | ~active] = -np.inf
        row[a] = -np.inf
        avg[a, :] = row
        avg[:, a] = row
        rb[b] = -np.inf
        stale = active & ((rb == old_a) | (rb == old_b))
        stale[a] = True
        for i in np.nonzero(stale)[0]:
            rb[i] = avg[i].max()
        rb = np.where(active, np.maximum(rb, avg[:, a]), -np.inf)
    return ([sorted(groups[c]) for c in range(m) if active[c]],
            [low[c] for c in range(m) if active[c]])


def _union_find(n, pairs, forbid=None):
    """Thành phần liên thông của must_link; bỏ cạnh làm một thành phần chứa cặp `forbid`."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    members = {i: {i} for i in range(n)}
    for a, b in sorted(pairs):
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        if forbid and any((min(x, y), max(x, y)) in forbid for x in members[ra] for y in members[rb]):
            continue
        parent[rb] = ra
        members[ra] |= members.pop(rb)
    return [sorted(v) for _, v in sorted(members.items())]


# ---------------------------------------------------------------- người chính §4.5
def person_clusters(P: dict, params: dict) -> list[list[int]]:
    """Cụm người theo từng người chính (chỉ số trong P["inst"]). Không chắc thì tách."""
    inst = P["inst"]
    m = len(inst)
    if m == 0:
        return []
    trust = P["color_trust"]
    DV, DC = P["DV"], P["DC"]
    th_sf = float(params.get("CANNOT_LINK_SFACE", 0.25))
    th_col = float(params.get("CANNOT_LINK_COLOR", 0.30))
    DS = P["DS"]
    wd, wc = (0.6, 0.4) if trust else (0.8, 0.2)
    app = wd * np.clip((DV - 0.55) / 0.30, 0, 1) + wc * np.clip((DC - 0.45) / 0.40, 0, 1)
    face = np.nan_to_num(np.clip((DS - 0.40) / 0.30, 0, 1), nan=0.0)
    W = np.maximum(app, face)          # = _person_score theo từng người
    img = np.array([q["img"] for q in inst])
    with np.errstate(invalid="ignore"):
        CN = (img[:, None] == img[None, :]) | (DS < th_sf)
        if trust:
            CN |= DC < th_col
    np.fill_diagonal(CN, False)
    W = np.where(CN, 0.0, W)
    np.fill_diagonal(W, 0.0)
    groups, _ = constrained_average(W, float(params.get("THETA_PER", 0.5)), CN)
    return groups


# ---------------------------------------------------------------- dựng cấu trúc
def _r(x) -> float:
    return round(float(x), 4)


def build_structure(*args, **kwargs):
    """Giới hạn BLAS 1 luồng (nhiều phép nhân nhỏ theo cặp); xem _build_structure."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:          # pragma: no cover
        return _build_structure(*args, **kwargs)
    with threadpool_limits(1):
        return _build_structure(*args, **kwargs)


def _build_structure(items: list[dict], subj: dict, pfeat: dict, phase: dict | None, params: dict,
                    must_link=(), cannot_link=()) -> dict:
    P = compute_pairs(items, subj, pfeat, params)
    its = P["items"]                      # thứ tự tie_key
    ids = P["ids"]
    n = len(ids)
    pos = {cid: i for i, cid in enumerate(ids)}
    Wsub = np.zeros((n, n))
    Wseq = np.zeros((n, n))
    for (i, j), (ps, pq) in P["edges"].items():
        Wsub[i, j] = Wsub[j, i] = ps
        Wseq[i, j] = Wseq[j, i] = pq
    CN = np.zeros((n, n), bool)
    for i, j in P["cannot"]:
        CN[i, j] = CN[j, i] = True

    def _idx_pairs(pairs):
        out = set()
        for a, b in pairs or ():
            if a in pos and b in pos and a != b:
                i, j = pos[a], pos[b]
                out.add((min(i, j), max(i, j)))
        return out
    user_cn = _idx_pairs(cannot_link)
    must = _idx_pairs(must_link) - user_cn
    init = _union_find(n, must, forbid=user_cn)
    for g in init:                       # người dùng thắng cấm nối máy bên trong thành phần
        for x in g:
            for y in g:
                if x != y:
                    CN[x, y] = False
                    Wsub[x, y] = Wseq[x, y] = 1.0
    CN_sub = CN.copy()
    if params.get("ORIENT_SPLIT_SUB", True):
        # §2: nhóm nhỏ = cùng hướng ảnh -> khác hướng là cấm nối ở mức nhóm nhỏ (chuỗi không đổi);
        # người dùng ghép (must_link) vẫn thắng
        o = np.asarray(P["orient"])
        comp = np.full(n, -1)
        for k, g in enumerate(init):
            comp[list(g)] = k
        diff = o[:, None] != o[None, :]
        same_user = (comp[:, None] == comp[None, :]) & (comp[:, None] >= 0)
        CN_sub |= diff & ~same_user
    for i, j in user_cn:
        CN_sub[i, j] = CN_sub[j, i] = True
        Wsub[i, j] = Wsub[j, i] = 0.0

    th_seq = float(params.get("THETA_SEQ", 0.2))
    th_sub = float(params.get("THETA_SUB", 0.4))
    weak = float(params.get("WEAK_LINK", 0.5))
    series, heights = constrained_average(Wseq, th_seq, CN, init)

    # đặt tên tất định: theo id nhỏ nhất của thành viên
    order = sorted(range(len(series)), key=lambda c: min(ids[i] for i in series[c]))
    S = {"series": {}, "subgroups": {}, "persons": {}, "item": {}, "pairs": {}, "cannot": [],
         "neighbors": {}}
    extra = {}
    for rank, c in enumerate(order, 1):
        sid = f"s{rank}"
        mem = series[c]
        sub_init = [[mem.index(x) for x in g] for g in init if g[0] in mem]
        ix = np.ix_(mem, mem)
        sg, _ = constrained_average(Wsub[ix], th_sub, CN_sub[ix], sub_init)
        sg = [[mem[k] for k in g] for g in sg]
        sg.sort(key=lambda g: min(ids[i] for i in g))
        for g in sg:     # mọi cặp cùng nhóm nhỏ phải có cạnh (bộ chọn dùng p_sub làm p_same)
            for x in g:
                for y in g:
                    if x < y and (x, y) not in P["edges"] and (x, y) not in extra:
                        extra[(x, y)] = P["pair"](x, y)[0]
        gids = []
        for r2, g in enumerate(sg, 1):
            gid = f"{sid}.g{r2}"
            gids.append(gid)
            members = sorted(ids[i] for i in g)
            S["subgroups"][gid] = {"series": sid, "members": members}
            for cid in members:
                it = its[pos[cid]]
                S["item"][cid] = {"series": sid, "subgroup": gid, "persons": [], "phash": it["phash"],
                                  "orient": "ngang" if P["orient"][pos[cid]] else "dọc",
                                  "stage1_manual": bool(it.get("stage1_manual")),
                                  **({"phase": phase.get(cid)} if phase else {})}
        # weak_links: cây khung cực đại giữa các nhóm nhỏ theo p_seq trung bình giữa hai nhóm
        wl, frags = _weak_links(sg, gids, Wseq, weak)
        S["series"][sid] = {"subgroups": gids, "persons": [],
                            "confidence": _r(heights[c]) if heights[c] is not None else 1.0,
                            "weak_links": wl, "fragments": frags}

    # người chính
    pc = person_clusters(P, params)
    inst = P["inst"]
    keyed = []
    for g in pc:
        imgs = sorted({ids[inst[a]["img"]] for a in g})
        first = min((ids[inst[a]["img"]], inst[a]["k"]) for a in g)
        keyed.append((first, imgs, g))
    keyed.sort(key=lambda t: t[0])
    item_p: dict[str, list[tuple[int, str]]] = {}
    for r3, (_, imgs, g) in enumerate(keyed, 1):
        pid = f"p{r3}"
        S["persons"][pid] = imgs
        for a in g:
            item_p.setdefault(ids[inst[a]["img"]], []).append((inst[a]["k"], pid))
    for cid, lst in item_p.items():
        S["item"][cid]["persons"] = [p for _, p in sorted(lst)]
    for sid, sv in S["series"].items():
        ps = set()
        for gid in sv["subgroups"]:
            for cid in S["subgroups"][gid]["members"]:
                ps.update(S["item"][cid]["persons"])
        sv["persons"] = sorted(ps, key=lambda p: int(p[1:]))

    # cặp, cấm nối, láng giềng (khoá theo id, a < b)
    for (i, j), (ps, pq) in extra.items():
        if (i, j) in user_cn:
            ps = 0.0
        if Wsub[i, j] == 0 and Wseq[i, j] == 0:      # không ghi đè giá trị người dùng (must = 1)
            Wsub[i, j] = Wsub[j, i] = ps
            Wseq[i, j] = Wseq[j, i] = pq
    epairs = set(P["edges"]) | set(extra)
    for g in init:
        epairs |= {(x, y) for x in g for y in g if x < y}
    for i, j in sorted(epairs):
        a, b = sorted((ids[i], ids[j]))
        S["pairs"][f"{a}|{b}"] = [_r(Wsub[i, j]), _r(Wseq[i, j])]     # sau ràng buộc người dùng
    S["cannot"] = sorted("|".join(sorted((ids[i], ids[j]))) for i in range(n) for j in range(i + 1, n)
                         if CN[i, j])
    tk = {it["id"]: tie_key(it) for it in its}
    topk = int(params.get("NEIGHBORS_TOPK", 10))
    nb: dict[str, list] = {cid: [] for cid in ids}
    for key, (ps, pq) in S["pairs"].items():
        if ps <= 0 and pq <= 0:
            continue
        a, b = key.split("|")
        nb[a].append([b, ps, pq])
        nb[b].append([a, ps, pq])
    for cid in ids:
        lst = sorted(nb[cid], key=lambda e: (-e[2], -e[1], tk[e[0]]))
        S["neighbors"][cid] = lst[:topk]
    S["color_trust"] = bool(P["color_trust"])
    return S


def _weak_links(sg, gids, Wseq, weak):
    k = len(sg)
    if k < 2:
        return [], [list(gids)]
    cand = []
    for x in range(k):
        for y in range(x + 1, k):
            w = float(Wseq[np.ix_(sg[x], sg[y])].mean())     # liên kết trung bình (như khi gộp)
            if w > 0:
                cand.append((-w, x, y))
    cand.sort()
    parent = list(range(k))

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v
    tree = []
    for nw, x, y in cand:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx
            tree.append((x, y, -nw))
    wl = [[gids[x], gids[y], _r(w)] for x, y, w in sorted(tree) if w < weak]
    parent = list(range(k))
    for x, y, w in tree:
        if w >= weak:
            parent[find(y)] = find(x)
    comp: dict[int, list[str]] = {}
    for x in range(k):
        comp.setdefault(find(x), []).append(gids[x])
    frags = sorted((sorted(v, key=lambda g: int(g.rsplit("g", 1)[1])) for v in comp.values()),
                   key=lambda v: int(v[0].rsplit("g", 1)[1]))
    return wl, frags


def pair_p(S: dict, a: str, b: str) -> tuple[float, float]:
    if a == b:
        return (1.0, 1.0)
    x, y = sorted((a, b))
    v = S.get("pairs", {}).get(f"{x}|{y}")
    return (float(v[0]), float(v[1])) if v else (0.0, 0.0)
