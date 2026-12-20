"""Tầng 2 — đồ thị ứng viên, vector cặp, p_sub/p_seq và ràng buộc cứng (SPEC §4.3).

compute_pairs(items, subj, pfeat, params) -> P (dict nội bộ, KHÔNG phải JSON):
    "ids":    [id] theo thứ tự xử lý (sắp theo ids.tie_key)
    "edges":  {(i, j): (p_sub, p_seq)}  i < j là chỉ số trong "ids"; chỉ cạnh đồ thị ứng viên
    "vec":    {(i, j): vector cặp (dict)}   — giữ để học logistic sau này (§4.3)
    "cannot": set((i, j))  cặp cấm nối (máy)
    "color_trust": bool, "color_median": float
    "inst":   đặc trưng người theo từng người (cho person_ids)
Mọi phép chọn láng giềng phá hoà theo thứ tự tie_key, không theo thứ tự đầu vào.
"""
from __future__ import annotations

import warnings

import numpy as np

from .ids import tie_key
from .items import emb_matrix, t_best, tcell_matrix


def _clip(x):
    return float(min(1.0, max(0.0, x)))


def _person_score(dino, color, sface, color_trust: bool) -> float:
    """Luật đặt tay §4.3. Thành phần None = không có."""
    wd, wc = (0.6, 0.4) if color_trust else (0.8, 0.2)
    app = 0.0
    if dino is not None:
        app = wd * _clip((dino - 0.55) / 0.30) + (wc * _clip((color - 0.45) / 0.40) if color is not None else 0.0)
    face = _clip((sface - 0.40) / 0.30) if sface is not None else 0.0
    return max(app, face)


def _set_sim(A: np.ndarray, B: np.ndarray, M: np.ndarray | None = None) -> float | None:
    """Độ giống hai TẬP người (≤ 2 mỗi bên): 2×2 → trung bình của phép ghép tốt nhất;
    còn lại → max. M (|A|×|B|) cho sẵn nếu không phải cosine."""
    if M is None:
        if len(A) == 0 or len(B) == 0:
            return None
        M = A @ B.T
    if M.size == 0:
        return None
    if M.shape[0] >= 2 and M.shape[1] >= 2:
        return float(max(M[0, 0] + M[1, 1], M[0, 1] + M[1, 0]) / 2)
    return float(M.max())


def _bhat(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Hệ số Bhattacharyya giữa mọi cặp histogram (hàng tổng = 1)."""
    return np.sqrt(np.maximum(P, 0)) @ np.sqrt(np.maximum(Q, 0)).T


def is_landscape(item: dict) -> bool:
    """Hướng ảnh: ngang nếu rộng > cao (kích thước gốc sau xoay EXIF), ngược lại dọc."""
    f = item["feat"]
    w, h = f.get("width"), f.get("height")
    if w and h:
        return float(w) > float(h)
    return float(f.get("aspect") or 1.0) > 1.0


def _img_set_matrix(D: np.ndarray, by_img: dict, n: int) -> np.ndarray:
    """Độ giống tập người giữa mọi cặp ảnh (n×n, NaN nếu một bên không có), như _set_sim, vector hoá."""
    out = np.full((n, n), np.nan)
    if not by_img:
        return out
    s0 = np.full(n, -1)
    s1 = np.full(n, -1)
    for i, lst in by_img.items():
        if lst:
            s0[i] = lst[0]
        if len(lst) > 1:
            s1[i] = lst[1]
    Dp = np.full((len(D) + 1, len(D) + 1), np.nan)      # chỉ số -1 -> hàng/cột NaN cuối
    Dp[:-1, :-1] = D

    def blk(a, b):
        return Dp[np.ix_(a, b)]
    M00, M01, M10, M11 = blk(s0, s0), blk(s0, s1), blk(s1, s0), blk(s1, s1)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mx = np.nanmax(np.stack([M00, M01, M10, M11]), axis=0)
        two = (s1[:, None] >= 0) & (s1[None, :] >= 0)
        asg = np.maximum(M00 + M11, M01 + M10) / 2
        out = np.where(two, asg, mx)
    has = s0 >= 0
    out[~has, :] = np.nan
    out[:, ~has] = np.nan
    return out


def instances(items, subj, pfeat, params) -> list[dict]:
    """Người chính theo từng ảnh: [{img, k, vec, color, sface|None}] (k = thứ tự trong subj["people"])."""
    from .items import _unpack
    big = params.get("FACE_SFACE_PX", 100)
    kmax = int(params.get("MAX_MAIN_PEOPLE", 2))
    out = []
    for i, it in enumerate(items):
        pf = pfeat.get(it["id"]) or {}
        vecs, cols = pf.get("vecs") or [], pf.get("colors") or []
        people = (subj.get(it["id"]) or {}).get("people", [])[:kmax]
        for k in range(min(len(vecs), len(people))):
            face = people[k].get("face")
            sf = None
            if face is not None and face.get("px", 0) >= big and face.get("id"):
                sf = _unpack(face["id"], np.float16).astype(np.float32)
                sf = sf / (np.linalg.norm(sf) + 1e-9)
            out.append({"img": i, "k": k, "vec": np.asarray(vecs[k], np.float32),
                        "color": np.asarray(cols[k], np.float32), "sface": sf})
    return out


def _knn_union(S: np.ndarray, K: int, valid: np.ndarray | None = None) -> set:
    """Cạnh (i<j) của hợp K láng giềng; S đã theo thứ tự tie_key nên argsort ổn định = phá hoà tie_key."""
    n = len(S)
    out = set()
    if n < 2:
        return out
    M = np.where(np.isnan(S), -np.inf, S).astype(np.float64)
    np.fill_diagonal(M, -np.inf)
    if valid is not None:
        M[~valid, :] = -np.inf
        M[:, ~valid] = -np.inf
    k = min(K, n - 1)
    for i in range(n):
        if valid is not None and not valid[i]:
            continue
        order = np.argsort(-M[i], kind="stable")[:k]
        for j in order:
            if np.isfinite(M[i, j]):
                out.add((min(i, int(j)), max(i, int(j))))
    return out


def compute_pairs(items: list[dict], subj: dict, pfeat: dict, params: dict) -> dict:
    # nhiều phép nhân ma trận nhỏ theo cặp: BLAS đa luồng chậm hơn hàng chục lần khi máy có tải
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:          # pragma: no cover
        return _compute_pairs(items, subj, pfeat, params)
    with threadpool_limits(1):
        return _compute_pairs(items, subj, pfeat, params)


def _compute_pairs(items: list[dict], subj: dict, pfeat: dict, params: dict) -> dict:
    items = sorted(items, key=tie_key)
    n = len(items)
    ids = [it["id"] for it in items]
    K = int(params.get("K_NEIGHBORS", 40))
    big = params.get("FACE_SFACE_PX", 100)
    crowd = int(params.get("CROWD_FACES", 6))
    E = emb_matrix(items) if n else np.zeros((0, 0))
    T = tcell_matrix(items) if n else np.zeros((0, 0))

    inst = instances(items, subj, pfeat, params)
    by_img: dict[int, list[int]] = {}
    for a, q in enumerate(inst):
        by_img.setdefault(q["img"], []).append(a)
    V = np.stack([q["vec"] for q in inst]) if inst else np.zeros((0, 384), np.float32)
    C = np.stack([q["color"] for q in inst]) if inst else np.zeros((0, 192), np.float32)
    DV = V @ V.T                                 # DINO người giữa mọi người
    DC = _bhat(C, C)                             # màu áo (Bhattacharyya)
    has_p = np.array([i in by_img for i in range(n)], bool)

    sf_by_img = {i: [a for a in lst if inst[a]["sface"] is not None] for i, lst in by_img.items()}
    sf_inst = [a for a, q in enumerate(inst) if q["sface"] is not None]
    SFV = np.stack([inst[a]["sface"] for a in sf_inst]) if sf_inst else np.zeros((0, 128), np.float32)
    DS = np.full((len(inst), len(inst)), np.nan)
    if sf_inst:
        DS[np.ix_(sf_inst, sf_inst)] = SFV @ SFV.T

    # ---- ma trận độ giống người theo ảnh (cho kNN, cấm nối) + độ tin màu theo album
    PD = _img_set_matrix(DV, by_img, n)
    PC = _img_set_matrix(DC, by_img, n)
    PS = _img_set_matrix(DS, sf_by_img, n)
    Tf = np.where(np.isnan(T), E, T)
    scene = (Tf + E) / 2
    iu = np.triu_indices(n, 1)
    other = (~np.isnan(PC[iu])) & (scene[iu] < 0.6)
    cmed = float(np.median(PC[iu][other])) if other.sum() >= 20 else 0.0
    trust = not (cmed > float(params.get("COLOR_TRUST_MEDIAN", 0.6)))

    # ---- đồ thị ứng viên: hợp K láng giềng theo CLS, t_cell, người
    edges_set = _knn_union(E, K) | _knn_union(T, K) | _knn_union(PD, K, valid=has_p)

    orient = np.array([1 if is_landscape(it) else 0 for it in items])
    nfaces = np.array([int((subj.get(it["id"]) or {}).get("n_faces", 0)) for it in items])
    th_sf = float(params.get("CANNOT_LINK_SFACE", 0.25))
    th_col = float(params.get("CANNOT_LINK_COLOR", 0.30))
    t_crowd = float(params.get("CROWD_TCELL", 0.88))
    t_nop = float(params.get("NOPERSON_TCELL", 0.85))
    omult = float(params.get("ORIENT_MULT", 0.5))

    # cấm nối máy trên MỌI cặp (không chỉ cạnh đồ thị): dùng khi gộp cụm ở mọi mức
    with np.errstate(invalid="ignore"):
        CN = (PS < th_sf)
        if trust:
            CN |= (PC < th_col)
    np.fill_diagonal(CN, False)
    cannot = {(int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(CN, 1)))}

    def pair(i: int, j: int):
        """-> ((p_sub, p_seq), vector cặp) cho cặp chỉ số i < j bất kỳ (luật §4.3 + ràng buộc cứng)."""
        cls = float(E[i, j])
        tc = float(T[i, j]) if not np.isnan(T[i, j]) else None
        tcf = tc if tc is not None else cls
        sc = (tcf + cls) / 2
        both = bool(has_p[i] and has_p[j])
        dino = float(PD[i, j]) if both else None
        col = float(PC[i, j]) if both else None
        sf = float(PS[i, j]) if not np.isnan(PS[i, j]) else None
        tb = t_best(items[i], items[j])
        same_o = bool(orient[i] == orient[j])
        v = {"cls": cls, "tcell": tc, "tbest": tb, "same_orient": same_o, "both_person": both,
             "dino": dino, "color": col if trust else None, "sface": sf, "has_sface": sf is not None}
        if (i, j) in cannot:                       # cấm nối (máy)
            return (0.0, 0.0), v
        if not has_p[i] and not has_p[j]:
            # không người ở cả hai: chỉ dùng cảnh
            p = sc if tcf >= t_nop else 0.0
            p_sub, p_seq = p, p
        elif not both:
            # một bên không dò được người (thường do mờ nặng/quay đi): chỉ nối khi cảnh gần trùng
            # khít, cùng luật "không người" (ONE_SIDED_MODE="scene"); "split" = luôn tách
            if params.get("ONE_SIDED_MODE", "scene") == "scene" and tcf >= t_nop:
                p_sub = p_seq = sc
            else:
                p_sub = p_seq = 0.0
        else:
            per = _person_score(dino, col, sf, trust)
            p_sub = sc if (sc >= 0.78 and per >= 0.5) else 0.0
            p_seq = (sc + per) / 2 if (sc >= 0.6 and per >= 0.6) else 0.0
        p_seq = max(p_seq, p_sub)
        if (nfaces[i] >= crowd or nfaces[j] >= crowd) and tcf < t_crowd:
            p_sub = p_seq = 0.0
        if not same_o:
            p_sub *= omult
        return (_clip(p_sub), _clip(p_seq)), v

    edges, vec = {}, {}
    for (i, j) in sorted(edges_set):
        edges[(i, j)], vec[(i, j)] = pair(i, j)
    return {"ids": ids, "items": items, "edges": edges, "vec": vec, "cannot": cannot,
            "color_trust": trust, "color_median": cmed, "inst": inst, "DV": DV, "DC": DC, "DS": DS,
            "pair": pair, "orient": orient}
