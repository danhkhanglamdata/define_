"""Đánh giá tầng 2 theo SPEC §12 (M6).

    python tools/eval_stage2.py --split dev /đường/dẫn/album [--labels nhãn.json] [--boot 500] [--json out.json]
    python tools/eval_stage2.py --split val ALBUM1 ALBUM2 ...      # chỉ in số tổng

Nhãn: ~/.photo-culler/eval/<hash album>.json (trang /label), hoặc --labels (theo thứ tự album).
Album khoá bị từ chối; chỉ chạy được qua `tools/stage2_lockbox.py run --release`.

Phần trên của file là các hàm chỉ số THUẦN (nhận nhãn + đầu ra máy dạng dict/list, khoá bất kỳ:
tên file hoặc id nội dung) để test bằng dữ liệu giả. Phần dưới nạp album, chạy engine, in bảng.
Giờ chụp / tên file không bao giờ đi vào engine; tên file chỉ dùng để khớp nhãn và in danh sách lỗi.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FAR_FACE_AREA = 0.001          # "người xa": mặt < 0,1% khung (SPEC §12.3 F1-g)
N_PCTS = (0.2, 0.4, 0.6)
N_ABS = (50, 100, 200)
LEVELS = (1, 2, 3)


# =================================================================== nhãn -> dạng chuẩn
def gold_from_labels(lab: dict, rename: dict | None = None) -> dict:
    """Nhãn PLAN §5.6 (+ far, conflict_pairs) -> dạng phẳng. rename: {tên file: khoá mới} (bỏ tên lạ)."""
    def k(f):
        if rename is None:
            return f
        return rename.get(f)

    G = {"stars": {}, "series": {}, "sub": {}, "imp": {}, "sub_series": {}, "best": {}, "reasons": {},
         "persons": {}, "far": set(), "conflicts": [], "pick": [], "missing": 0}
    for f, s in (lab.get("stars") or {}).items():
        if k(f) is None:
            G["missing"] += 1
            continue
        G["stars"][k(f)] = int(s)
    for si, s in enumerate(lab.get("series") or []):
        sid = str(s.get("id") or f"S{si + 1}")
        G["imp"][sid] = int(s.get("importance") or 2)
        for gi, g in enumerate(s.get("subgroups") or []):
            gid = f"{sid}.g{gi}"
            files = [k(f) for f in g.get("files") or [] if k(f) is not None]
            if not files:
                continue
            G["sub_series"][gid] = sid
            for f in files:
                G["series"][f] = sid
                G["sub"][f] = gid
            if g.get("best") and k(g["best"]) in files:
                G["best"][gid] = k(g["best"])
                G["reasons"][gid] = list(g.get("best_reasons") or [])
    for f, codes in (lab.get("persons") or {}).items():
        if k(f) is not None and codes:
            G["persons"][k(f)] = set(codes)
    G["far"] = {k(f) for f in lab.get("far") or [] if k(f) is not None}
    for p in lab.get("conflict_pairs") or []:
        a, b, w = k(p.get("a")), k(p.get("b")), p.get("winner")
        if a is None or b is None:
            continue
        w = a if w in ("a", p.get("a")) else b if w in ("b", p.get("b")) else None
        if w is not None:
            G["conflicts"].append((a, b, w))
    G["pick"] = [k(f) for f in lab.get("l5_pick") or [] if k(f) is not None]
    return G


def _members(m: dict) -> dict:
    out = {}
    for f, c in m.items():
        out.setdefault(c, []).append(f)
    return out


# =================================================================== chỉ số chọn N
def m1_series_coverage(S, G) -> float | None:
    """Σ imp chuỗi L2 (có ảnh ≥ ★) có ≥ 1 ảnh được chọn / Σ imp."""
    S = set(S)
    num = den = 0.0
    for sid, mem in _members(G["series"]).items():
        if not any(G["stars"].get(f, 0) >= 1 for f in mem):
            continue
        w = G["imp"].get(sid, 2)
        den += w
        if S.intersection(mem):
            num += w
    return num / den if den else None


def m2_keep3(S, G, n: int | None = None) -> float | None:
    """|S ∩ ★★★| / min(N, |★★★|)."""
    top = {f for f, s in G["stars"].items() if s == 3}
    if not top:
        return None
    n = len(S) if n is None else n
    return len(set(S) & top) / max(1, min(n, len(top)))


def m3_stars(S_ordered, G) -> dict:
    """Sao trung bình (ảnh chưa chấm bỏ qua) + nDCG@N với lợi ích 2^sao − 1."""
    st = [G["stars"][f] for f in S_ordered if f in G["stars"]]
    mean = float(np.mean(st)) if st else None
    gains = [2 ** G["stars"].get(f, 0) - 1 for f in S_ordered]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted((2 ** s - 1 for s in G["stars"].values()), reverse=True)[:len(S_ordered)]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return {"mean": mean, "ndcg": dcg / idcg if idcg > 0 else None}


def m4_rejects(S, G) -> int:
    return sum(1 for f in S if G["stars"].get(f) == 0)


def gini(values) -> float:
    v = np.sort(np.asarray(list(values), dtype=float))
    n = len(v)
    if n == 0 or v.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(v) / (n * v.sum()))


def m5_persons(S, G) -> dict:
    """Phủ người chính L3; tỉ lệ tối đa max_p |S∩p|/|S|; Gini số ảnh theo người (cả người 0 ảnh)."""
    people = sorted({p for c in G["persons"].values() for p in c})
    if not people:
        return {"coverage": None, "max_share": None, "gini": None}
    cnt = {p: 0 for p in people}
    for f in S:
        for p in G["persons"].get(f, ()):
            cnt[p] += 1
    return {"coverage": sum(1 for p in people if cnt[p]) / len(people),
            "max_share": max(cnt.values()) / len(S) if S else None,
            "gini": gini(cnt.values())}


def m6_redundant(S, G) -> int | None:
    """Ảnh thừa cùng nhóm nhỏ L2 (chỉ khi N ≤ số nhóm nhỏ)."""
    nsub = len(G["sub_series"])
    if not nsub or len(S) > nsub:
        return None
    c = {}
    for f in S:
        if f in G["sub"]:
            c[G["sub"][f]] = c.get(G["sub"][f], 0) + 1
    return sum(v - 1 for v in c.values() if v > 1)


def m7_best(S, G) -> float | None:
    """Trong các nhóm nhỏ L4 (≥ 2 ảnh) có ≥ 1 ảnh được chọn: tỉ lệ có chứa ảnh tốt nhất L4."""
    S = set(S)
    mem = _members(G["sub"])
    hit = tot = 0
    for gid, b in G["best"].items():
        if len(mem.get(gid, ())) >= 2 and S.intersection(mem[gid]):      # L4 chỉ có ý nghĩa khi ≥ 2 ảnh
            tot += 1
            hit += b in S
    return hit / tot if tot else None


def m8_phase(S, phase: dict) -> float | None:
    """Phủ pha (pha của máy, §4.6): tỉ lệ pha có ≥ 1 ảnh được chọn."""
    ph = set(phase.values())
    if not ph:
        return None
    return len({phase[f] for f in S if f in phase}) / len(ph)


def topn_metrics(order, n, G, phase=None) -> dict:
    S = list(order[:n])
    m3 = m3_stars(S, G)
    m5 = m5_persons(S, G)
    return {"M1": m1_series_coverage(S, G), "M2": m2_keep3(S, G, n), "M3": m3["mean"],
            "M3_ndcg": m3["ndcg"], "M4": m4_rejects(S, G), "M5_cov": m5["coverage"],
            "M5_max": m5["max_share"], "M5_gini": m5["gini"], "M6": m6_redundant(S, G),
            "M7": m7_best(S, G), "M8": m8_phase(S, phase or {})}


# =================================================================== chỉ số lọc mạnh
def bcubed(pred: dict, gold: dict) -> dict:
    """B-cubed P/R/F1 trên các khoá có trong cả hai phân cụm."""
    keys = [f for f in gold if f in pred]
    if not keys:
        return {"P": None, "R": None, "F1": None, "n": 0}
    pm = {c: set(v) & set(keys) for c, v in _members({f: pred[f] for f in keys}).items()}
    gm = {c: set(v) for c, v in _members({f: gold[f] for f in keys}).items()}
    P = R = 0.0
    for f in keys:
        a, b = pm[pred[f]], gm[gold[f]]
        inter = len(a & b)
        P += inter / len(a)
        R += inter / len(b)
    P, R = P / len(keys), R / len(keys)
    return {"P": P, "R": R, "F1": 2 * P * R / (P + R) if P + R else 0.0, "n": len(keys)}


def heavy_errors(pred_sub: dict, persons: dict) -> dict:
    """Lỗi nặng: nhóm nhỏ của máy chứa 2 ảnh có người chính (L3) khác hẳn nhau (không chung mã)."""
    bad = []
    groups = _members(pred_sub)
    for gid, mem in groups.items():
        sets = [persons[f] for f in mem if persons.get(f)]
        if any(not (a & b) for i, a in enumerate(sets) for b in sets[i + 1:]):
            bad.append(gid)
    return {"count": len(bad), "n": len(groups), "rate": len(bad) / len(groups) if groups else None,
            "groups": sorted(bad)}


def f1b_lost_units(K, G, min_star: int = 2) -> dict:
    """Nhóm nhỏ/chuỗi L2 có ảnh ≥ ★★ trong U nhưng không còn ảnh nào trong K."""
    K = set(K)
    out = {}
    for name, m in (("subgroups", G["sub"]), ("series", G["series"])):
        tot = lost = 0
        for _c, mem in _members(m).items():
            if not any(G["stars"].get(f, 0) >= min_star for f in mem):
                continue
            tot += 1
            lost += not K.intersection(mem)
        out[name] = {"lost": lost, "n": tot, "rate": lost / tot if tot else None}
    return out


def f1c_ratio(K, U) -> float | None:
    return len(set(K) & set(U)) / len(U) if U else None


def f1e_lost3(K, G) -> list:
    K = set(K)
    return sorted(f for f, s in G["stars"].items() if s == 3 and f not in K)


def f1g_person_loss(K, G) -> dict:
    """Chuỗi L2 có người chính (L3) mất hẳn trong K. Cặp (chuỗi, người) là 'xa' khi mọi ảnh của
    người đó trong chuỗi đều được đánh dấu far (hoặc mặt < 0,1% khung)."""
    K = set(K)
    n_series = lost_near = lost_far = 0
    lost_series = []
    for sid, mem in _members(G["series"]).items():
        by_p = {}
        for f in mem:
            for p in G["persons"].get(f, ()):
                by_p.setdefault(p, []).append(f)
        if not by_p:
            continue
        n_series += 1
        near = far = False
        for p, fs in by_p.items():
            if K.intersection(fs):
                continue
            if all(f in G["far"] for f in fs):
                far = True
            else:
                near = True
        lost_near += near
        lost_far += far and not near
        if near or far:
            lost_series.append(sid)
    return {"n": n_series, "lost_near": lost_near, "lost_far": lost_far,
            "rate": (lost_near + lost_far) / n_series if n_series else None,
            "rate_near": lost_near / n_series if n_series else None,
            "rate_far": lost_far / n_series if n_series else None, "series": sorted(lost_series)}


def filter_metrics(K, U, G) -> dict:
    b = f1b_lost_units(K, G)
    g = f1g_person_loss(K, G)
    return {"F1b_sub": b["subgroups"]["lost"], "F1b_sub_n": b["subgroups"]["n"],
            "F1b_series": b["series"]["lost"], "F1b_series_n": b["series"]["n"],
            "F1c": f1c_ratio(K, U), "F1d": m7_best(K, G), "F1e": len(f1e_lost3(K, G)),
            "F1g": g["rate"], "F1g_near": g["rate_near"], "F1g_far": g["rate_far"]}


# =================================================================== chỉ số ma trận
def mq1_pairwise(score: dict, G: dict, phase: dict | None = None) -> dict:
    """Độ chính xác theo cặp của điểm máy trên cặp cùng pha, khác sao (hoà điểm = 0,5)."""
    phase = phase or {}
    by = {}
    for f, s in G["stars"].items():
        if f in score:
            by.setdefault(phase.get(f, "_"), []).append((f, s))
    ok = n = 0.0
    for mem in by.values():
        for i, (a, sa) in enumerate(mem):
            for b, sb in mem[i + 1:]:
                if sa == sb:
                    continue
                hi, lo = (a, b) if sa > sb else (b, a)
                n += 1
                ok += 1.0 if score[hi] > score[lo] else 0.5 if score[hi] == score[lo] else 0.0
    return {"acc": ok / n if n else None, "n": int(n)}


def mq1_conflicts(score: dict, G: dict) -> dict:
    """Như M-q1 nhưng chỉ trên cặp mâu thuẫn tiêu chí (conflict_pairs)."""
    ok = n = 0.0
    for a, b, w in G["conflicts"]:
        if a not in score or b not in score:
            continue
        lo = b if w == a else a
        n += 1
        ok += 1.0 if score[w] > score[lo] else 0.5 if score[w] == score[lo] else 0.0
    return {"acc": ok / n if n else None, "n": int(n)}


def mq2_top1(score: dict, G: dict, tie=None) -> dict:
    """Top-1 trong nhóm nhỏ L2 (theo điểm máy) đúng ảnh tốt nhất L4. Phá hoà bằng tie(f)."""
    tie = tie or (lambda f: f)
    mem = _members(G["sub"])
    ok = n = 0
    for gid, b in G["best"].items():
        cand = [f for f in mem.get(gid, ()) if f in score]
        if len(cand) < 2 or b not in cand:
            continue
        top = max(cand, key=lambda f: (score[f], tie(f)))
        n += 1
        ok += top == b
    return {"acc": ok / n if n else None, "n": n}


def mq2_random(G: dict) -> dict:
    """Kỳ vọng chính xác của chọn ngẫu nhiên: trung bình 1/|nhóm|."""
    mem = _members(G["sub"])
    v = [1.0 / len(mem[g]) for g in G["best"] if len(mem.get(g, ())) >= 2]
    return {"acc": float(np.mean(v)) if v else None, "n": len(v)}


def mq3_reasons(score_parts: dict, G: dict, top_part) -> dict:
    """Bảng lý do L4 ↔ tiêu chí đóng góp lớn nhất của ảnh tốt nhất (đếm). top_part(f) -> mã."""
    tab = {}
    mem = _members(G["sub"])
    for gid, b in G["best"].items():
        if b not in score_parts or len(mem.get(gid, ())) < 2:
            continue
        crit = top_part(b)
        for r in G["reasons"].get(gid) or ["(không ghi)"]:
            tab.setdefault(r, {}).setdefault(crit, 0)
            tab[r][crit] += 1
    return tab


# =================================================================== tiện ích thống kê
def wilson(wins: int, n: int, z: float = 1.96) -> tuple:
    """KTC Wilson cho tỉ lệ thắng (M9)."""
    if n == 0:
        return (None, None, None)
    p = wins / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def weighted_kappa(a: dict, b: dict, k: int = 4) -> float | None:
    """Cohen κ trọng số bậc hai giữa 2 lần chấm L1 (khoá chung)."""
    keys = [f for f in a if f in b]
    if not keys:
        return None
    O = np.zeros((k, k))
    for f in keys:
        O[a[f], b[f]] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)], float) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    den = (W * E).sum()
    return float(1 - (W * O).sum() / den) if den else None


def ns_for(u: int) -> list:
    ns = sorted({max(1, round(p * u)) for p in N_PCTS} | {n for n in N_ABS if n <= u})
    return ns


# =================================================================== baseline (khoá = id nội dung)
def baseline_topq(q: dict, tie=None) -> list:
    tie = tie or (lambda f: f)
    return sorted(q, key=lambda f: (-q[f], tie(f)))


def baseline_mmr(q: dict, emb: dict, lam: float = 0.7, tie=None) -> list:
    """MMR trên CLS: argmax λ·q − (1−λ)·max cos với ảnh đã chọn."""
    tie = tie or (lambda f: f)
    keys = sorted(q, key=lambda f: (-q[f], tie(f)))
    if not keys:
        return []
    E = np.stack([emb[f] if emb.get(f) is not None else np.zeros(384, np.float32) for f in keys])
    Q = np.array([q[f] for f in keys])
    maxsim = np.full(len(keys), -np.inf)
    left = np.ones(len(keys), bool)
    out = []
    for _ in range(len(keys)):
        red = np.where(np.isinf(maxsim), 0.0, maxsim)
        val = np.where(left, lam * Q - (1 - lam) * red, -np.inf)
        j = int(np.argmax(val))          # hoà -> chỉ số nhỏ nhất = thứ tự (q giảm, tie)
        out.append(keys[j])
        left[j] = False
        maxsim = np.maximum(maxsim, E @ E[j])
    return out


def baseline_random_strat(series_of: dict, seed: int) -> list:
    """Ngẫu nhiên phân tầng theo chuỗi máy: vòng lần lượt qua chuỗi (thứ tự ngẫu nhiên), ảnh ngẫu nhiên."""
    rng = random.Random(seed)
    groups = {}
    for f in sorted(series_of):
        groups.setdefault(series_of[f], []).append(f)
    lists = [groups[s] for s in sorted(groups)]
    for L in lists:
        rng.shuffle(L)
    rng.shuffle(lists)
    out, r = [], 0
    while any(r < len(L) for L in lists):
        out += [L[r] for L in lists if r < len(L)]
        r += 1
    return out


def baseline_oracle(G: dict, q: dict, tie=None) -> list:
    """Oracle chuỗi L2 + q: mỗi vòng, mỗi chuỗi L2 (imp giảm, q tốt nhất giảm) góp ảnh q cao kế tiếp."""
    tie = tie or (lambda f: f)
    groups = {}
    for f, sid in G["series"].items():
        if f in q:
            groups.setdefault(sid, []).append(f)
    for L in groups.values():
        L.sort(key=lambda f: (-q[f], tie(f)))
    sids = sorted(groups, key=lambda s: (-G["imp"].get(s, 2), -q[groups[s][0]], tie(groups[s][0])))
    out, r = [], 0
    while any(r < len(groups[s]) for s in sids):
        out += [groups[s][r] for s in sids if r < len(groups[s])]
        r += 1
    seen = set(out)
    return out + [f for f in baseline_topq(q, tie) if f not in seen]


# =================================================================== bootstrap (theo album, trong album theo chuỗi)
def resample_album(G: dict, sets: dict, rng: random.Random) -> tuple[dict, dict]:
    """Lấy lại chuỗi L2 có hoàn lại; ảnh nhân bản đổi khoá thành 'f#k'. sets: {tên: list khoá}
    (thứ tự giữ nguyên). Ảnh ngoài mọi chuỗi L2 bị bỏ."""
    mem = _members(G["series"])
    sids = sorted(mem)
    pick = [rng.choice(sids) for _ in sids] if sids else []
    H = {"stars": {}, "series": {}, "sub": {}, "imp": {}, "sub_series": {}, "best": {}, "reasons": {},
         "persons": {}, "far": set(), "conflicts": [], "pick": [], "missing": 0}
    copies = {}
    for k, sid in enumerate(pick):
        nsid = f"{sid}#{k}"
        H["imp"][nsid] = G["imp"].get(sid, 2)
        for f in mem[sid]:
            nf = f"{f}#{k}"
            copies.setdefault(f, []).append(nf)
            if f in G["stars"]:
                H["stars"][nf] = G["stars"][f]
            H["series"][nf] = nsid
            gid = f"{G['sub'][f]}#{k}"
            H["sub"][nf] = gid
            H["sub_series"][gid] = nsid
            if G["best"].get(G["sub"][f]) == f:
                H["best"][gid] = nf
                H["reasons"][gid] = G["reasons"].get(G["sub"][f], [])
            if f in G["persons"]:
                H["persons"][nf] = G["persons"][f]
            if f in G["far"]:
                H["far"].add(nf)
    out = {name: [nf for f in L for nf in copies.get(f, ())] for name, L in sets.items()}
    return H, out


def bootstrap(albums: list, stat, B: int = 500, seed: int = 0) -> dict:
    """albums: [(G, sets)]; stat(G, sets) -> {mã: số|None}. Trả {mã: (trung bình gốc, thấp, cao)}."""
    rng = random.Random(seed)
    base = [stat(G, s) for G, s in albums]
    keys = sorted({k for b in base for k in b})

    def mean(rows, k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return float(np.mean(v)) if v else None

    draws = {k: [] for k in keys}
    for _ in range(B):
        rows = []
        for _a in albums:
            G, s = albums[rng.randrange(len(albums))]
            H, s2 = resample_album(G, s, rng)
            rows.append(stat(H, s2))
        for k in keys:
            m = mean(rows, k)
            if m is not None:
                draws[k].append(m)
    out = {}
    for k in keys:
        d = draws[k]
        lo, hi = (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))) if d else (None, None)
        out[k] = (mean(base, k), lo, hi)
    return out


# =================================================================== chạy engine
class EngineMissing(RuntimeError):
    pass


def engine():
    """Các hàm engine theo CONTRACT.md; thiếu module -> EngineMissing (báo rõ)."""
    from types import SimpleNamespace
    missing, mods = [], {}
    for name in ("ids", "subjects", "person", "phase", "structure", "score", "filter", "topn"):
        try:
            mods[name] = __import__(f"culler.engine.stage2.{name}", fromlist=[name])
        except ImportError as e:
            missing.append(f"{name} ({e})")
    if missing:
        raise EngineMissing("Engine tầng 2 chưa đủ: thiếu " + ", ".join(missing))
    m = mods
    return SimpleNamespace(load_params=m["ids"].load_params, main_subjects=m["subjects"].main_subjects,
                           compute_person_feats=m["person"].compute_person_feats,
                           phase_labels=m["phase"].phase_labels, build_structure=m["structure"].build_structure,
                           evaluate=m["score"].evaluate, select_level=m["filter"].select_level,
                           rank_topn=m["topn"].rank_topn)


def run_engine(folder: Path, workers: int | None = None) -> dict:
    from culler.app.stage2_io import load_inputs, stage2_dir
    eng = engine()
    params = eng.load_params()
    items, files, _fp, _missing = load_inputs(folder)
    subj = {it["id"]: eng.main_subjects(it["feat"], params) for it in items}
    pfeat = eng.compute_person_feats(items, files, stage2_dir(folder), workers, params=params, subj=subj)
    phase = eng.phase_labels(items, params, pfeat)
    S = eng.build_structure(items, subj, pfeat, phase, params)
    E = eng.evaluate(items, subj, pfeat, S, phase, params)
    keep = {lv: list(eng.select_level(S, E, params, lv)["keep"]) for lv in LEVELS}
    order = list(eng.rank_topn(S, E, params, (), (), {"n": len(items)})["order"])
    return {"items": items, "files": files, "subj": subj, "phase": phase, "S": S, "E": E, "keep": keep,
            "order": order, "params": params}


def subject_size(feat: dict) -> float:
    """Baseline 'chủ thể to nhất': diện tích mặt lớn nhất, nếu không có thì hộp dáng lớn nhất."""
    best = max((f.get("area") or 0.0 for f in feat.get("faces") or []), default=0.0)
    if best:
        return float(best)
    for p in feat.get("poses") or []:
        b = p.get("box")
        if b and len(b) == 4:
            best = max(best, abs(b[2] - b[0]) * abs(b[3] - b[1]))
    return float(best) * 0.01   # thân thấp hơn mặt


def _r(x, nd=3):
    return None if x is None else round(float(x), nd)


def evaluate_album(folder: Path, labels: dict, *, seeds: int = 10, workers: int | None = None,
                   run=None) -> dict:
    """Mọi chỉ số + baseline cho 1 album. Trả báo cáo (dict) và dữ liệu cho bootstrap."""
    from culler.app.stage2_labels import album_index
    idx = album_index(folder)
    run = run or run_engine(folder, workers)
    E, S = run["E"], run["S"]
    U = [it["id"] for it in run["items"]]
    G = gold_from_labels(labels, rename=idx["by_name"])
    name = idx["name"]
    phash = {it["id"]: it["phash"] for it in run["items"]}
    tie = lambda i: (phash.get(i, ""), i)   # noqa: E731
    q01 = {i: float(E[i]["q01"]) for i in U if i in E}
    q_sub = {i: float(E[i].get("q_sub", E[i]["q01"])) for i in U if i in E}
    emb = {it["id"]: it["emb"] for it in run["items"]}
    m_series = {i: v["series"] for i, v in S["item"].items()}
    m_sub = {i: v["subgroup"] for i, v in S["item"].items()}
    phase = run["phase"]
    rep = {"album_hash": idx["hash"], "U": len(U), "labeled": {
        "stars": len(G["stars"]), "series": len(set(G["series"].values())), "subgroups": len(G["sub_series"]),
        "persons": len({p for c in G["persons"].values() for p in c}), "best": len(G["best"]),
        "conflicts": len(G["conflicts"]), "missing_names": G["missing"]}}

    # ---- chọn N
    methods = {"máy": run["order"], "Top-Q": baseline_topq(q01, tie), "MMR-CLS": baseline_mmr(q01, emb, tie=tie),
               "oracle-L2+q": baseline_oracle(G, q01, tie)}
    rand_orders = [baseline_random_strat(m_series, s) for s in range(seeds)]
    topn = {}
    for n in ns_for(len(U)):
        row = {m: topn_metrics(o, n, G, phase) for m, o in methods.items()}
        rr = [topn_metrics(o, n, G, phase) for o in rand_orders]
        row["ngẫu nhiên-phân tầng"] = {k: (None if any(r[k] is None for r in rr) else float(np.mean([r[k] for r in rr])))
                                     for k in rr[0]}
        topn[n] = row
    rep["topn"] = topn
    if G["pick"]:
        rep["L5_overlap"] = {n: len(set(run["order"][:n]) & set(G["pick"])) / len(G["pick"])
                             for n in [len(G["pick"])] if n <= len(U)}

    # ---- lọc mạnh
    rep["F1a"] = {"series": bcubed(m_series, G["series"]), "subgroups": bcubed(m_sub, G["sub"]),
                  "heavy": heavy_errors(m_sub, G["persons"])}
    rep["filter"] = {lv: filter_metrics(run["keep"][lv], U, G) for lv in LEVELS}
    rep["consistency"] = {lv: len(set(run["order"][:len(run["keep"][lv])]) & set(run["keep"][lv]))
                          / max(1, len(run["keep"][lv])) for lv in LEVELS}

    # ---- ma trận
    size = {i: subject_size(it["feat"]) for i, it in ((it["id"], it) for it in run["items"])}
    rep["matrix"] = {"Mq1": mq1_pairwise(q01, G, phase), "Mq1_conflict": mq1_conflicts(q01, G),
                     "Mq2": mq2_top1(q_sub, G, tie), "Mq2_random": mq2_random(G),
                     "Mq2_biggest": mq2_top1(size, G, tie)}

    def top_part(i):
        parts = E[i].get("parts_sub") or E[i].get("parts") or {}
        return max(parts, key=lambda k: parts[k]) if parts else "-"
    rep["matrix"]["Mq3"] = mq3_reasons(E, G, top_part)

    # ---- danh sách lỗi (chỉ tên file + mã danh mục), chỉ in ở dev
    lv2 = run["keep"][2]
    rep["errors"] = {
        "F1e_mất_3sao_mức2": [name[i] for i in f1e_lost3(lv2, G)],
        "F1g_chuỗi_mất_người_mức2": f1g_person_loss(lv2, G)["series"],
        "F1a_lỗi_nặng": [[name[i] for i in sorted(_members(m_sub)[g])] for g in rep["F1a"]["heavy"]["groups"]],
        "M4_ảnh_loại_trong_top40%": [name[i] for i in run["order"][:round(0.4 * len(U))] if G["stars"].get(i) == 0],
    }
    rep["_boot"] = (G, {"máy": run["order"], "Top-Q": methods["Top-Q"], **{f"K{lv}": run["keep"][lv] for lv in LEVELS}},
                    {"q_sub": q_sub, "size": size})
    return rep


def boot_stat(G, sets, n_frac=0.4):
    """Chỉ số chính dùng cho KTC (tính lại được trên album lấy mẫu lại)."""
    out = {}
    lab = G["series"]                 # chỉ ảnh có nhãn L2 (giống album đã lấy mẫu lại)
    n = max(1, round(n_frac * len(lab)))
    for m in ("máy", "Top-Q"):
        S = [f for f in sets[m] if f in lab][:n]
        out[f"{m} M1@40%"] = m1_series_coverage(S, G)
        out[f"{m} M2@40%"] = m2_keep3(S, G, n)
        out[f"{m} M4@40%"] = m4_rejects(S, G)
        out[f"{m} M5max@40%"] = m5_persons(S, G)["max_share"]
        out[f"{m} M7@40%"] = m7_best(S, G)
    if out["máy M1@40%"] is not None and out["Top-Q M1@40%"] is not None:
        out["A5 ΔM1 máy−TopQ@40%"] = out["máy M1@40%"] - out["Top-Q M1@40%"]
    for lv in LEVELS:
        K = [f for f in sets[f"K{lv}"] if f in lab]
        out[f"mức {lv} F1-e"] = len(f1e_lost3(K, G))
        out[f"mức {lv} F1-g"] = f1g_person_loss(K, G)["rate"]
        b = f1b_lost_units(K, G)["subgroups"]
        out[f"mức {lv} F1-b nhóm nhỏ"] = b["rate"]
    return out


# =================================================================== in bảng
TOPN_COLS = ("M1", "M2", "M3", "M3_ndcg", "M4", "M5_cov", "M5_max", "M5_gini", "M6", "M7", "M8")
FILT_COLS = ("F1c", "F1b_sub", "F1b_series", "F1d", "F1e", "F1g", "F1g_near", "F1g_far")


def _fmt(v):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def print_album(rep: dict, out=print):
    out(f"\n=== Album {rep.get('code') or rep['album_hash']} · |U| = {rep['U']} · nhãn: {rep['labeled']}")
    out("\n-- Chọn N (M9 ưa thích mù, M10 công sửa: cần người, xem ghi chú cuối)")
    out("N".ljust(6) + "phương pháp".ljust(22) + "".join(c.rjust(9) for c in TOPN_COLS))
    for n, row in rep["topn"].items():
        for m, v in row.items():
            out(str(n).ljust(6) + m.ljust(22) + "".join(_fmt(_r(v[c])).rjust(9) for c in TOPN_COLS))
    a = rep["F1a"]
    out("\n-- Lọc mạnh")
    out(f"F1-a chuỗi P/R/F1 = {_fmt(_r(a['series']['P']))}/{_fmt(_r(a['series']['R']))}/{_fmt(_r(a['series']['F1']))}; "
        f"nhóm nhỏ = {_fmt(_r(a['subgroups']['P']))}/{_fmt(_r(a['subgroups']['R']))}/{_fmt(_r(a['subgroups']['F1']))}; "
        f"lỗi nặng {a['heavy']['count']}/{a['heavy']['n']} nhóm nhỏ máy")
    out("mức".ljust(6) + "".join(c.rjust(11) for c in FILT_COLS) + "  nhất-quán§7.7")
    for lv, v in rep["filter"].items():
        out(str(lv).ljust(6) + "".join(_fmt(_r(v[c])).rjust(11) for c in FILT_COLS)
            + f"  {_fmt(_r(rep['consistency'][lv]))}")
    m = rep["matrix"]
    out("\n-- Ma trận")
    out(f"M-q1 (cùng pha, khác sao) = {_fmt(_r(m['Mq1']['acc']))} trên {m['Mq1']['n']} cặp; "
        f"cặp mâu thuẫn = {_fmt(_r(m['Mq1_conflict']['acc']))} trên {m['Mq1_conflict']['n']}")
    out(f"M-q2 top-1 trong nhóm nhỏ: máy {_fmt(_r(m['Mq2']['acc']))} · ngẫu nhiên {_fmt(_r(m['Mq2_random']['acc']))} · "
        f"chủ thể to nhất {_fmt(_r(m['Mq2_biggest']['acc']))} (n = {m['Mq2']['n']})")
    if m.get("Mq3"):
        out("M-q3 lý do L4 -> tiêu chí đóng góp lớn nhất: " + json.dumps(m["Mq3"], ensure_ascii=False))
    out("\n-- Danh sách lỗi (tên file / mã)")
    for k, v in rep["errors"].items():
        out(f"{k}: {len(v)} {v[:20]}")


def print_totals(reports: list, boot: dict, out=print):
    out(f"\n=== Tổng {len(reports)} album · KTC 95% bootstrap theo album (trong album theo chuỗi L2)")
    for k, (m, lo, hi) in boot.items():
        out(f"{k.ljust(28)} {_fmt(_r(m))}  [{_fmt(_r(lo))}; {_fmt(_r(hi))}]")
    out("\nM9 (ưa thích mù, quyết định) và M10 (công sửa) cần người dùng: dùng wilson(thắng, tổng) cho KTC.")


# =================================================================== CLI
def resolve_album(folder: Path, labels_path: str | None, split: str, allow_lock: bool = False):
    from culler.app import stage2_labels as SL
    idx = SL.album_index(folder, with_feats=False)
    reg = SL.find_album(idx["hash"], idx["ids"])
    role = reg.get("role") if reg else None
    if role == "lock" and not allow_lock:
        raise SystemExit("Album này là album KHOÁ: chỉ chạy được qua tools/stage2_lockbox.py run --release.")
    if not allow_lock:
        if split == "val" and role != "val":
            raise SystemExit(f"--split val chỉ nhận album đã đăng ký vai trò val (album này: {role or 'chưa đăng ký'}).")
        if split == "dev" and role not in (None, "dev"):
            raise SystemExit(f"--split dev chỉ nhận album dev (album này: {role}).")
    p = Path(labels_path) if labels_path else SL.label_file(idx["hash"])
    lab = SL.load_labels(p)
    if lab is None:
        raise SystemExit(f"Không đọc được nhãn: {p}")
    return lab, (reg or {}).get("code") or "", p


def main(argv=None):
    ap = argparse.ArgumentParser(description="Đánh giá tầng 2 (SPEC §12)")
    ap.add_argument("albums", nargs="+", type=Path)
    ap.add_argument("--split", choices=("dev", "val"), required=True)
    ap.add_argument("--labels", action="append", default=[], help="file nhãn, theo thứ tự album")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=10, help="số lần lặp baseline ngẫu nhiên")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--json", type=Path, help="ghi báo cáo JSON (để ngoài repo)")
    a = ap.parse_args(argv)
    return run_eval(a.albums, a.split, a.labels, boot=a.boot, seeds=a.seeds, workers=a.workers, json_out=a.json)


def run_eval(albums, split, labels=(), *, boot=500, seeds=10, workers=None, json_out=None, allow_lock=False,
             out=print) -> dict:
    reports = []
    for k, folder in enumerate(albums):
        lab, code, _p = resolve_album(folder, labels[k] if k < len(labels) else None, split, allow_lock)
        try:
            rep = evaluate_album(folder, lab, seeds=seeds, workers=workers)
        except EngineMissing as e:
            raise SystemExit(str(e))
        rep["code"] = code
        reports.append(rep)
        if split == "dev":
            print_album(rep, out)
    bs = bootstrap([(r["_boot"][0], r["_boot"][1]) for r in reports], boot_stat, B=boot)
    print_totals(reports, bs, out)
    result = {"split": split, "totals": {k: list(v) for k, v in bs.items()}}
    if split == "dev":
        result["albums"] = [{k: v for k, v in r.items() if k != "_boot"} for r in reports]
    if json_out:
        Path(json_out).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
