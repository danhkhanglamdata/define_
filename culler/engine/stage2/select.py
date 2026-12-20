"""Tầng 2 — bộ máy chọn chung `rank_album` (SPEC §7.2–7.3, Q8: một hàm, hai cách dừng).

G(S) = Σ q*(j) − Σ pen_R3(j)
     + λ·[ w_seq·Σ_mảnh imp(c)·φ(|S∩c|) + w_sub·Σ_nhóm φ(|S∩g|) + w_per·Σ_p φ_p(S)
           + w_pha·Σ_h imp(h)·ψ_h(|S∩h|) + w_ori·Σ_(nhóm, hướng) φ(|S∩·|) ]
     + λ_fl·(1/|U|)·Σ_{i∈U} max_{j∈S} sim(i, j)

- Lọc mạnh (§6): scope = một chuỗi, budget = ngân sách chuỗi.
- Top-N (§7): scope = cả album, không budget; Top-N = order[:N] (lồng nhau).

Bất biến thứ tự (R1): mọi phép lặp đi theo chỉ số nội bộ = vị trí trong danh sách id sắp theo
tie_key (phash, id); tổng số thực luôn cộng theo cùng thứ tự; ΔG làm tròn 1e-9 trước khi so sánh.
Phá hoà: (ΔG giảm, q01 giảm, tie_key tăng).

Luật thứ tự: trong mỗi nhóm nhỏ, ảnh hạng r chỉ là ứng viên khi mọi ảnh hạng nhỏ hơn (trong tập
ứng viên) đã được chọn. Cổng: ảnh tier R1/R2 chỉ được xét khi mọi ảnh khác đã chọn.

Lazy greedy đúng y hệt greedy thường vì: (1) mọi thành phần ΔG(j|S) không tăng khi S lớn lên
(G submodular), nên ΔG cũ là cận trên; (2) tập ứng viên chỉ THÊM phần tử (khi ảnh hạng r−1 được
chọn) — phần tử mới vào đống với ΔG tính tươi; không phần tử nào rời tập ứng viên trừ khi được chọn;
(3) đống so khoá đầy đủ (−ΔG, −q01, chỉ số) nên phá hoà giống hệt.
"""
from __future__ import annotations

import heapq
import math

UNITS_ALL = ("series", "subgroup", "person", "phase", "orient", "fl")
UNITS_FILTER = ("subgroup", "person", "orient")
GATED = ("R1", "R2")
ROUND = 9

# tên thành phần ΔG (khoá trong "why")
COMP = ("quality", "series", "subgroup", "person", "phase", "orient", "fl")


# ----------------------------------------------------------------------------- truy cập S/E
def _sitem(S, i):
    return (S.get("item") or {}).get(i) or {}


def _get(S, E, i, key, default=None):
    """Tìm trường phụ trợ ở S["item"][i], rồi E[i], rồi E[i]["crit"] (định dạng chưa chốt)."""
    v = _sitem(S, i).get(key)
    if v is None:
        e = E.get(i) or {}
        v = e.get(key)
        if v is None:
            v = (e.get("crit") or {}).get(key)
    return default if v is None else v


def phash_of(S, E, i):
    return str(_get(S, E, i, "phash", "") or "")


def phase_of(S, E, i):
    ph = S.get("phase")
    if isinstance(ph, dict) and i in ph:
        return ph[i]
    return _get(S, E, i, "phase", None)


def orient_of(S, E, i):
    """'ngang' nếu width > height, 'dọc' nếu ngược lại, '?' nếu không biết."""
    o = _get(S, E, i, "orient", None)
    if o in ("ngang", "dọc"):
        return o
    w = _get(S, E, i, "width", None)
    h = _get(S, E, i, "height", None)
    if w is None or h is None:
        return "?"
    return "ngang" if float(w) > float(h) else "dọc"


def is_manual(S, E, i):
    return bool(_get(S, E, i, "stage1_manual", False))


def tier_of(E, i):
    return (E.get(i) or {}).get("tier")


def is_bad(E, i):
    """'Ảnh lỗi' cho imp(·): tier R1/R2 (R3 là ngoại lệ ảnh duy nhất của chuỗi, vẫn tính)."""
    return tier_of(E, i) in GATED


def pair_key(a, b):
    return f"{a}|{b}" if a < b else f"{b}|{a}"


def pair_p(S, a, b):
    v = (S.get("pairs") or {}).get(pair_key(a, b))
    if not v:
        return 0.0, 0.0
    return float(v[0]), float(v[1])


def _phi_table(kind, n):
    t = [0.0] * (n + 2)
    for k in range(1, n + 2):
        t[k] = 1.0 / (k * k) if kind == "inv_sq" else 1.0 / k
    return t


# ----------------------------------------------------------------------------- ngữ cảnh album
class Ctx:
    """Tiền xử lý một lần cho (S, E, params); dùng lại cho nhiều lần gọi rank_album."""

    def __init__(self, S, E, params):
        self.S, self.E, self.params = S, E, params
        ids = list(E.keys())
        for i in (S.get("item") or {}):
            if i not in E:
                ids.append(i)
        ids = sorted(set(ids), key=lambda i: (phash_of(S, E, i), i))
        self.ids = ids
        self.ix = {i: k for k, i in enumerate(ids)}
        n = len(ids)
        self.n = n
        e = lambda i: E.get(i) or {}
        self.q01 = [float(e(i).get("q01") or 0.0) for i in ids]
        self.r_sub = [float(e(i).get("r_sub") or 0.0) for i in ids]
        self.rank = [int(e(i).get("rank_in_subgroup") or 0) for i in ids]
        self.tier = [e(i).get("tier") for i in ids]
        self.manual = [is_manual(S, E, i) for i in ids]
        self.bad = [t in GATED for t in self.tier]
        si = [_sitem(S, i) for i in ids]
        self.sid = [s.get("series") for s in si]
        self.gid = [s.get("subgroup") for s in si]
        self.persons = [tuple(sorted(s.get("persons") or ())) for s in si]
        self.phase = [phase_of(S, E, i) for i in ids]
        self.orient = [orient_of(S, E, i) for i in ids]

        # mảnh chuỗi: chuỗi cắt tại weak_links (S["series"][sid]["fragments"])
        frag_of_gid = {}
        for sid, sv in (S.get("series") or {}).items():
            frs = sv.get("fragments") or [list(sv.get("subgroups") or [])]
            for fk, fr in enumerate(sorted((sorted(f) for f in frs), key=lambda f: f[0] if f else "")):
                for g in fr:
                    frag_of_gid[g] = f"{sid}#{fk}"
        self.frag = [frag_of_gid.get(g, f"{s}#{g}") for s, g in zip(self.sid, self.gid)]

        def imp(keys):
            best = {}
            for k in range(n):
                key = keys[k]
                best.setdefault(key, None)
                if not self.bad[k]:
                    b = best[key]
                    best[key] = self.q01[k] if b is None else max(b, self.q01[k])
            return {key: (0.0 if b is None else 0.5 + 0.5 * b) for key, b in best.items()}

        self.imp_frag = imp(self.frag)
        self.imp_phase = imp(self.phase)
        psize = {}
        for h in self.phase:
            psize[h] = psize.get(h, 0) + 1
        self.phase_quota = {h: math.sqrt(c) for h, c in psize.items()}

        # sim(i, j) = max(p_sub, 0,5·p_seq), chỉ trên cạnh S["pairs"]; cặp cấm nối = 0
        cannot = set(S.get("cannot") or ())
        adj = [dict() for _ in range(n)]
        for key, v in (S.get("pairs") or {}).items():
            a, _, b = key.partition("|")
            if a not in self.ix or b not in self.ix or a == b:
                continue
            s = 0.0 if key in cannot else max(float(v[0]), 0.5 * float(v[1]))
            if s <= 0.0:
                continue
            ia, ib = self.ix[a], self.ix[b]
            adj[ia][ib] = s
            adj[ib][ia] = s
        for k in range(n):
            adj[k][k] = 1.0
        self.adj = [sorted(d.items()) for d in adj]

        # thành viên nhóm nhỏ theo hạng (rank_in_subgroup, rồi tie_key)
        mem = {}
        for k in range(n):
            mem.setdefault(self.gid[k], []).append(k)
        self.sub_members = {g: sorted(v, key=lambda k: (self.rank[k], k)) for g, v in mem.items()}
        self.phi = _phi_table(params.get("PHI", "inv_sq"), n + 2)

    def idx(self, ids):
        return [self.ix[i] for i in ids if i in self.ix]


# ----------------------------------------------------------------------------- trạng thái G
class _State:
    def __init__(self, ctx, U, units, lam, w, quality):
        self.c = ctx
        self.units = set(units)
        self.lam = lam
        self.w = w
        self.quality = quality
        self.inU = set(U)
        self.nU = max(1, len(U))
        self.cnt_frag, self.cnt_sub, self.cnt_ori, self.cnt_pha = {}, {}, {}, {}
        self.pw = {}            # người -> danh sách trọng số 1/n_j đã chọn (giảm dần)
        self.best = {}          # i -> max sim với S (facility location)

    def qstar(self, k):
        c, p = self.c, self.c.params
        pen = float(p.get("PEN_R3", 0.5)) if c.tier[k] == "R3" else 0.0
        if self.quality == "q01":
            return c.q01[k] - pen
        return (c.q01[k] + float(p.get("GAMMA", 0.1)) * c.r_sub[k]
                + float(p.get("STAGE1_BONUS", 0.1)) * (1.0 if c.manual[k] else 0.0) - pen)

    def _person_marg(self, L, wj):
        phi = self.c.phi
        pos = 0
        while pos < len(L) and L[pos] >= wj:
            pos += 1
        m = wj * phi[pos + 1]
        for t in range(pos, len(L)):        # phần tử sau bị đẩy xuống một bậc
            m += L[t] * (phi[t + 2] - phi[t + 1])
        return m

    def _psi(self, h, cnt):
        cq = self.c.phase_quota.get(h, 1.0)
        x = 1.0 + cnt / cq                   # ảnh thứ cnt+1: 1/(1 + cnt/√|h|)²
        return 1.0 / (x * x)

    def comps(self, k):
        c, w, lam, u = self.c, self.w, self.lam, self.units
        phi = c.phi
        out = [self.qstar(k), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        if "series" in u:
            f = c.frag[k]
            out[1] = lam * w["W_SEQ"] * c.imp_frag.get(f, 0.0) * phi[self.cnt_frag.get(f, 0) + 1]
        if "subgroup" in u:
            out[2] = lam * w["W_SUB"] * phi[self.cnt_sub.get(c.gid[k], 0) + 1]
        if "person" in u and c.persons[k]:
            wj = 1.0 / len(c.persons[k])
            m = 0.0
            for p in c.persons[k]:
                m += self._person_marg(self.pw.get(p, ()), wj)
            out[3] = lam * w["W_PER"] * m
        if "phase" in u and c.phase[k] is not None:
            h = c.phase[k]
            out[4] = lam * w["W_PHA"] * c.imp_phase.get(h, 0.0) * self._psi(h, self.cnt_pha.get(h, 0))
        if "orient" in u:
            key = (c.gid[k], c.orient[k])
            out[5] = lam * w["W_ORI"] * phi[self.cnt_ori.get(key, 0) + 1]
        if "fl" in u:
            s = 0.0
            best, inU = self.best, self.inU
            for i, v in c.adj[k]:
                if i in inU:
                    d = v - best.get(i, 0.0)
                    if d > 0.0:
                        s += d
            out[6] = w["LAMBDA_FL"] * s / self.nU
        return out

    def gain(self, k):
        cs = self.comps(k)
        t = 0.0
        for x in cs:
            t += x
        return round(t, ROUND), cs

    def add(self, k):
        c = self.c
        self.cnt_frag[c.frag[k]] = self.cnt_frag.get(c.frag[k], 0) + 1
        self.cnt_sub[c.gid[k]] = self.cnt_sub.get(c.gid[k], 0) + 1
        key = (c.gid[k], c.orient[k])
        self.cnt_ori[key] = self.cnt_ori.get(key, 0) + 1
        if c.phase[k] is not None:
            self.cnt_pha[c.phase[k]] = self.cnt_pha.get(c.phase[k], 0) + 1
        if c.persons[k]:
            wj = 1.0 / len(c.persons[k])
            for p in c.persons[k]:
                L = list(self.pw.get(p, ()))
                L.append(wj)
                L.sort(reverse=True)
                self.pw[p] = tuple(L)
        for i, v in c.adj[k]:
            if i in self.inU and v > self.best.get(i, 0.0):
                self.best[i] = v


def _weights(params, lam=None, units=None):
    w = {k: float(params.get(k, d)) for k, d in
         (("W_SEQ", 3.0), ("W_SUB", 1.5), ("W_PER", 1.0), ("W_PHA", 0.5), ("W_ORI", 0.3),
          ("LAMBDA_FL", 0.1))}
    return w, float(params.get("LAMBDA", 1.0) if lam is None else lam)


# ----------------------------------------------------------------------------- hàm công khai
def rank_album(cands, S, E, params, pins=(), bans=(), scope=None, budget=None,
               units=UNITS_ALL, *, lam=None, quality="qstar", ctx=None, lazy=True,
               universe=None):
    """Xếp hạng tham lam theo G(S).

    cands: tập id ứng viên (None = mọi id trong E). scope: giới hạn thêm (ví dụ một chuỗi).
    pins: vào trước (thứ tự theo G, không theo luật thứ tự/cổng). bans: bỏ hẳn.
    budget: dừng khi |order| = max(budget, số ghim). units: các thành phần phủ dùng.
    lam: ghi đè λ (thanh "cân bằng"). quality: "qstar" (Top-N) hoặc "q01" (lọc mạnh §6.2).
    universe: tập U cho facility location (mặc định = tập ứng viên sau scope, cộng ghim).
    Trả {"order": [id], "gain": {id: ΔG}, "why": {id: (thành phần, giá trị)}, "comps": {id: {..}}}.
    """
    c = ctx if ctx is not None else Ctx(S, E, params)
    base = c.ids if cands is None else [i for i in cands]
    ban = set(bans or ())
    allowed = set(c.idx(base))
    if scope is not None:
        allowed &= set(c.idx(scope))
    allowed -= set(c.idx(ban))
    pin_k = sorted(set(c.idx([p for p in (pins or ()) if p not in ban])))
    U = set(c.idx(universe)) if universe is not None else (allowed | set(pin_k))
    w, lam_v = _weights(params, lam)
    st = _State(c, U, units, lam_v, w, quality)
    limit = None if budget is None else max(int(budget), len(pin_k))

    order, gains, comps = [], {}, {}

    def take(k, g, cs):
        order.append(k)
        gains[k] = g
        comps[k] = cs
        st.add(k)

    # 1) ghim: tham lam trong tập ghim
    pend = list(pin_k)
    while pend:
        best = None
        for k in pend:
            g, cs = st.gain(k)
            key = (-g, -c.q01[k], k)
            if best is None or key < best[0]:
                best = (key, k, g, cs)
        take(best[1], best[2], best[3])
        pend.remove(best[1])

    chosen = set(order)
    rest = sorted(allowed - chosen)
    # 2) hai giai đoạn: thường, rồi R1/R2
    for gated_phase in (False, True):
        if limit is not None and len(order) >= limit:
            break
        pool = [k for k in rest if k not in chosen and (c.tier[k] in GATED) == gated_phase
                ] if not gated_phase else [k for k in rest if k not in chosen]
        if not pool:
            continue
        pool_set = set(pool)
        # hàng đợi theo nhóm nhỏ: thành viên trong pool, theo hạng
        queues = {}
        for g, mem in c.sub_members.items():
            q = [k for k in mem if k in pool_set]
            if q:
                queues[g] = q
        head = {g: 0 for g in queues}

        def frontier(g):
            q = queues[g]
            while head[g] < len(q) and q[head[g]] in chosen:
                head[g] += 1
            return q[head[g]] if head[g] < len(q) else None

        if lazy:
            _lazy(c, st, queues, frontier, chosen, take, limit, order)
        else:
            _plain(c, st, queues, frontier, chosen, take, limit, order)

    ids = c.ids
    out_order = [ids[k] for k in order]
    why = {}
    comp_d = {}
    pinset = set(pin_k)
    for k in order:
        cs = comps[k]
        d = {COMP[t]: round(cs[t], 6) for t in range(len(COMP))}
        comp_d[ids[k]] = d
        if k in pinset:
            why[ids[k]] = ("pin", round(gains[k], 6))
        else:
            t = max(range(len(COMP)), key=lambda t: (cs[t], -t))
            why[ids[k]] = (COMP[t], round(cs[t], 6))
    return {"order": out_order, "gain": {ids[k]: gains[k] for k in order}, "why": why,
            "comps": comp_d}


def _lazy(c, st, queues, frontier, chosen, take, limit, order):
    heap = []
    it = 0
    for g in sorted(queues):
        k = frontier(g)
        if k is not None:
            gv, _ = st.gain(k)
            heapq.heappush(heap, (-gv, -c.q01[k], k, it))
    while heap:
        if limit is not None and len(order) >= limit:
            return
        ng, nq, k, stamp = heap[0]
        if stamp == it:
            heapq.heappop(heap)
            gv, cs = st.gain(k)
            take(k, gv, cs)
            chosen.add(k)
            it += 1
            nk = frontier(c.gid[k])
            if nk is not None:
                gv2, _ = st.gain(nk)
                heapq.heappush(heap, (-gv2, -c.q01[nk], nk, it))
        else:
            heapq.heappop(heap)
            gv, _ = st.gain(k)
            heapq.heappush(heap, (-gv, nq, k, it))


def _plain(c, st, queues, frontier, chosen, take, limit, order):
    while True:
        if limit is not None and len(order) >= limit:
            return
        best = None
        for g in sorted(queues):
            k = frontier(g)
            if k is None:
                continue
            gv, cs = st.gain(k)
            key = (-gv, -c.q01[k], k)
            if best is None or key < best[0]:
                best = (key, k, gv, cs)
        if best is None:
            return
        take(best[1], best[2], best[3])
        chosen.add(best[1])


def delta_gain(ctx, selected, k_id, units=UNITS_ALL, lam=None, quality="qstar", universe=None):
    """ΔG(k | selected) — dùng cho ⇄ Đổi / ✕ Không lấy (không chạy lại toàn bộ)."""
    w, lam_v = _weights(ctx.params, lam)
    U = set(ctx.idx(universe)) if universe is not None else set(range(ctx.n))
    st = _State(ctx, U, units, lam_v, w, quality)
    for i in selected:
        st.add(ctx.ix[i])
    return st.gain(ctx.ix[k_id])
