"""Sinh S (cấu trúc) và E (điểm) tổng hợp đúng định dạng CONTRACT (có seed) cho test bộ chọn tầng 2.

Không dùng ảnh thật. Id/phash là chuỗi hex ngẫu nhiên theo seed.
"""
from __future__ import annotations

import random

import numpy as np

from culler.engine.stage2.ids import rank01

FAULT_TXT = "mờ hơn hẳn ảnh cùng nhóm"


def _hex(rng, n):
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


def make_synth(n=120, seed=0, p_fault=0.1, p_reject=0.04, p_manual=0.03, cross_pairs=2):
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    ids = sorted({_hex(rng, 20) for _ in range(n)})
    while len(ids) < n:
        ids = sorted(set(ids) | {_hex(rng, 20)})
    rng.shuffle(ids)                              # gán ngẫu nhiên vào chuỗi
    n_pool = max(2, n // 10)
    persons_pool = [f"p{k}" for k in range(n_pool)]
    phases = [f"h{k}" for k in range(5)]

    item, subgroups, series, persons = {}, {}, {}, {}
    pairs, cannot = {}, []
    pos, sidx = 0, 0
    while pos < len(ids):
        sid = f"s{sidx}"
        sidx += 1
        k = rng.choice([1, 1, 2, 2, 3, 4, 5, 7])
        npers = rng.choice([0, 1, 1, 1, 2])
        pers = sorted(rng.sample(persons_pool, npers))
        ph = rng.choice(phases)
        gids, members_all = [], []
        for g in range(k):
            if pos >= len(ids):
                break
            gid = f"{sid}.g{g}"
            m = rng.choice([1, 1, 2, 3, 4])
            mem = ids[pos:pos + m]
            pos += len(mem)
            orient = rng.choice(["ngang", "ngang", "dọc"])
            for i in mem:
                ip = list(pers)
                if len(ip) == 2 and rng.random() < 0.3:
                    ip = [rng.choice(ip)]
                item[i] = {"series": sid, "subgroup": gid, "persons": ip,
                           "phash": _hex(rng, 16), "orient": orient,
                           "stage1_manual": rng.random() < p_manual, "phase": ph}
                for p in ip:
                    persons.setdefault(p, []).append(i)
            subgroups[gid] = {"series": sid, "members": sorted(mem)}
            gids.append(gid)
            members_all.append(mem)
        # cặp trong nhóm nhỏ / trong chuỗi
        flat = [i for mem in members_all for i in mem]
        for a_i in range(len(flat)):
            for b_i in range(a_i + 1, len(flat)):
                a, b = flat[a_i], flat[b_i]
                same = item[a]["subgroup"] == item[b]["subgroup"]
                if same:
                    v = [round(rng.uniform(0.5, 1.0), 3), round(rng.uniform(0.6, 1.0), 3)]
                elif rng.random() < 0.7:
                    v = [round(rng.uniform(0.0, 0.4), 3), round(rng.uniform(0.25, 0.9), 3)]
                else:
                    continue
                pairs["|".join(sorted((a, b)))] = v
        weak, frags, cur = [], [], [gids[0]] if gids else []
        for g1, g2 in zip(gids, gids[1:]):
            if rng.random() < 0.3:
                weak.append([g1, g2, round(rng.uniform(0.2, 0.5), 3)])
                frags.append(cur)
                cur = [g2]
            else:
                cur.append(g2)
        if cur:
            frags.append(cur)
        series[sid] = {"subgroups": gids, "persons": pers, "confidence": round(rng.uniform(0.5, 1), 3),
                       "weak_links": weak, "fragments": frags}
    all_ids = sorted(item)
    for _ in range(cross_pairs * len(all_ids) // 2):
        a, b = rng.sample(all_ids, 2)
        if item[a]["series"] == item[b]["series"]:
            continue
        key = "|".join(sorted((a, b)))
        if rng.random() < 0.15:
            pairs[key] = [0.0, 0.0]
            cannot.append(key)
        else:
            pairs[key] = [round(rng.uniform(0.0, 0.3), 3), round(rng.uniform(0.1, 0.75), 3)]
    nb = {i: [] for i in all_ids}
    for key, (ps, pq) in pairs.items():
        a, b = key.split("|")
        nb[a].append([b, ps, pq])
        nb[b].append([a, ps, pq])
    for i in nb:
        nb[i].sort(key=lambda t: (-t[2], item[t[0]]["phash"], t[0]))
        nb[i] = nb[i][:40]
    S = {"series": series, "subgroups": subgroups, "persons": {p: sorted(v) for p, v in persons.items()},
         "item": item, "pairs": pairs, "cannot": sorted(set(cannot)), "neighbors": nb,
         "phase": {i: item[i]["phase"] for i in all_ids}}

    # ----- E
    q = {i: float(nrng.normal()) for i in all_ids}
    qv = rank01([q[i] for i in all_ids])
    E = {}
    fault = {i: rng.random() < p_fault for i in all_ids}
    reject = {i: rng.random() < p_reject for i in all_ids}
    for i, v in zip(all_ids, qv):
        parts = {m: round(rng.uniform(-0.3, 0.6), 3) for m in ("size", "face", "expr", "sharp", "aes")}
        E[i] = {"kind": "người", "q": q[i], "q01": float(round(v, 6)), "q_sub": q[i], "parts": parts,
                "parts_sub": dict(parts), "crit": {m: round(rng.uniform(0, 1), 3) for m in ("size", "sharp")},
                "faults": [FAULT_TXT] if fault[i] else [], "reject": "chụp nhầm" if reject[i] else None,
                "tier": None, "close": False, "drop": None}
    for gid, g in subgroups.items():
        mem = sorted(g["members"], key=lambda i: (bool(E[i]["faults"]), -E[i]["q"], item[i]["phash"], i))
        m = len(mem)
        for r, i in enumerate(mem):
            E[i]["rank_in_subgroup"] = r
            E[i]["r_sub"] = 0.0 if m == 1 else -r / (m - 1)
        has_clean = any(not E[i]["faults"] and not E[i]["reject"] for i in mem)
        for i in mem:
            if E[i]["reject"]:
                E[i]["tier"] = "R2"
            elif E[i]["faults"] and has_clean:
                E[i]["tier"] = "R1"
    for sid, sv in series.items():
        mem = [i for g in sv["subgroups"] for i in subgroups[g]["members"]]
        if len(mem) == 1 and sv["persons"] and (E[mem[0]]["faults"] or E[mem[0]]["reject"]):
            E[mem[0]]["tier"] = "R3"
            E[mem[0]]["reject"] = None
    return S, E


def relabel(S, E, mapping):
    """Đổi id bằng phép hoán vị nhất quán (giữ phash, cấu trúc)."""
    m = lambda i: mapping.get(i, i)
    pk = lambda key: "|".join(sorted(m(x) for x in key.split("|")))
    S2 = {"series": S["series"],
          "subgroups": {g: {"series": v["series"], "members": sorted(m(i) for i in v["members"])}
                        for g, v in S["subgroups"].items()},
          "persons": {p: sorted(m(i) for i in v) for p, v in S["persons"].items()},
          "item": {m(i): v for i, v in S["item"].items()},
          "pairs": {pk(k): v for k, v in S["pairs"].items()},
          "cannot": sorted(pk(k) for k in S["cannot"]),
          "neighbors": {m(i): [[m(j), a, b] for j, a, b in v] for i, v in S["neighbors"].items()},
          "phase": {m(i): h for i, h in S["phase"].items()}}
    E2 = {m(i): v for i, v in E.items()}
    return S2, E2


def shuffle_dicts(S, E, seed=1):
    """Đảo thứ tự chèn của mọi dict/list không mang nghĩa thứ tự."""
    rng = random.Random(seed)

    def sh(d):
        ks = list(d.keys())
        rng.shuffle(ks)
        return {k: d[k] for k in ks}

    S2 = dict(S)
    S2["item"] = sh(S["item"])
    S2["pairs"] = sh(S["pairs"])
    S2["subgroups"] = sh(S["subgroups"])
    S2["series"] = sh({k: dict(v, subgroups=rng.sample(v["subgroups"], len(v["subgroups"])))
                       for k, v in S["series"].items()})
    S2["persons"] = sh(S["persons"])
    S2["phase"] = sh(S["phase"])
    c = list(S["cannot"])
    rng.shuffle(c)
    S2["cannot"] = c
    return S2, sh(E)
