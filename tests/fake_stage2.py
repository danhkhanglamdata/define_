"""Engine tầng 2 GIẢ — chỉ để test tầng app (stage2_pipeline/server/export/cli).

Đúng định dạng S / E / kết quả bộ chọn trong CONTRACT.md nhưng logic đơn giản, tất định.
Ảnh tổng hợp: feat chứa "scene" (chuỗi), "sub" (nhóm nhỏ), "person", "q" (điểm), "blur".
Dùng: `install(monkeypatch)` -> trả CALLS (đếm số lần gọi từng bước).
"""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace


def make_engine():
    calls = Counter()
    seen = {"must": [], "cannot": []}

    def load_inputs(folder, sess=None):
        from culler.app.stage2_io import load_inputs as real
        calls["load_inputs"] += 1
        return real(folder, sess)

    def load_params(overrides=None):
        p = {"version": 1, "DEFAULT_LEVEL": 2, "X": 1}
        if overrides:
            p.update(overrides)
        return p

    def main_subjects(feat, params=None):
        calls["main_subjects"] += 1
        return {"people": [feat["person"]] if feat.get("person") is not None else []}

    def compute_person_feats(items, files, cache_dir, workers=None, progress=None, params=None,
                             subj=None, timings=None):
        calls["person"] += 1
        if progress:
            progress(len(items), len(items))
        return {it["id"]: {"vecs": [], "colors": [], "body_sharp": None} for it in items}

    def phase_labels(items, params):
        calls["phase"] += 1
        return {it["id"]: f"h{it['feat']['scene'] % 2}" for it in items}

    def build_structure(items, subj, pfeat, phase, params, must_link=(), cannot_link=()):
        calls["structure"] += 1
        seen["must"], seen["cannot"] = [list(p) for p in must_link], [list(p) for p in cannot_link]
        sc = {it["id"]: it["feat"]["scene"] for it in items}
        for a, b in must_link:                       # "cùng" -> gộp chuỗi
            if a in sc and b in sc:
                old, new = sc[b], sc[a]
                for k in sc:
                    if sc[k] == old:
                        sc[k] = new
        series, subgroups, persons, item = {}, {}, {}, {}
        for it in sorted(items, key=lambda x: x["id"]):
            sid = f"s{sc[it['id']]}"
            gid = f"{sid}.g{it['feat']['sub']}"
            pids = [f"p{it['feat']['person']}"] if it["feat"].get("person") is not None else []
            s = series.setdefault(sid, {"subgroups": [], "persons": [], "confidence": 0.8,
                                        "weak_links": [], "fragments": []})
            if gid not in s["subgroups"]:
                s["subgroups"].append(gid)
            for p in pids:
                if p not in s["persons"]:
                    s["persons"].append(p)
                persons.setdefault(p, []).append(it["id"])
            subgroups.setdefault(gid, {"series": sid, "members": []})["members"].append(it["id"])
            item[it["id"]] = {"series": sid, "subgroup": gid, "persons": pids}
        for sid, s in series.items():
            if len(s["subgroups"]) > 1:
                s["weak_links"] = [[s["subgroups"][0], s["subgroups"][1], 0.4]]
            s["fragments"] = [list(s["subgroups"])]
        ids = sorted(item)
        pairs = {}
        neighbors = {i: [] for i in ids}
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                a, b = ids[x], ids[y]
                same = item[a]["subgroup"] == item[b]["subgroup"]
                p = [0.9, 0.95] if same else [0.2, 0.5 if item[a]["series"] == item[b]["series"] else 0.1]
                pairs[f"{a}|{b}"] = p
                neighbors[a].append([b] + p)
                neighbors[b].append([a] + p)
        return {"series": series, "subgroups": subgroups, "persons": persons, "item": item,
                "pairs": pairs, "cannot": ["|".join(sorted(p)) for p in cannot_link],
                "neighbors": neighbors}

    def evaluate(items, subj, pfeat, S, phase, params):
        calls["evaluate"] += 1
        E = {}
        for it in items:
            f = it["feat"]
            E[it["id"]] = {"kind": "người" if f.get("person") is not None else "cảnh",
                           "q": f["q"], "q01": f["q"], "q_sub": f["q"],
                           "parts": {"size": round(f["q"] - 0.5, 3), "sharp": -0.2 if f.get("blur") else 0.1},
                           "parts_sub": {"size": f["q"]}, "crit": {}, "rank_in_subgroup": 0, "r_sub": 0.0,
                           "drop": None, "faults": ["mờ hơn hẳn ảnh cùng nhóm"] if f.get("blur") else [],
                           "reject": "ảnh lỗi" if f.get("reject") else None,
                           "tier": "R1" if f.get("reject") else None, "close": bool(f.get("close"))}
        for gid, g in S["subgroups"].items():
            for r, cid in enumerate(sorted(g["members"], key=lambda i: (-E[i]["q"], i))):
                E[cid]["rank_in_subgroup"] = r
        return E

    def _best(S, E, members):
        return sorted(members, key=lambda i: (-E[i]["q"], i))

    def select_level(S, E, params, level, drop_rejects=False, overrides=None):
        calls["select_level"] += 1
        keep, dec = [], {}
        for sid, s in S["series"].items():
            reps = [_best(S, E, S["subgroups"][g]["members"])[0] for g in s["subgroups"]]
            reps = _best(S, E, reps)
            k = {1: len(reps), 2: max(1, (len(reps) + 1) // 2), 3: 1}[level]
            chosen = reps[:k]
            if drop_rejects:
                chosen = [c for c in chosen if not E[c]["reject"]]
            keep += chosen
            for g in s["subgroups"]:
                for cid in S["subgroups"][g]["members"]:
                    if cid in chosen:
                        dec[cid] = {"keep": True, "reason": "Ảnh đẹp nhất của nhóm nhỏ"}
                    else:
                        rb = _best(S, E, S["subgroups"][g]["members"])[0]
                        rb = rb if rb in chosen else (chosen[0] if chosen else None)
                        dec[cid] = {"keep": False, "replaced_by": rb, "p_same": 0.9,
                                    "reason": "Đã có ảnh đại diện {#%s}" % rb if rb else "Đã có ảnh đại diện"}
        ids = sorted(E)
        queue = [[ids[0], ids[-1], 0.5]] if len(ids) > 1 else []
        return {"keep": keep, "decisions": dec, "queue": queue, "per_series": {}}

    def rank_topn(S, E, params, pins, bans, options):
        calls["rank_topn"] += 1
        scope = set(E if options.get("filter_keep") is None else options["filter_keep"])
        cand = [i for i in E if i not in bans and i in scope]
        firsts = [i for i in cand if E[i]["rank_in_subgroup"] == 0]
        rest = [i for i in cand if i not in firsts]
        order = [p for p in pins if p in E]
        order += [i for i in sorted(firsts, key=lambda i: (-E[i]["q"], i)) if i not in order]
        order += [i for i in sorted(rest, key=lambda i: (-E[i]["q"], i)) if i not in order]
        reasons = {i: "Ảnh đẹp nhất của chuỗi" for i in order}
        rep = {}
        for i in E:
            if i not in order[:1]:
                rep[i] = order[0] if order else None
        return {"order": order, "reasons": reasons, "represented_by": rep}

    eng = SimpleNamespace(load_inputs=load_inputs, load_params=load_params, main_subjects=main_subjects,
                          compute_person_feats=compute_person_feats, phase_labels=phase_labels,
                          build_structure=build_structure, evaluate=evaluate, select_level=select_level,
                          rank_topn=rank_topn, topn_swap=None, explain=None, feature_version="s2-test")
    return eng, calls, seen


def install(monkeypatch):
    from culler.app import stage2_pipeline as S2
    eng, calls, seen = make_engine()
    monkeypatch.setattr(S2, "_eng", lambda: eng)
    S2.clear_memory()
    return eng, calls, seen


HEAVY = ("load_inputs", "main_subjects", "person", "phase", "structure", "evaluate")
