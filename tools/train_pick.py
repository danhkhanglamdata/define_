"""Học trọng số CHỌN ẢNH (nhóm có người) từ nhãn "ảnh nên giữ".

    python tools/train_pick.py <thư-mục-ảnh> [...] [--save]

Nhãn (theo TÊN FILE), gộp từ:
  data/labels_psc_round1.json, data/labels_psc_test.json  (nhóm: files / best / acceptable / scenes)
  data/labels_pick_agent.json                              (nhóm agents chấm, có phóng to mặt)
  data/labels_pairs_agent.json                             (cặp cùng cảnh: keep A/B)
Học: hồi quy logistic theo cặp (ảnh nên giữ > ảnh không chấp nhận được), có ràng buộc dấu.
Báo cáo: kiểm tra chéo 5 phần x 5 lần theo NHÓM: tỉ lệ ảnh máy chọn nằm trong tập "chấp nhận được".
--save: ghi culler/data/pick_weights.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from culler.config import Settings  # noqa: E402
from culler.engine import people, scoring  # noqa: E402

C = 0.1


def load_groups(F: dict) -> list[tuple]:
    G = []
    for lf in ("labels_psc_round1.json", "labels_psc_test.json", "labels_pick_agent.json"):
        p = ROOT / "data" / lf
        if not p.exists():
            continue
        for lb in json.loads(p.read_text(encoding="utf-8")):
            sc = lb["scenes"] if lb.get("mixed") and lb.get("scenes") else [lb["files"]]
            for s in sc:
                acc = set(lb.get("acceptable", [])) & set(s)
                if len(s) >= 2 and acc and len(acc) < len(s) and all(x in F for x in s):
                    best = lb["best"] if lb["best"] in s else sorted(acc)[0]
                    G.append((list(s), acc, best, lb.get("set", "wedding_old")))
    for r in json.loads((ROOT / "data" / "labels_pairs_agent.json").read_text(encoding="utf-8")):
        if r["same"] == "yes" and r.get("keep") in ("A", "B") and r["a"] in F and r["b"] in F:
            w = r["a"] if r["keep"] == "A" else r["b"]
            G.append(([r["a"], r["b"]], {w}, w, "pair_" + r["set"]))
    return G


def group_matrix(members):
    labels, fscore, pst = people.faults(members)
    return scoring.vectors(members, "people", fscore, pst)


def pair_data(G, GX, idx):
    D, Y = [], []
    for k in idx:
        files, acc, best, _ = G[k]
        X, b = GX[k], files.index(best)
        for j, f in enumerate(files):
            if f not in acc:
                D += [X[b] - X[j], X[j] - X[b]]
                Y += [1, 0]
    return np.array(D), np.array(Y)


def fit(D, Y, signs):
    """LR không hệ số chặn, chiếu dấu sau mỗi lần lặp (gradient chiếu) -> trọng số đúng chiều."""
    w = np.zeros(D.shape[1])
    sg = np.asarray(signs, float)
    lr = 0.5
    for _ in range(3000):
        p = 1 / (1 + np.exp(-(D @ w)))
        g = D.T @ (p - Y) / len(Y) + w / (C * len(Y))
        w -= lr * g
        w[(sg > 0) & (w < 0)] = 0
        w[(sg < 0) & (w > 0)] = 0
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    F = {}
    for folder in a.folders:
        for v in json.loads((Path(folder) / ".culler" / "features.json").read_text()).values():
            if isinstance(v, dict) and "path" in v:
                F.setdefault(Path(v["path"]).name, v)
    G = load_groups(F)
    cols = list(range(len(scoring.FEATURES["people"]) - 1))       # bỏ "aesthetic" (đang tắt)
    signs = [scoring.SIGNS["people"][c] for c in cols]
    GX = [group_matrix([F[f] for f in g[0]])[:, cols] for g in G]
    print(len(G), "nhóm", dict(collections.Counter(g[3].split("_")[0] for g in G)))

    def rate(pick_fn, idx):
        r = collections.defaultdict(lambda: [0, 0])
        for k in idx:
            files, acc, _, s = G[k]
            ok = files[pick_fn(k)] in acc
            for key in (s.split("_")[0], "all"):
                r[key][0] += ok
                r[key][1] += 1
        return r

    cur = rate(lambda k: scoring.decide([F[f] for f in G[k][0]], Settings(), {})["keep"], range(len(G)))
    print("trọng số hiện tại:", {k: round(100 * v[0] / v[1], 1) for k, v in sorted(cur.items())})
    tot = collections.defaultdict(lambda: [0, 0])
    for rep in range(5):
        order = list(range(len(G)))
        random.Random(rep).shuffle(order)
        for f in range(5):
            te = order[f::5]
            tes = set(te)
            w = fit(*pair_data(G, GX, [k for k in order if k not in tes]), signs)
            for key, v in rate(lambda k: int(np.argmax(GX[k] @ w)), te).items():
                tot[key][0] += v[0]
                tot[key][1] += v[1]
    print("kiểm tra chéo (chưa thấy):", {k: round(100 * v[0] / v[1], 1) for k, v in sorted(tot.items())})
    w = fit(*pair_data(G, GX, range(len(G))), signs)
    print(dict(zip([scoring.FEATURES["people"][c] for c in cols], w.round(3))))
    if a.save:
        out = {"features": [scoring.FEATURES["people"][c] for c in cols], "weights": w.round(4).tolist(),
               "groups": len(G), "C": C}
        scoring._PICK_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print("đã ghi", scoring._PICK_FILE)


if __name__ == "__main__":
    main()
