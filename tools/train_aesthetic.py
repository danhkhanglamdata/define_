"""Học "gu thẩm mỹ" chung từ bộ Photo Triage (hàng nghìn người chấm cặp ảnh trong cùng chuỗi).

Mô hình: điểm thẩm mỹ = w · emb (emb = vector DINOv2 sẵn có của mỗi ảnh, không tốn thêm thời gian).
Học theo cặp (Bradley-Terry / hồi quy logistic trên hiệu emb_a - emb_b), trọng số mỗi cặp theo mức
đồng thuận của người chấm. Đánh giá giống test.m của bộ dữ liệu: các cặp đồng thuận > 70%.

    python tools/train_aesthetic.py <ảnh train> <train_pairlist> <ảnh val> <val_pairlist> [--save]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from culler.engine.features import unpack  # noqa: E402

NAME = re.compile(r"^(\d{6})-(\d{2})\.jpe?g$", re.I)
OUT = Path(__file__).resolve().parents[1] / "culler" / "data" / "aesthetic_dino.npy"


def load(folder: Path, pairlist: Path):
    data = json.loads((folder / ".culler" / "features.json").read_text(encoding="utf-8"))
    emb = {}
    for v in data.values():
        if isinstance(v, dict) and "path" in v:
            m = NAME.match(Path(v["path"]).name)
            if m:
                emb[(int(m.group(1)), int(m.group(2)))] = unpack(v["emb"], np.float16).astype(np.float32)
    pairs = []
    for line in pairlist.read_text().split("\n"):
        p = line.split()
        if len(p) >= 4:
            s, a, b, pref = int(p[0]), int(p[1]), int(p[2]), float(p[3])
            if (s, a) in emb and (s, b) in emb:
                pairs.append((s, a, b, pref))
    return emb, pairs


def design(emb, pairs):
    X = np.stack([emb[(s, a)] - emb[(s, b)] for s, a, b, _ in pairs])
    pref = np.array([p for *_, p in pairs])
    return X, pref


def fit(X, pref, C):
    from sklearn.linear_model import LogisticRegression
    y = (pref > 0.5).astype(int)
    w = np.abs(pref - 0.5) * 2 + 1e-3
    # đối xứng: (a,b,p) và (b,a,1-p) -> không cần hệ số chặn
    Xa, ya, wa = np.vstack([X, -X]), np.concatenate([y, 1 - y]), np.concatenate([w, w])
    m = LogisticRegression(C=C, fit_intercept=False, max_iter=2000)
    m.fit(Xa, ya, sample_weight=wa)
    return m.coef_[0]


def evaluate(wv, emb, pairs, tag):
    X, pref = design(emb, pairs)
    d = X @ wv
    cons = (pref > 0.7) | (pref < 0.3)
    acc = np.mean((d[cons] > 0) == (pref[cons] > 0.5))
    # top-1: ảnh có điểm cao nhất có phải ảnh người chấm thích nhất (tổng tỉ lệ thắng)
    ser = collections.defaultdict(lambda: collections.Counter())
    for s, a, b, p in pairs:
        ser[s][a] += p
        ser[s][b] += 1 - p
    top = np.mean([max(c, key=lambda i: emb[(s, i)] @ wv) == max(c, key=c.get) for s, c in ser.items()])
    print(f"{tag}: cặp đồng thuận >70%: {acc:.1%} (n={cons.sum()}), top-1: {top:.1%} ({len(ser)} chuỗi)")
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train_dir", type=Path)
    ap.add_argument("train_pairs", type=Path)
    ap.add_argument("val_dir", type=Path)
    ap.add_argument("val_pairs", type=Path)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    etr, ptr = load(a.train_dir, a.train_pairs)
    eva, pva = load(a.val_dir, a.val_pairs)
    print(f"train: {len(ptr)} cặp, val: {len(pva)} cặp")
    X, pref = design(etr, ptr)
    best = None
    for C in (1.0, 3.0, 10.0, 30.0, 100.0):
        wv = fit(X, pref, C)
        print(f"C={C}:", end=" ")
        acc = evaluate(wv, eva, pva, "val")
        if best is None or acc > best[0]:
            best = (acc, C, wv)
    acc, C, wv = best
    print(f"Chọn C={C} (val {acc:.1%})")
    evaluate(wv, etr, ptr, "train (tham khảo)")
    if a.save:
        # học lại trên train+val với C đã chọn rồi lưu
        X2, p2 = design({**etr, **eva}, ptr + pva)
        wv = fit(X2, p2, C).astype(np.float32)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        np.save(OUT, wv)
        print("Đã lưu", OUT)


if __name__ == "__main__":
    main()
