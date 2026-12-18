"""Huấn luyện mô hình "cùng cảnh?" (culler/engine/pairmodel.py) từ các cặp ảnh đã duyệt bằng mắt.

    python tools/train_pairs.py data/labels_pairs_agent.json <thư-mục-ảnh> [<thư-mục-ảnh> ...] [--save]

Nhãn: [{"a": "x.jpg", "b": "y.jpg", "same": "yes"|"no"|"unsure", ...}] (theo TÊN FILE; "unsure" bị bỏ).
Thư mục ảnh phải đã được phân tích (có .culler/features.json).
Báo cáo: kiểm tra chéo 5 phần x 3 lần + phần giữ riêng (30%, chia cố định theo id) mà mô hình chưa thấy.
--save: huấn luyện trên toàn bộ nhãn và ghi culler/data/pair_model.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from culler.engine import pairmodel  # noqa: E402

C = 10.0
THRESHOLD = 0.5      # ngưỡng cặp nối; cả nhóm còn qua bước trung bình + phủ quyết (similarity.py)


def fit(X, y):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(X, y)


def stats(p, y):
    return {"acc": round(float((p == y).mean()), 3), "gộp_nhầm": int((p & ~y).sum()),
            "tách_nhầm": int((~p & y).sum()), "n": int(len(y))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    feats = {}
    for folder in a.folders:
        d = json.loads((Path(folder) / ".culler" / "features.json").read_text())
        for v in d.values():
            if isinstance(v, dict) and "path" in v:
                feats.setdefault(Path(v["path"]).name, v)
    rows = [r for r in json.loads(Path(a.labels).read_text()) if r["same"] in ("yes", "no")
            and r["a"] in feats and r["b"] in feats]
    X = np.array([pairmodel.pair_features(feats[r["a"]], feats[r["b"]]) for r in rows])
    y = np.array([r["same"] == "yes" for r in rows])
    hold = np.array([int(hashlib.md5(r.get("id", r["a"] + r["b"]).encode()).hexdigest(), 16) % 10 < 3
                     for r in rows])
    print(f"{len(rows)} cặp ({int(y.sum())} cùng cảnh)")
    m = fit(X[~hold], y[~hold])
    print("phần giữ riêng (chưa thấy):", stats(m.predict_proba(X[hold])[:, 1] >= THRESHOLD, y[hold]))
    from sklearn.model_selection import StratifiedKFold
    P = []
    Y = []
    for seed in range(3):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            P.append(fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] >= THRESHOLD)
            Y.append(y[te])
    print("kiểm tra chéo:", stats(np.concatenate(P), np.concatenate(Y)))
    if a.save:
        m = fit(X, y)
        out = {"features": pairmodel.FEATURES, "coef": m.coef_[0].round(5).tolist(),
               "intercept": round(float(m.intercept_[0]), 5), "threshold": THRESHOLD,
               "pairs": int(len(rows)), "C": C}
        pairmodel.MODEL_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=1))
        print("đã ghi", pairmodel.MODEL_FILE)


if __name__ == "__main__":
    main()
