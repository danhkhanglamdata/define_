"""Huấn luyện mô hình "cùng cảnh?" (culler/engine/pairmodel.py) từ các cặp ảnh đã duyệt bằng mắt.

    python tools/train_pairs.py data/labels_pairs_agent.json <thư-mục-ảnh> [<thư-mục-ảnh> ...] [--save]

Nhãn: [{"a": "x.jpg" hoặc "thư-mục/x.jpg", "b": "y.jpg", "same": "yes"|"no"|"unsure", ...}] (theo TÊN FILE; "unsure" bị bỏ).
Thư mục ảnh phải đã được phân tích (có .culler/features.json).
Báo cáo: kiểm tra chéo 5 phần x 3 lần + phần giữ riêng (30%, chia cố định theo id) mà mô hình chưa thấy.
--save: huấn luyện trên toàn bộ nhãn và ghi culler/data/pair_model.json.
Mô hình: cây tăng cường (sklearn HistGradientBoosting) -> JSON; lúc chạy chỉ cần numpy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from culler.app.pipeline import _attach_geo  # noqa: E402
from culler.engine import pairmodel  # noqa: E402

THRESHOLD = 0.5      # ngưỡng cặp nối; cả nhóm còn qua bước trung bình + phủ quyết (similarity.py)
GBT = dict(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
           class_weight="balanced", random_state=0)


def fit(X, y):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(**GBT).fit(X, y)


def export(m) -> dict:
    """Cây của sklearn -> JSON nhỏ, chạy bằng numpy trong pairmodel._tree_score."""
    trees = []
    for (pred,) in m._predictors:
        nd = pred.nodes
        trees.append({"feat": nd["feature_idx"].tolist(), "thr": nd["num_threshold"].tolist(),
                      "left": nd["left"].tolist(), "right": nd["right"].tolist(),
                      "leaf": nd["is_leaf"].astype(int).tolist(), "value": nd["value"].tolist()})
    return {"kind": "gbt", "baseline": float(np.ravel(m._baseline_prediction)[0]), "trees": trees}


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
                _attach_geo(v, Path(folder) / ".culler" / "geo")
                q = Path(v["path"])
                feats.setdefault(q.name, v)                    # theo tên file
                feats.setdefault(f"{q.parent.name}/{q.name}", v)  # hoặc "thư-mục/tên" khi tên trùng
    rows = [r for r in json.loads(Path(a.labels).read_text()) if r["same"] in ("yes", "no")
            and r["a"] in feats and r["b"] in feats]
    X = np.array([pairmodel.pair_features(feats[r["a"]], feats[r["b"]]) for r in rows])
    y = np.array([r["same"] == "yes" for r in rows])
    hold = np.array([int(hashlib.md5(r.get("id", r["a"] + r["b"]).encode()).hexdigest(), 16) % 10 < 3
                     for r in rows])
    print(f"{len(rows)} cặp ({int(y.sum())} cùng cảnh)")
    m = fit(X[~hold], y[~hold])
    ph = m.predict_proba(X[hold])[:, 1] >= THRESHOLD
    print("phần giữ riêng (chưa thấy):", stats(ph, y[hold]))
    sets = np.array([r.get("set", "?") for r in rows])
    for st in sorted(set(sets)):
        k = sets[hold] == st
        print(f"  bộ {st}:", stats(ph[k], y[hold][k]))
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
        out = {"features": pairmodel.FEATURES, **export(m), "threshold": THRESHOLD,
               "pairs": int(len(rows)), "params": {k: v for k, v in GBT.items() if k != "class_weight"}}
        # bộ chạy numpy phải cho đúng xác suất như sklearn
        z = np.array([pairmodel._tree_score(out, x) for x in X])
        ref = m.predict_proba(X)[:, 1]
        assert np.allclose(1 / (1 + np.exp(-z)), ref, atol=1e-4), "bộ chạy cây lệch sklearn"
        pairmodel.MODEL_FILE.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
        print("đã ghi", pairmodel.MODEL_FILE)


if __name__ == "__main__":
    main()
