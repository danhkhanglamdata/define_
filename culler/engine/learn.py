"""Ghi nhớ lựa chọn của user và học lại trọng số theo từng thể loại.

Mỗi lựa chọn trong nhóm -> các cặp (ảnh được chọn, ảnh bị bỏ). Mô hình Bradley-Terry:
P(A tốt hơn B) = sigmoid(w · (x_A - x_B)), với regularization L2 kéo w về tiêu chuẩn chung.
Ít dữ liệu: gần tiêu chuẩn chung. Nhiều dữ liệu: dần theo gu của user.
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing

import numpy as np

from ..config import HOME_DIR
from .scoring import DEFAULT_WEIGHTS, FEATURES

MIN_PAIRS = 6
PRIOR_STRENGTH = 20.0     # độ "neo" về tiêu chuẩn chung (SPEC: không lệch quá xa)


def _db():
    return HOME_DIR / "preferences.sqlite"


def _weights_file():
    return HOME_DIR / "weights.json"


def _conn():
    HOME_DIR.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(_db(), timeout=10)
    c.execute("""CREATE TABLE IF NOT EXISTS pairs(
        id INTEGER PRIMARY KEY, ts REAL, session TEXT, group_key TEXT, category TEXT,
        winner TEXT, loser TEXT, xw TEXT, xl TEXT)""")
    return c


def record_choice(session_id: str, group_key: str, category: str, members: list[str],
                  vectors: list[list[float]], chosen: list[int]) -> int:
    """Lưu cặp (được chọn, bị bỏ). Chọn lại cùng nhóm sẽ ghi đè lựa chọn cũ.
    UC5 'bỏ' (chosen rỗng) hoặc nhóm 1 ảnh không tạo cặp nào."""
    n = 0
    with closing(_conn()) as c, c:
        c.execute("DELETE FROM pairs WHERE session=? AND group_key=?", (session_id, group_key))
        for wi in chosen:
            for li in range(len(members)):
                if li in chosen:
                    continue
                c.execute("INSERT INTO pairs(ts,session,group_key,category,winner,loser,xw,xl)"
                          " VALUES(?,?,?,?,?,?,?,?)",
                          (time.time(), session_id, group_key, category, members[wi], members[li],
                           json.dumps(vectors[wi]), json.dumps(vectors[li])))
                n += 1
    return n


def load_weights() -> dict:
    out = {k: list(v) for k, v in DEFAULT_WEIGHTS.items()}
    f = _weights_file()
    if f.exists():
        d = json.loads(f.read_text())
        for cat, item in d.get("categories", {}).items():
            if item.get("features") == FEATURES.get(cat):
                out[cat] = item["weights"]
    return out


def _fit(D: np.ndarray, prior: np.ndarray, epochs=800, lr=0.05) -> np.ndarray:
    X = np.vstack([D, -D])
    y = np.concatenate([np.ones(len(D)), np.zeros(len(D))])
    w = prior.copy()
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        # tổng log-loss + PRIOR_STRENGTH * ||w - prior||^2 / 2, chia cho số mẫu
        grad = (X.T @ (p - y) + PRIOR_STRENGTH * (w - prior)) / len(X)
        w -= lr * grad
    return w


def train() -> dict:
    with closing(_conn()) as c:
        rows = c.execute("SELECT category, xw, xl FROM pairs").fetchall()
    result, saved = {}, {}
    for cat in FEATURES:
        D = np.array([np.subtract(json.loads(a), json.loads(b)) for k, a, b in rows if k == cat])
        prior = np.asarray(DEFAULT_WEIGHTS[cat], dtype=float)
        if len(D) < MIN_PAIRS:
            result[cat] = {"pairs": int(len(D)), "status": f"chưa đủ dữ liệu (cần {MIN_PAIRS} cặp)"}
            continue
        w = _fit(D, prior)
        acc_new = float((D @ w > 0).mean())
        acc_old = float((D @ prior > 0).mean())
        saved[cat] = {"features": FEATURES[cat], "weights": w.round(4).tolist(), "pairs": int(len(D)),
                      "acc_default": round(acc_old, 3), "acc_learned": round(acc_new, 3)}
        result[cat] = {**saved[cat], "status": "đã học",
                       "weights": dict(zip(FEATURES[cat], w.round(3).tolist()))}
    HOME_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _weights_file().with_suffix(".tmp")
    tmp.write_text(json.dumps({"ts": time.time(), "categories": saved}, ensure_ascii=False, indent=2))
    tmp.replace(_weights_file())
    return result
