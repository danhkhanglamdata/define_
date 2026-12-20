"""Tầng 2 — đầu vào chuẩn cho engine (hợp đồng chung, SPEC §3).

Một `item` là dict:
    id            sha1 nội dung (20 hex)
    phash         từ tầng 1 (chỉ để phá hoà)
    feat          đặc trưng tầng 1 đã `strip_forbidden` (không giờ, không đường dẫn)
    emb           DINOv2 CLS float32 (384,), L2-norm
    tok           patch token (256, 64) float32 L2-norm theo hàng, hoặc None
    cell          lưới 4x4 token trung bình (16, 64) L2-norm, hoặc None
    stage1_manual ảnh người dùng chọn tay ở tầng 1
    person        (tuỳ chọn) đặc trưng người tầng 2 từ person.py, gắn sau
Danh sách item luôn được sắp theo id. Engine chỉ làm việc trên danh sách này.
"""
from __future__ import annotations

import numpy as np

from .ids import sort_items, strip_forbidden


def _unpack(s: str, dtype) -> np.ndarray:
    import base64
    return np.frombuffer(base64.b64decode(s), dtype=dtype)


def load_tokens(npz_path: str | None):
    """Đọc patch token tầng 1 (geo/*.npz) -> (tok 256x64, cell 16x64), cả hai L2-norm."""
    if not npz_path:
        return None, None
    try:
        d = np.load(npz_path)
        t = d["tok"].astype(np.float32)
    except (OSError, KeyError, ValueError):
        return None, None
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-6
    g = t.reshape(4, 4, 4, 4, -1).mean((1, 3)).reshape(16, -1)
    g /= np.linalg.norm(g, axis=-1, keepdims=True) + 1e-6
    return t, g


def make_item(cid: str, feat: dict, geo_path: str | None = None, stage1_manual: bool = False) -> dict:
    f = strip_forbidden(feat)
    emb = None
    if f.get("emb"):
        emb = _unpack(f["emb"], np.float16).astype(np.float32)
        emb = emb / (np.linalg.norm(emb) + 1e-9)
    tok, cell = load_tokens(geo_path)
    return {"id": cid, "phash": f.get("phash") or "", "feat": f, "emb": emb, "tok": tok,
            "cell": cell, "stage1_manual": bool(stage1_manual)}


def make_items(records) -> list[dict]:
    """records: iterable (content_id, feat, geo_path|None, stage1_manual). Trùng id -> giữ 1 bản."""
    seen = {}
    for cid, feat, geo, manual in records:
        if cid in seen:
            seen[cid]["stage1_manual"] |= bool(manual)
            continue
        seen[cid] = make_item(cid, feat, geo, manual)
    return sort_items(list(seen.values()))


# ---------------------------------------------------------------- ma trận độ giống dùng chung
def emb_matrix(items: list[dict]) -> np.ndarray:
    """Cosine CLS giữa mọi cặp (n x n). Ảnh thiếu emb -> hàng 0."""
    E = np.stack([it["emb"] if it["emb"] is not None else np.zeros(384, np.float32) for it in items])
    return E @ E.T


def tcell_matrix(items: list[dict]) -> np.ndarray:
    """t_cell: trung bình cosine 16 ô lưới cùng vị trí (n x n). Thiếu token -> NaN."""
    n = len(items)
    ok = np.array([it["cell"] is not None for it in items])
    C = np.stack([it["cell"] if it["cell"] is not None else np.zeros((16, 64), np.float32) for it in items])
    M = np.einsum("aid,bid->ab", C, C) / 16.0
    M[~ok, :] = np.nan
    M[:, ~ok] = np.nan
    return M


def t_best(a: dict, b: dict) -> float | None:
    """t_best: trung bình độ giống token tốt nhất hai chiều (bất biến vị trí)."""
    if a["tok"] is None or b["tok"] is None:
        return None
    M = a["tok"] @ b["tok"].T
    return float((M.max(1).mean() + M.max(0).mean()) / 2)
