"""Tầng 2 — pha của buổi chụp (SPEC §4.6). Một module dùng chung.

phase_labels(items, params, pfeat=None) -> {id: "h0".."hK-1"}

Vector pha mỗi ảnh = [CLS, độ sáng toàn ảnh (feat "brightness"), màu Lab trung bình toàn ảnh].
Feat "tiny" của tầng 1 là ảnh XÁM 64×64 nên không có màu: màu Lab lấy từ person_feats ("lab",
person.py đọc lại ảnh màu). Thiếu "lab" (chưa có pfeat) thì chỉ dùng CLS + độ sáng.
Mỗi khối được chuẩn hoá về tổng phương sai 1 rồi nhân trọng số (CLS 0,5; sáng 0,25; màu 0,25)
để không khối nào lấn át vì số chiều.
Gom: Ward (phân cấp, tất định) trên dữ liệu sắp theo tie_key; k ∈ [2, PHASE_K_MAX] chọn theo
silhouette lớn nhất (hoà → k nhỏ hơn). Tên pha: sắp cụm theo id nhỏ nhất, đánh số từ h0.
"""
from __future__ import annotations

import numpy as np

from .ids import tie_key

W_CLS, W_BRIGHT, W_COLOR = 0.5, 0.25, 0.25
MIN_SIL = 0.05        # silhouette tốt nhất dưới mức này → cả album là một pha


def _block(X: np.ndarray, w: float) -> np.ndarray:
    X = X - X.mean(0, keepdims=True)
    tv = float((X ** 2).sum(1).mean())
    return X * np.sqrt(w / tv) if tv > 1e-12 else X * 0.0


def phase_vectors(items: list[dict], pfeat: dict | None = None) -> tuple[np.ndarray, bool]:
    E = np.stack([it["emb"] if it["emb"] is not None else np.zeros(384, np.float32) for it in items]).astype(np.float64)
    br = np.array([[float(it["feat"].get("brightness") or 0.0)] for it in items])
    labs = [((pfeat or {}).get(it["id"]) or {}).get("lab") for it in items]
    use_color = all(l is not None for l in labs) and len(items) > 0
    blocks = [_block(E, W_CLS), _block(br, W_BRIGHT)]
    if use_color:
        blocks.append(_block(np.array(labs, np.float64), W_COLOR))
    return np.hstack(blocks), use_color


def phase_labels(items: list[dict], params: dict | None = None, pfeat: dict | None = None) -> dict:
    from scipy.cluster.hierarchy import fcluster, linkage
    from sklearn.metrics import silhouette_score
    params = params or {}
    items = sorted(items, key=tie_key)
    n = len(items)
    if n == 0:
        return {}
    kmax = int(params.get("PHASE_K_MAX", 8))
    X, _ = phase_vectors(items, pfeat)
    labels = np.ones(n, int)
    if n >= 4 and kmax >= 2:
        Z = linkage(X, method="ward")
        best, best_s = None, MIN_SIL
        for k in range(2, min(kmax, n - 1) + 1):
            lab = fcluster(Z, k, criterion="maxclust")
            if len(set(lab)) < 2:
                continue
            s = float(silhouette_score(X, lab))
            if s > best_s + 1e-9:
                best, best_s = lab, s
        if best is not None:
            labels = best
    groups: dict[int, list[str]] = {}
    for it, l in zip(items, labels):
        groups.setdefault(int(l), []).append(it["id"])
    out = {}
    for h, (_, mem) in enumerate(sorted(groups.items(), key=lambda kv: min(kv[1]))):
        for cid in mem:
            out[cid] = f"h{h}"
    return out
