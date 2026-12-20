"""Tầng 2 — nhãn đánh giá (M6): chỉ mục album, file nhãn, sổ album, kiểm album khoá.

Mọi thứ ở đây phục vụ ĐÁNH GIÁ, không bao giờ đi vào engine. Nhãn chỉ chứa tên file (đường dẫn
tương đối trong thư mục album), lưu ngoài repo ở `~/.photo-culler/eval/`.
Giờ chụp chỉ dùng để trang gắn nhãn có thể xếp theo giờ cho người gắn nhãn dễ nhìn.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np

STARS = (0, 1, 2, 3)
REASONS = ("mắt", "mờ", "che mặt", "người lạ", "biểu cảm", "cắt khung", "khác")
ROLES = ("dev", "val", "lock")


# ------------------------------------------------------------------ nơi lưu
def eval_dir() -> Path:
    """~/.photo-culler/eval (đọc HOME lúc gọi để test đổi được; PHOTO_CULLER_EVAL_DIR ghi đè)."""
    env = os.environ.get("PHOTO_CULLER_EVAL_DIR")
    d = Path(env) if env else Path.home() / ".photo-culler" / "eval"
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_json(path: Path, obj) -> None:
    from .pipeline import atomic_write_text
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=1))


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


# ------------------------------------------------------------------ chỉ mục album
def album_hash(ids) -> str:
    """Hash thư mục = sha1 các id nội dung ảnh (đã sắp). Đổi tên/đổi giờ không đổi hash."""
    return hashlib.sha1("\n".join(sorted(set(ids))).encode()).hexdigest()[:16]


def rel_name(folder: Path, path: str) -> str:
    try:
        return Path(path).resolve().relative_to(Path(folder).resolve()).as_posix()
    except ValueError:
        return Path(path).name


def album_index(folder: Path, with_feats: bool = True) -> dict:
    """Ảnh tầng 1 giữ lại (U) của album.

    -> {"hash", "ids" (sắp), "path" {id: đường dẫn}, "name" {id: tên tương đối}, "by_name" {tên: id},
        "emb" {id: np.ndarray|None}, "time" {id: float|None}, "feat" {id: feat tầng 1 (để baseline)}}
    """
    from .pipeline import load_session
    from .stage2_io import _content_ids, _feature_index, stage1_selection
    folder = Path(folder).resolve()
    sess = load_session(folder)
    if not sess:
        raise FileNotFoundError("Chưa có kết quả tầng 1 cho thư mục này")
    index, _ = _feature_index(folder)
    have = []
    for p, _manual in stage1_selection(sess):
        hit = index.get(str(Path(p)))
        if hit is not None and Path(p).is_file():
            have.append((p, hit))
    cids = _content_ids(folder, [(p, hit[0]) for p, hit in have])
    out = {"path": {}, "name": {}, "by_name": {}, "emb": {}, "time": {}, "feat": {}}
    for p, (_key, feat) in have:
        cid = cids[p]
        if cid in out["path"]:
            continue
        name = rel_name(folder, p)
        out["path"][cid] = p
        out["name"][cid] = name
        out["by_name"][name] = cid
        if with_feats:
            emb = None
            if feat.get("emb"):
                from ..engine.stage2.items import _unpack
                emb = _unpack(feat["emb"], np.float16).astype(np.float32)
                emb = emb / (np.linalg.norm(emb) + 1e-9)
            out["emb"][cid] = emb
            t = feat.get("timestamp")
            out["time"][cid] = float(t) if isinstance(t, (int, float)) else None
            out["feat"][cid] = feat
    out["ids"] = sorted(out["path"])
    out["hash"] = album_hash(out["ids"])
    return out


def similarity_order(ids: list[str], emb: dict) -> list[str]:
    """Thứ tự lá của average linkage trên cosine CLS (tất định: đầu vào sắp theo id)."""
    ids = sorted(ids)
    have = [i for i in ids if emb.get(i) is not None]
    rest = [i for i in ids if emb.get(i) is None]
    if len(have) < 3:
        return have + rest
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    E = np.stack([emb[i] for i in have]).astype(np.float64)
    D = np.clip(1.0 - E @ E.T, 0.0, 2.0)
    np.fill_diagonal(D, 0.0)
    D = (D + D.T) / 2
    Z = linkage(squareform(D, checks=False), method="average", optimal_ordering=True)
    return [have[k] for k in leaves_list(Z)] + rest


def time_order(ids: list[str], times: dict, names: dict) -> list[str]:
    """Chỉ cho người gắn nhãn (không bao giờ vào engine)."""
    return sorted(ids, key=lambda i: (times.get(i) is None, times.get(i) or 0.0, names.get(i, i)))


def shuffled(ids: list[str], seed: str) -> list[str]:
    out = sorted(ids)
    random.Random(int(hashlib.sha1(seed.encode()).hexdigest()[:12], 16)).shuffle(out)
    return out


# ------------------------------------------------------------------ file nhãn
def label_file(h: str) -> Path:
    return eval_dir() / f"{h}.json"


def empty_labels() -> dict:
    return {"album": "", "role": "dev", "labeler": "user", "stars": {}, "series": [], "persons": {},
            "far": [], "conflict_pairs": [], "l5_pick": []}


def clean_labels(lab: dict, names: set) -> dict:
    """Kiểm và chuẩn hoá nhãn từ trình duyệt; bỏ tên file lạ. Ném ValueError khi sai kiểu."""
    if not isinstance(lab, dict):
        raise ValueError("Nhãn phải là một đối tượng JSON")
    out = empty_labels()
    for k in ("album", "role", "labeler"):
        if isinstance(lab.get(k), str):
            out[k] = lab[k][:40]
    if out["role"] not in ROLES:
        out["role"] = "dev"
    for f, s in (lab.get("stars") or {}).items():
        if f in names and s in STARS:
            out["stars"][f] = int(s)
    seen = set()
    for s in lab.get("series") or []:
        subs = []
        for g in s.get("subgroups") or []:
            files = [f for f in g.get("files") or [] if f in names and f not in seen]
            seen.update(files)
            if not files:
                continue
            best = g.get("best") if g.get("best") in files else None
            reasons = [r for r in g.get("best_reasons") or [] if r in REASONS] if best else []
            subs.append({"files": files, "best": best, "best_reasons": reasons})
        if subs:
            imp = s.get("importance")
            out["series"].append({"id": str(s.get("id") or f"S{len(out['series']) + 1}")[:12],
                                  "importance": imp if imp in (1, 2, 3) else 2, "subgroups": subs})
    for f, codes in (lab.get("persons") or {}).items():
        if f in names and isinstance(codes, list):
            c = sorted({str(x).upper()[:3] for x in codes if str(x).strip()})
            if c:
                out["persons"][f] = c
    out["far"] = sorted({f for f in lab.get("far") or [] if f in names})
    for p in lab.get("conflict_pairs") or []:
        if isinstance(p, dict) and p.get("a") in names and p.get("b") in names:
            out["conflict_pairs"].append({k: p.get(k) for k in ("a", "b", "winner", "why")})
    out["l5_pick"] = [f for f in dict.fromkeys(lab.get("l5_pick") or []) if f in names]
    return out


def load_labels(path: Path) -> dict | None:
    lab = read_json(path)
    return lab if isinstance(lab, dict) else None


def save_labels(h: str, lab: dict) -> Path:
    lab = dict(lab)
    lab["album_hash"] = h
    lab["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    p = label_file(h)
    write_json(p, lab)
    return p


# ------------------------------------------------------------------ sổ album + khoá
def registry_file() -> Path:
    return eval_dir() / "registry.json"


def load_registry() -> dict:
    r = read_json(registry_file(), {}) or {}
    r.setdefault("albums", {})
    return r


def find_album(h: str | None = None, ids=None, registry: dict | None = None) -> dict | None:
    """Bản ghi sổ khớp hash, hoặc trùng ≥ 50% id nội dung (album bị lọc lại ở tầng 1 vẫn nhận ra)."""
    reg = registry or load_registry()
    ids = set(ids or ())
    best, best_ov = None, 0.0
    for e in reg["albums"].values():
        if h and e.get("hash") == h:
            return e
        if ids and e.get("ids"):
            eid = set(e["ids"])
            ov = len(ids & eid) / max(1, min(len(ids), len(eid)))
            if ov >= 0.5 and ov > best_ov:
                best, best_ov = e, ov
    return best


def is_locked(folder: Path) -> bool:
    """Album đang là album khoá? (pipeline dùng để chặn ghi learn). Lỗi đọc -> False."""
    try:
        reg = load_registry()
        if not any(e.get("role") == "lock" for e in reg["albums"].values()):
            return False
        idx = album_index(folder, with_feats=False)
    except Exception:
        return False
    e = find_album(idx["hash"], idx["ids"], reg)
    return bool(e and e.get("role") == "lock")
