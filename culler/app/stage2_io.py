"""Tầng 2 — nạp đầu vào từ kết quả tầng 1 (chỉ đọc session.json, features.json, geo/).

Trả về item cho engine (đã xoá giờ/đường dẫn, sắp theo id nội dung) và bảng id -> đường dẫn,
bảng này chỉ dùng để hiển thị và xuất, không bao giờ đưa vào engine.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .pipeline import WORK, atomic_write_text, load_session


def stage2_dir(folder: Path) -> Path:
    d = Path(folder).resolve() / WORK / "stage2"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _effective_choice(g: dict) -> list[int]:
    from .export import effective_choice
    return effective_choice(g)


def stage1_selection(session: dict) -> list[tuple[str, bool]]:
    """(đường dẫn, chọn tay?) của mọi ảnh tầng 1 giữ lại (tôn trọng lựa chọn tay)."""
    out = []
    for g in session.get("groups", []):
        manual = g.get("status") == "reviewed" and g.get("chosen") is not None
        for i in _effective_choice(g):
            out.append((g["members"][i], manual))
    return out


def _feature_index(folder: Path) -> tuple[dict, Path]:
    cache_file = Path(folder).resolve() / WORK / "features.json"
    try:
        cache = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    by_path = {}
    for key, f in cache.items():
        p = f.get("path") or key.split("|", 1)[0]
        by_path[str(Path(p))] = (key, f)
    return by_path, cache_file.parent / "geo"


def _content_ids(folder: Path, paths: list[tuple[str, str]]) -> dict:
    """{path: content_id}; cache theo khoá cache tầng 1 (đổi file -> khoá đổi -> tính lại)."""
    from ..engine.stage2.ids import content_id
    f = stage2_dir(folder) / "ids.json"
    try:
        cache = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    out, dirty = {}, False
    for p, key in paths:
        cid = cache.get(key)
        if cid is None:
            cid = content_id(p)
            cache[key] = cid
            dirty = True
        out[p] = cid
    if dirty:
        atomic_write_text(f, json.dumps(cache))
    return out


def fingerprint(ids_manual: list[tuple[str, bool]]) -> str:
    """Dấu vân tay tầng 1 theo nội dung (đổi tên file không đổi; đổi lựa chọn thì đổi)."""
    s = "\n".join(f"{cid}:{int(m)}" for cid, m in sorted(ids_manual))
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def load_inputs(folder: Path, session: dict | None = None):
    """-> (items, files {id: path}, fingerprint, missing [path]).

    items: danh sách item engine (xem engine/stage2/items.py), sắp theo id.
    """
    from ..engine.stage2.items import make_items
    folder = Path(folder).resolve()
    session = session or load_session(folder)
    if not session:
        raise FileNotFoundError("Chưa có kết quả tầng 1 cho thư mục này")
    sel = stage1_selection(session)
    index, geo_dir = _feature_index(folder)
    have, missing = [], []
    for p, manual in sel:
        hit = index.get(str(Path(p)))
        if hit is None or not Path(p).is_file():
            missing.append(p)
            continue
        have.append((p, manual, hit))
    ids = _content_ids(folder, [(p, hit[0]) for p, _, hit in have])
    records, files = [], {}
    for p, manual, (key, feat) in have:
        cid = ids[p]
        geo = feat.get("geo")
        geo_path = str(geo_dir / geo) if geo and (geo_dir / geo).is_file() else None
        records.append((cid, feat, geo_path, manual))
        files.setdefault(cid, p)
    items = make_items(records)
    fp = fingerprint([(it["id"], it["stage1_manual"]) for it in items])
    return items, files, fp, missing
