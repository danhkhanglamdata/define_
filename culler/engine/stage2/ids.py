"""Tầng 2 — định danh theo nội dung và các tiện ích bất biến thứ tự (SPEC §1.4 R1).

Quy tắc chung cho mọi module tầng 2:
- Engine không bao giờ thấy giờ chụp, đường dẫn, tên file hay thứ tự file.
  `strip_forbidden` xoá các trường đó; id = sha1 nội dung file.
- Mọi danh sách đi vào engine được sắp theo id (`sort_items`).
- Phá hoà bằng (phash, id) qua `tie_key`; phân vị/hạng dùng `rank01` (rankdata, hạng trung bình).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

# trường lộ giờ/tên/vị trí file: không bao giờ được vào engine
FORBIDDEN_KEYS = ("path", "timestamp", "mtime", "file", "filename", "name", "geo", "_geo_path",
                  "file_size", "_e", "_t")

DEFAULTS_FILE = Path(__file__).resolve().parents[2] / "data" / "stage2_defaults.json"
STAGE2_FEATURE_VERSION = "s2-1"


def content_id(path: str | Path, chunk: int = 1 << 20) -> str:
    """sha1 của toàn bộ nội dung file (20 ký tự hex đầu). Đổi tên/đổi giờ không đổi id."""
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:20]


def strip_forbidden(feat: dict) -> dict:
    """Bản sao nông của feat, bỏ mọi trường giờ/đường dẫn/tên (và cache riêng tư)."""
    return {k: v for k, v in feat.items() if k not in FORBIDDEN_KEYS}


def tie_key(item: dict) -> tuple:
    """Khoá phá hoà tất định, không phụ thuộc thứ tự/tên: (phash, id)."""
    return (item.get("phash") or "", item["id"])


def sort_items(items: list[dict]) -> list[dict]:
    return sorted(items, key=lambda it: it["id"])


def rank01(values) -> np.ndarray:
    """Phân vị 0..1 theo hạng trung bình (bằng nhau -> cùng hạng). n = 1 -> 0,5."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n == 0:
        return v
    if n == 1:
        return np.array([0.5])
    return (rankdata(v, method="average") - 1.0) / (n - 1.0)


def load_params(overrides: dict | None = None) -> dict:
    """Tham số §10: file mặc định, rồi bản người dùng (~/.photo-culler/stage2.json), rồi overrides."""
    p = json.loads(DEFAULTS_FILE.read_text(encoding="utf-8"))
    try:
        from ...config import HOME_DIR
        user = HOME_DIR / "stage2.json"
        if user.is_file():
            _merge(p, json.loads(user.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    if overrides:
        _merge(p, overrides)
    return p


def _merge(dst: dict, src: dict) -> None:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _merge(dst[k], v)
        else:
            dst[k] = v
