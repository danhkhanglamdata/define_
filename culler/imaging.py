"""Tiện ích ảnh nhẹ (không phụ thuộc mô hình), dùng chung cho phân tích và giao diện."""
from __future__ import annotations

from PIL import Image


def to_8bit(im: Image.Image) -> Image.Image:
    """PNG 16-bit / số nguyên ('I;16', 'I'): quy về 0..255, nếu không convert('RGB') bị cắt -> trắng."""
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        import numpy as _np
        a = _np.asarray(im, dtype=_np.float32)
        hi = 65535.0 if im.mode.startswith("I;16") or a.max() > 255 else 255.0
        im = Image.fromarray(_np.clip(a / hi * 255.0, 0, 255).astype(_np.uint8), "L")
    return im
