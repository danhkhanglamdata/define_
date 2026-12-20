"""Tầng 2 — lời giải thích "vì sao chọn ảnh này" (SPEC §5.8).

explain(E, winner, other, context="subgroup"|"album", names=None) -> str (tiếng Việt)
Ghép từ hiệu số từng phần đóng góp (ngưỡng 0,15): tối đa 3 lý do cộng, 2 lý do trừ.
Engine không biết tên file: `names` = {id: tên hiển thị} do nơi gọi truyền vào (thiếu -> token {#id}, dùng render_names để thay).
Lọc mạnh ("ảnh thay thế") và Top-N ("đã có ảnh đại diện") gọi cùng hàm này.
"""
from __future__ import annotations

THRESH = 0.15
MAX_PLUS, MAX_MINUS = 3, 2

LABELS = {
    "size": "chủ thể to/gần",
    "face": "mặt rõ",
    "expr": "biểu cảm cười",
    "gest": "cử chỉ (vẫy/giơ tay)",
    "group": "cả nhóm đều ổn",
    "pcov": "đủ người",
    "sharp": "độ nét",
    "expo": "phơi sáng",
    "aes": "bố cục/thẩm mỹ",
    "cut": "không bị cắt khung",
    "intr": "không có người lạ chen",
    "occl": "mặt không bị che",
    "kind": "loại ảnh",
    "phase": "so với cùng phần buổi chụp",
}
_SKIP = {"fault"}


def _name(names, i):
    if names and i in names:
        return str(names[i])
    return "{#" + i + "}"   # token: tầng ứng dụng thay bằng tên file (render_names)


def diffs(E: dict, winner: str, other: str, context: str = "subgroup") -> list[tuple[str, float]]:
    key = "parts_sub" if context == "subgroup" else "parts"
    a, b = E[winner][key], E[other][key]
    out = []
    for k in sorted(set(a) | set(b)):
        if k in _SKIP or k not in LABELS:
            continue
        out.append((k, float(a.get(k, 0.0)) - float(b.get(k, 0.0))))
    return out


def explain(E: dict, winner: str, other: str, context: str = "subgroup", names: dict | None = None) -> str:
    nw, no = _name(names, winner), _name(names, other)
    d = diffs(E, winner, other, context)
    plus = sorted((x for x in d if x[1] >= THRESH), key=lambda x: (-x[1], x[0]))[:MAX_PLUS]
    minus = sorted((x for x in d if x[1] <= -THRESH), key=lambda x: (x[1], x[0]))[:MAX_MINUS]
    ew, eo = E[winner], E[other]
    reasons = [LABELS[k] for k, _ in plus]
    lost = [LABELS[k] for k, _ in minus]
    bad_o = list(eo.get("faults") or []) + ([eo["reject"]] if eo.get("reject") else [])
    bad_w = bool(ew.get("faults") or ew.get("reject"))
    head = f"Chọn {nw}; hơn {no}"
    if bad_o and not bad_w:
        tail = f"vì {no} có lỗi: {', '.join(dict.fromkeys(bad_o))}"
        if reasons:
            tail += f"; thêm nữa nhờ {', '.join(reasons)}"
    elif reasons:
        tail = f"nhờ {', '.join(reasons)}"
    else:
        qk = "q_sub" if context == "subgroup" else "q"
        gap = float(ew.get(qk, 0.0)) - float(eo.get(qk, 0.0))
        tail = "nhờ tổng điểm nhỉnh hơn một chút" if gap >= 0 else "theo thứ tự xếp hạng"
    s = f"{head} {tail}"
    if lost:
        s += f" (dù kém hơn: {', '.join(lost)})"
    if context == "subgroup" and ew.get("close") and eo.get("close"):
        s += f"; gần hoà với {no}"
    return s


def render_names(text: str, names: dict) -> str:
    """Thay token {#id} trong câu lý do bằng tên hiển thị (chỉ dùng ở tầng ứng dụng)."""
    import re
    return re.sub(r"\{#([0-9a-f]+)\}", lambda m: str(names.get(m.group(1), m.group(1)[:8])), text or "")
