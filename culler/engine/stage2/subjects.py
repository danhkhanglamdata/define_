"""Tầng 2 — chủ thể chính của một ảnh (SPEC §5.1, §4.2 bước 1). Hàm DUY NHẤT, mọi phần dùng chung.

main_subjects(feat, params) -> {
    "people":      [person]   người chính (mặt chính, ghép hộp Pose nếu có; hoặc thân Pose khi không có mặt)
    "edge_people": [person]   người sát mép to hơn người chính (ứng viên người lạ)
    "faces":       [face]     mặt chính (dict tầng 1)
    "n_faces":     số mặt ≥ FACE_MIN_PX trong ảnh
    "body_only":   True nếu người chính chỉ có thân (không mặt đọc được)
}
person = {"face": dict|None, "pose": dict|None, "box": [x0,y0,x1,y1] (0..1), "px": cỡ mặt px|0,
          "height": chiều cao thân 0..1}
Tất định: sắp theo (−cỡ, tâm x, tâm y) — chỉ dùng hình học trong ảnh, không dùng thứ tự file.
"""
from __future__ import annotations


def _p(params, k, d):
    return params.get(k, d) if params else d


def _inside(pt, box, pad=0.0) -> bool:
    x, y = pt
    return box[0] - pad <= x <= box[2] + pad and box[1] - pad <= y <= box[3] + pad


def _pose_box_with_head(pose: dict) -> list[float]:
    x0, y0, x1, y1 = pose["box"]
    h = y1 - y0
    return [x0, max(0.0, y0 - 0.15 * h), x1, y1]


def _face_body_box(face: dict) -> list[float]:
    x0, y0, x1, y1 = face["box"]
    w, h = x1 - x0, y1 - y0
    return [max(0.0, x0 - 1.2 * w), max(0.0, y0 - 0.2 * h), min(1.0, x1 + 1.2 * w), min(1.0, y1 + 6.0 * h)]


def _match_pose(face: dict, poses: list[dict], used: set) -> int | None:
    """Hộp Pose chứa tâm mặt; nhiều hộp thì chọn hộp có mũi gần tâm mặt nhất."""
    best, bd = None, 1e9
    for j, p in enumerate(poses):
        if j in used or not p.get("box"):
            continue
        if not _inside(face["center"], _pose_box_with_head(p), pad=0.02):
            continue
        nose = p["points"][0] if p.get("points") else None
        d = abs(nose[0] - face["center"][0]) + abs(nose[1] - face["center"][1]) if nose else 0.5
        if d < bd:
            best, bd = j, d
    return best


def _person(face, pose) -> dict:
    if pose is not None:
        box = _pose_box_with_head(pose)
        if face is not None:   # gộp hộp mặt vào để chắc có đầu
            fb = face["box"]
            box = [min(box[0], fb[0]), min(box[1], fb[1]), max(box[2], fb[2]), max(box[3], fb[3])]
    else:
        box = _face_body_box(face)
    return {"face": face, "pose": pose, "box": [round(float(v), 4) for v in box],
            "px": int(face["px"]) if face else 0,
            "height": float(pose["box"][3] - pose["box"][1]) if pose else 0.0}


def _order(people: list[dict]) -> list[dict]:
    return sorted(people, key=lambda q: (-q["px"], -q["height"], (q["box"][0] + q["box"][2]) / 2,
                                         (q["box"][1] + q["box"][3]) / 2))


def main_subjects(feat: dict, params: dict | None = None) -> dict:
    lo, hi = _p(params, "CENTER_X", (0.1, 0.9))
    fmin = _p(params, "FACE_MIN_PX", 40)
    r_pick = _p(params, "MAIN_FACE_RATIO_PICK", 0.5)
    r_keep = _p(params, "MAIN_FACE_RATIO_KEEP", 0.6)
    faces = [f for f in feat.get("faces", []) if f.get("px", 0) >= fmin]
    poses = [p for p in feat.get("poses", []) if p.get("box")]
    n_faces = len(faces)
    main, edge = [], []
    if faces:
        big = max(f["px"] for f in faces)
        central = [f for f in faces if lo < f["center"][0] < hi and f["px"] >= r_pick * big]
        if central:
            bigc = max(f["px"] for f in central)
            main = [f for f in central if f["px"] >= r_keep * bigc]
            edge = [f for f in faces if not (lo < f["center"][0] < hi) and f["px"] > bigc]
        else:
            main = [f for f in faces if f["px"] >= r_keep * big]
    used: set = set()
    people = []
    for f in sorted(main, key=lambda f: (-f["px"], f["center"][0], f["center"][1])):
        j = _match_pose(f, poses, used)
        if j is not None:
            used.add(j)
        people.append(_person(f, poses[j] if j is not None else None))
    edge_people = []
    for f in sorted(edge, key=lambda f: (-f["px"], f["center"][0], f["center"][1])):
        j = _match_pose(f, poses, used)
        if j is not None:
            used.add(j)
        edge_people.append(_person(f, poses[j] if j is not None else None))
    body_only = False
    if not people:
        # không mặt đọc được: người chính theo thân Pose (chụp sau lưng, quay đi, che mặt)
        bodies = [p for j, p in enumerate(poses) if j not in used]
        if bodies:
            hmax = max(p["box"][3] - p["box"][1] for p in bodies)
            for p in bodies:
                cx = (p["box"][0] + p["box"][2]) / 2
                if p["box"][3] - p["box"][1] >= 0.5 * hmax and lo < cx < hi:
                    people.append(_person(None, p))
            body_only = bool(people)
    return {"people": _order(people), "edge_people": _order(edge_people),
            "faces": [q["face"] for q in _order(people) if q["face"] is not None],
            "n_faces": n_faces, "body_only": body_only}
