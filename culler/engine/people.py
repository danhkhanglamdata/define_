"""Ảnh có người: khớp từng người giữa các ảnh trong nhóm và đếm lỗi của từng người.

Lỗi chính (tính 1 điểm): nhắm mắt, quay mặt đi / không thấy mặt, mặt mờ.
Lỗi phụ (0.5 điểm):       miệng méo / đang nói, không nhìn máy, mắt lim dim.
"""
from __future__ import annotations

import numpy as np

# Nguyên tắc (rút ra từ ảnh thật): lỗi được tính TƯƠNG ĐỐI trên cùng 1 người trong cùng loạt ảnh.
# Cúi mặt, nghiêng mặt, góc nghiêng... xuất hiện ở cả loạt là ý đồ của người chụp, không phải lỗi;
# lỗi là khi CÙNG người đó ở tấm khác đẹp hơn (mở mắt, nhìn vào, nét hơn).
EYES_CLOSED = 0.12        # chắc chắn nhắm (tuyệt đối) — "nhắm ở mọi tấm" trong 1 chuỗi
# Ảnh đơn: kiểm trên CEW (2423 mặt, AUC 0.99) + mắt nhìn mặt thật PSC/phone: < 0.33 hầu như đều
# nhắm/nhìn xuống (CEW: bắt 55% mắt nhắm, báo nhầm 0.2% mắt mở). Chỉ xét mặt chính, nhìn thẳng.
EYES_CLOSED_SINGLE = 0.33
SINGLE_FACE_PX = 100
SINGLE_MAX_YAW = 35
EYES_DROP = 0.30          # mắt thấp hơn chính người đó ở tấm mở mắt nhất
EYES_CLOSED_REL = 0.55    # ... và thấp hơn mức này -> "nhắm mắt"; ngược lại -> "lim dim"
YAW_TURN = 30.0           # quay đầu thêm >= 30 độ so với tấm nhìn thẳng nhất của người đó
YAW_AWAY = 60.0           # ảnh đơn: chỉ khi quay hẳn
LOOK_AWAY_REL = 0.35
JAW_REL = 0.30
MOUTH_ODD_REL = 0.35
FACE_BLUR_REL = 1.20      # độ nét mặt (log) thấp hơn tấm nét nhất của chính người đó
MIN_FACE_PX = 40          # mặt nhỏ hơn (pixel ở ảnh 2048) không đủ tin cậy để chấm biểu cảm
MATCH_DIST = 0.12         # khoảng cách tâm mặt (theo tỷ lệ ảnh) để coi là cùng 1 người

MAJOR, MINOR = 1.0, 0.5


def match_people(members: list[dict], keep_all: bool = False) -> list[list[int | None]]:
    """Trả về bảng tracks[người][ảnh] = chỉ số mặt trong ảnh đó (None nếu không thấy).
    Ảnh trong cùng nhóm là ảnh chụp liên tiếp nên khớp theo vị trí tâm mặt là đủ."""
    tracks: list[dict] = []   # {"center": [...], "area": float, "hits": {img: face_idx}}
    for i, m in enumerate(members):
        used = set()
        for fi, f in sorted(enumerate(m["faces"]), key=lambda t: -t[1]["area"]):
            best, bd = None, 1e9
            for ti, t in enumerate(tracks):
                if ti in used or i in t["hits"]:
                    continue
                d = float(np.hypot(*(np.subtract(f["center"], t["center"]))))
                tol = max(MATCH_DIST, 1.5 * np.sqrt(max(f["area"], t["area"])))
                if d < tol and d < bd:
                    best, bd = ti, d
            if best is None:
                tracks.append({"center": f["center"], "area": f["area"], "hits": {i: fi}})
                best = len(tracks) - 1
            else:
                t = tracks[best]
                t["hits"][i] = fi
                t["center"] = f["center"]
            used.add(best)
    n = len(members)
    # bỏ "người" chỉ xuất hiện ở 1 ảnh trong nhóm lớn (thường là nhận nhầm / người qua đường)
    keep = tracks if keep_all else [t for t in tracks if len(t["hits"]) >= (2 if n >= 3 else 1)]
    return [[t["hits"].get(i) for i in range(n)] for t in keep]


def _bodies_near(m: dict, center) -> bool:
    """Còn thấy thân người ở vị trí đó không (người quay lưng / cúi xuống vẫn có khung xương)."""
    for p in m.get("poses", []):
        if p.get("from_face"):   # thân tìm theo mặt người BÊN CẠNH có thể phủ lên chỗ này
            continue
        x0, y0, x1, y1 = p["box"]
        if x0 - 0.05 <= center[0] <= x1 + 0.05 and y0 - 0.1 <= center[1] <= y1 + 0.05:
            return True
    return False


def _near(a, b, tol=0.08) -> bool:
    return abs(a[0] - b[0]) < tol and abs(a[1] - b[1]) < tol * 2


def intruders(members: list[dict]) -> tuple[list[list[str]], list[float]]:
    """Người lạ lọt vào khung: người (mặt hoặc thân) chỉ có ở MỘT SỐ ÍT tấm trong loạt ảnh,
    và không phải là người trong nhóm quay đi (chỗ đó ở các tấm khác không có ai).
    Ưu tiên những người nhỏ hơn nhân vật chính hoặc ở sát mép ảnh."""
    n = len(members)
    labels: list[list[str]] = [[] for _ in range(n)]
    score = [0.0] * n
    if n < 2:
        return labels, score
    marked = [set() for _ in range(n)]
    # --- theo mặt
    tracks = match_people(members, keep_all=True)
    main_px = [members[i]["faces"][fi]["px"] for tr in tracks if sum(x is not None for x in tr) > n / 2
               for i, fi in enumerate(tr) if fi is not None]
    ref_px = float(np.median(main_px)) if main_px else 0.0
    for tr in tracks:
        hits = [i for i, fi in enumerate(tr) if fi is not None]
        if len(hits) > n / 2 or len(hits) == n:
            continue
        f0 = members[hits[0]]["faces"][tr[hits[0]]]
        missing = [i for i in range(n) if tr[i] is None]
        if sum(_bodies_near(members[i], f0["center"]) for i in missing) > len(missing) / 2:
            continue  # chỗ đó vẫn có người ở các tấm khác -> là người trong nhóm quay đi
        edge = f0["center"][0] < 0.12 or f0["center"][0] > 0.88
        small = ref_px and f0["px"] < 0.8 * ref_px
        if not (edge or small or not ref_px):
            continue
        for i in hits:
            marked[i].add(("f", round(f0["center"][0], 1)))
    # --- theo thân (người không thấy mặt, vd. đi ngang mép ảnh)
    for i, m in enumerate(members):
        for p in m.get("poses", []):
            if p.get("from_face"):      # thân tìm theo mặt: người đó đã được xét ở phần "theo mặt"
                continue
            x0, y0, x1, y1 = p["box"]
            if not (x0 < 0.04 or x1 > 0.96):
                continue
            c = ((x0 + x1) / 2, (y0 + y1) / 2)
            if any(abs(c[0] - fx) < 0.1 for kind, fx in marked[i]):
                continue
            others = sum(any(_near(c, ((q["box"][0] + q["box"][2]) / 2, (q["box"][1] + q["box"][3]) / 2))
                             for q in members[j].get("poses", []) if not q.get("from_face"))
                         for j in range(n) if j != i)
            if others < (n - 1) / 2:
                marked[i].add(("b", round(c[0], 1)))
    for i in range(n):
        if marked[i]:
            labels[i].append("người lạ lọt vào khung" + (f" ({len(marked[i])})" if len(marked[i]) > 1 else ""))
            score[i] += MAJOR * len(marked[i])
    return labels, score


def faults(members: list[dict]) -> tuple[list[list[str]], list[float], dict]:
    """Lỗi từng ảnh (nhãn tiếng Việt), điểm lỗi, và thống kê phụ cho chấm điểm."""
    n = len(members)
    tracks = match_people(members)
    labels: list[list[str]] = [[] for _ in range(n)]
    score = [0.0] * n

    def add(i, text, w):
        labels[i].append(text)
        score[i] += w

    for pi, tr in enumerate(tracks):
        who = f"Người {pi + 1}" if len(tracks) > 1 else "Người"
        seen = [(i, members[i]["faces"][fi]) for i, fi in enumerate(tr) if fi is not None]
        if not seen or max(f["px"] for _, f in seen) < MIN_FACE_PX:
            continue
        rel = [(i, f) for i, f in seen if f["analyzed"] and f["px"] >= MIN_FACE_PX]
        if rel:
            best_eyes = max(f["eyes_open"] for _, f in rel)
            min_yaw = min(abs(f["yaw"]) for _, f in rel)
            min_look = min(f["look_away"] for _, f in rel)
            min_jaw = min(f["jaw_open"] for _, f in rel)
            min_odd = min(f["mouth_odd"] for _, f in rel)
            for i, f in rel:
                e = f["eyes_open"]
                if best_eyes < EYES_CLOSED:   # nhắm ở MỌI tấm: có thể cố ý, có thể chớp -> để user xem
                    add(i, f"{who}: nhắm mắt ở mọi tấm", MAJOR)
                elif best_eyes - e >= EYES_DROP:
                    if e < EYES_CLOSED_REL:
                        add(i, f"{who}: nhắm mắt", MAJOR)
                    else:
                        add(i, f"{who}: mắt lim dim", MINOR)
                if abs(f["yaw"]) - min_yaw >= YAW_TURN:
                    add(i, f"{who}: quay mặt đi", MAJOR)
                elif f["look_away"] - min_look >= LOOK_AWAY_REL:
                    add(i, f"{who}: không nhìn máy", MINOR / 2)
                if (f["jaw_open"] - min_jaw >= JAW_REL and f["smile"] < 0.3) or \
                        f["mouth_odd"] - min_odd >= MOUTH_ODD_REL:
                    add(i, f"{who}: miệng méo / đang nói", MINOR)
        big = [(i, f) for i, f in seen if f["px"] >= 2 * MIN_FACE_PX]
        best_sharp = max((f["sharpness"] for _, f in big), default=0.0)
        for i, f in big:
            if best_sharp - f["sharpness"] >= FACE_BLUR_REL:
                add(i, f"{who}: mặt bị mờ", MAJOR)
        # thấy mặt ở đa số tấm, tấm này mất mặt nhưng vẫn còn thân người ở đó -> quay đi / bị che
        if len(seen) >= max(2, (n + 1) // 2):
            ref = seen[0][1]["center"]
            for i, fi in enumerate(tr):
                if fi is None and _bodies_near(members[i], ref):
                    add(i, f"{who}: quay mặt đi / bị che", MAJOR)

    # đặc trưng biểu cảm TƯƠNG ĐỐI theo từng người: mắt/cười so với tấm tốt nhất của chính người đó
    eyes_rel = [0.0] * n
    smile_rel = [0.0] * n
    for tr in tracks:
        vals = {i: members[i]["faces"][fi] for i, fi in enumerate(tr)
                if fi is not None and members[i]["faces"][fi]["analyzed"]
                and members[i]["faces"][fi]["px"] >= MIN_FACE_PX}
        if len(vals) < 2:
            continue
        be = max(f["eyes_open"] for f in vals.values())
        bs = max(f["smile"] for f in vals.values())
        for i, f in vals.items():
            eyes_rel[i] = min(eyes_rel[i], f["eyes_open"] - be)
            smile_rel[i] += (f["smile"] - bs) / len(tracks)
    il, isc = intruders(members)
    for i in range(n):
        labels[i] += il[i]
        score[i] += isc[i]
    stats = {"tracks": tracks, "n_people": len(tracks), "eyes_rel": eyes_rel, "smile_rel": smile_rel}
    return labels, score, stats


# ---------------------------------------------------------------- đặc trưng để CHỌN ảnh
PICK_FEATURES = ["face_missing", "face_unread", "eye_gap_rel", "eyes_open_rel", "yaw_rel", "smile_rel",
                 "jaw_rel", "eye_sharp_rel", "face_size_rel", "pitch_rel"]


def _gap(f: dict):
    return (f["gap_l"] + f["gap_r"]) / 2 if "gap_l" in f else None


def pick_features(members: list[dict]) -> np.ndarray:
    """Mỗi ảnh: tổng theo từng NGƯỜI trong nhóm của độ chênh so với tấm tốt nhất của CHÍNH người đó,
    nhân trọng số theo cỡ mặt (cô dâu chú rể / người chính mặt to nặng hơn khách phía sau).
    Học trọng số từ nhãn chọn ảnh (tools/train_pick.py)."""
    n = len(members)
    X = np.zeros((n, len(PICK_FEATURES)))
    big = max((f["px"] for m in members for f in m["faces"]), default=1)
    for tr in match_people(members):
        fs = [members[i]["faces"][fi] if fi is not None else None for i, fi in enumerate(tr)]
        px = max((f["px"] for f in fs if f), default=0)
        if px < MIN_FACE_PX:
            continue
        w = min(1.0, px / big)
        an = [f for f in fs if f and f["analyzed"]]
        gaps = [g for g in (_gap(x) for x in an) if g is not None]
        for i, f in enumerate(fs):
            if f is None:                      # mất mặt người này: quay đi / bị che / ra khỏi khung
                X[i, 0] += w
                continue
            if not f["analyzed"] or not an:    # không đọc được mặt: KHÔNG coi là hoàn hảo
                X[i, 1] += w
                continue
            g = _gap(f)
            X[i, 2] += w * ((g - max(gaps)) if g is not None and gaps else 0.0)
            X[i, 3] += w * (f["eyes_open"] - max(x["eyes_open"] for x in an))
            X[i, 4] += w * (abs(f["yaw"]) - min(abs(x["yaw"]) for x in an)) / 30
            X[i, 5] += w * (f["smile"] - max(x["smile"] for x in an))
            X[i, 6] += w * (f["jaw_open"] - min(x["jaw_open"] for x in an)) * (f["smile"] < 0.3)
            X[i, 7] += w * (f.get("eye_sharp", 0.0) - max(x.get("eye_sharp", 0.0) for x in an))
            X[i, 8] += w * float(np.log(f["px"]) - np.log(max(x["px"] for x in an)))
            X[i, 9] += w * (abs(f["pitch"]) - min(abs(x["pitch"]) for x in an)) / 30
    return X
