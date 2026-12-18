"""Đo mức độ giống nhau giữa 2 ảnh (0..1) và gom nhóm. Ba tầng (SPEC mục 3):

1. Hash (pHash/dHash)            -> bắt ảnh trùng y hệt (UC1)
2. Embedding DINOv2 (cosine)     -> cùng bối cảnh hay không
3. So nội dung chi tiết          -> phân biệt "giơ tay / hạ tay" (UC4):
   số người, khung xương từng người, khác biệt theo vùng sau khi căn chỉnh.
Nguyên tắc: khi phân vân thì TÁCH nhóm (giữ thừa an toàn hơn mất cảnh).
"""
from __future__ import annotations

import cv2
import imagehash

import numpy as np

from ..config import Settings
from .features import TINY, unpack

# ngưỡng nội dung (sẽ tinh chỉnh với dữ liệu thật của user)
POSE_LIMB_DIFF = 1.00     # dịch chuyển khuỷu/cổ tay/gối/cổ chân, tính theo chiều dài thân
REGION_DIFF = 0.30        # khác biệt của vùng thay đổi nhiều nhất (0..1) — ảnh không người
REGION_DIFF_PEOPLE = 0.40 # ảnh có người: người cử động nhẹ là bình thường, chỉ tách khi đổi hẳn
REGION_RATIO = 3.0        # ... so với mức khác biệt trung vị (thay đổi cục bộ, không phải toàn ảnh)
POSE_MATCH = 1.0
LIMBS = [3, 4, 5, 6, 9, 10, 11, 12]   # chỉ số trong POSE_POINTS: khuỷu, cổ tay, gối, cổ chân


def _ham(a: str, b: str) -> int:
    return imagehash.hex_to_hash(a) - imagehash.hex_to_hash(b)


def _emb(f):
    if "_e" not in f:
        f["_e"] = unpack(f["emb"], np.float16).astype(np.float32)
    return f["_e"]


def _tiny(f):
    if "_t" not in f:
        f["_t"] = unpack(f["tiny"], np.uint8, (TINY, TINY)).astype(np.float32) / 255.0
    return f["_t"]


def _people_count(f) -> int:
    return max(len(f["faces"]), len(f["poses"]))


def people_changed(a: dict, b: dict) -> bool:
    """Thêm/bớt người. Đếm theo mặt (YuNet ổn định); khung xương hay đếm thiếu trong ảnh nhóm
    nên chỉ dùng để xác nhận. Mất 1 mặt mà thân vẫn còn = quay đi (lỗi), không phải đổi cảnh."""
    fa, fb = len(a["faces"]), len(b["faces"])
    if fa == fb:
        return False
    # ảnh nhóm đông: máy dò mặt hay lệch 1-2 mặt (người cúi / bị che) -> cho phép lệch ~25%
    if max(fa, fb) >= 4:
        return abs(fa - fb) > max(1, round(0.15 * max(fa, fb)))
    if abs(fa - fb) >= 2:
        return True
    # chỉ đếm thân tìm độc lập trên cả ảnh (thân tìm theo mặt thì đương nhiên đổi theo số mặt)
    pa = sum(not p.get("from_face") for p in a["poses"])
    pb = sum(not p.get("from_face") for p in b["poses"])
    return (fa - fb) * (pa - pb) > 0   # số thân thay đổi cùng chiều với số mặt


def pose_change(a: dict, b: dict) -> float:
    """Thay đổi tư thế lớn nhất giữa các người được khớp, đơn vị = chiều dài thân
    (max(bề rộng vai, vai->hông)). Chỉ xét người đủ lớn và điểm khớp nhìn rõ ở cả 2 ảnh,
    vì khung xương của người nhỏ/ảnh mờ rất nhiễu."""
    def body(p):
        P = np.asarray(p["points"], dtype=float)
        sh = P[[1, 2], :2].mean(0)
        hip_ok = P[7, 2] > 0.5 and P[8, 2] > 0.5
        torso = np.linalg.norm(P[[7, 8], :2].mean(0) - sh) if hip_ok else 0.0
        size = max(np.linalg.norm(P[1, :2] - P[2, :2]), torso)
        return P, sh, size

    worst = 0.0
    for pa in a["poses"]:
        A, ca, sa = body(pa)
        if sa < 0.08 or min(A[1, 2], A[2, 2]) < 0.7:
            continue
        cand = [(np.linalg.norm(body(pb)[1] - ca), pb) for pb in b["poses"]]
        if not cand:
            continue
        d, pb = min(cand, key=lambda t: t[0])
        B, cb, sb = body(pb)
        # người có thể bước đi giữa 2 tấm (chú rể bước tới quỳ) -> cho lệch tới ~1 thân,
        # nhưng phải là cặp gần nhau nhất từ cả 2 phía để không ghép nhầm người bên cạnh
        back = min(np.linalg.norm(body(q)[1] - body(pb)[1]) for q in a["poses"])
        if d > POSE_MATCH * max(sa, sb) or d > back + 1e-6 or sb < 0.08:
            continue
        size = max(sa, sb)
        ra, rb = A[:, :2] - ca, B[:, :2] - cb
        moves = [float(np.linalg.norm(ra[k] - rb[k]) / size)
                 for k in LIMBS if A[k, 2] > 0.8 and B[k, 2] > 0.8]
        if moves:
            worst = max(worst, max(moves))
    return worst


ID_SAME = 0.30        # SFace cosine: dưới mức này = người khác (khuyến nghị của OpenCV: 0.363)
ID_MAX_YAW = 20


def _main_faces(f: dict) -> list[dict]:
    fs = [x for x in f.get("faces", []) if x.get("id")]
    if not fs:
        return []
    big = max(x["px"] for x in fs)
    return [x for x in fs if x["px"] >= max(60, 0.5 * big) and abs(x.get("yaw", 0)) <= ID_MAX_YAW
            and x.get("det_score", 1.0) >= 0.9]


def _idv(sid: str) -> np.ndarray:
    return unpack(sid, np.float16).astype(np.float32)


def identity_changed(a: dict, b: dict) -> float | None:
    """Có người chính bị thay bằng người khác ở cùng chỗ không (khách lần lượt chụp với cô dâu)?
    Trả về độ giống thấp nhất của người chính với bất kỳ ai ở tấm kia, chỉ xét mặt nhìn thẳng, rõ."""
    ma, mb = _main_faces(a), _main_faces(b)
    if not ma or not mb:
        return None
    allb = [_idv(x["id"]) for x in b["faces"] if x.get("id")]
    worst = None
    for fa in ma:
        near = [fb for fb in mb if abs(fb["center"][0] - fa["center"][0]) < 0.12
                and abs(fb["center"][1] - fa["center"][1]) < 0.18]
        if not near:
            continue
        va = _idv(fa["id"])
        best = max(float(va @ vb) for vb in allb)
        worst = best if worst is None else min(worst, best)
    return worst


def region_change(a: dict, b: dict) -> tuple[float, float]:
    """Căn chỉnh 2 ảnh thu nhỏ (dịch chuyển nhẹ do cầm máy) rồi đo khác biệt theo vùng 8x8."""
    A, B = _tiny(a), _tiny(b)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(A, B, warp, cv2.MOTION_TRANSLATION,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-4))
        B = cv2.warpAffine(B, warp, (TINY, TINY), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REFLECT)
    except cv2.error:
        pass
    # chuẩn hoá độ sáng để ảnh khác phơi sáng không bị coi là khác nội dung
    A = (A - A.mean()) / (A.std() + 1e-6)
    B = (B - B.mean()) / (B.std() + 1e-6)
    m = 4  # bỏ viền (vùng bị dịch khi căn chỉnh)
    D = np.abs(A - B)[m:-m, m:-m]
    k = 7
    h = D.shape[0] // k
    blocks = D[:h * k, :h * k].reshape(k, h, k, h).mean(axis=(1, 3)) / 4.0
    return float(blocks.max()), float(np.median(blocks) + 1e-3)


def compare(a: dict, b: dict) -> dict:
    """Trả về {"sim": 0..1, "same": bool, "duplicate": bool, "why": str}."""
    d = min(_ham(a["phash"], b["phash"]), _ham(a["dhash"], b["dhash"]))
    cos = float(np.dot(_emb(a), _emb(b)))
    # "trùng" = cùng ảnh lưu lại / resize / nén lại: phải giống cả độ nét lẫn độ sáng,
    # nếu không thì là ảnh chụp liên tiếp (1 tấm mờ, 1 tấm nét) -> để UC2/UC3 chấm chất lượng
    dup = (d <= 4 and cos >= 0.97 and abs(a["aspect"] - b["aspect"]) < 0.02
           and abs(a["subject_sharpness"] - b["subject_sharpness"]) < 0.35
           and abs(a["brightness"] - b["brightness"]) < 0.03
           # ảnh chụp liên tiếp (burst) cách nhau >= 0.05s: KHÔNG phải trùng, phải chấm biểu cảm
           and abs(a["timestamp"] - b["timestamp"]) < 0.05)
    if dup:
        return {"sim": max(0.97, cos), "same": True, "duplicate": True, "why": "trùng"}
    sim = cos
    if (a["aspect"] > 1.05) != (b["aspect"] > 1.05):
        return {"sim": sim, "same": False, "duplicate": False, "why": "đổi khung ngang/dọc"}
    if people_changed(a, b):
        return {"sim": sim, "same": False, "duplicate": False, "why": "số người khác nhau"}
    idc = identity_changed(a, b)
    if idc is not None and idc < ID_SAME:
        return {"sim": sim, "same": False, "duplicate": False, "why": f"người khác ({idc:.2f})"}
    pc = pose_change(a, b)
    if pc > POSE_LIMB_DIFF:
        return {"sim": sim, "same": False, "duplicate": False, "why": f"tư thế khác ({pc:.2f})"}
    rmax, rmed = region_change(a, b)
    thr = REGION_DIFF_PEOPLE if (a["faces"] or b["faces"]) else REGION_DIFF
    if rmax > thr and rmax / rmed > REGION_RATIO:
        return {"sim": sim, "same": False, "duplicate": False, "why": f"nội dung vùng khác ({rmax:.2f})"}
    return {"sim": sim, "same": True, "duplicate": False, "why": ""}


LONG_GAP_SECONDS = 60.0   # cách xa hơn max_gap_seconds vẫn có thể cùng cảnh nếu gần như y hệt
LONG_GAP_SIM = 0.95
# Cùng nhân vật chính, cùng chỗ đứng, chỉ đổi đồ trên tay / người phía sau (vd. bố mẹ đỡ lần lượt
# từng khay lễ): user coi là CÙNG cảnh, giữ 1 ảnh. Nhận theo mặt người chính thay vì cả khung hình.
SUBJECT_SIM = 0.55        # embedding vẫn phải cùng bối cảnh
SUBJECT_PX = 0.75         # nhân vật chính = mặt >= 75% mặt lớn nhất
SUBJECT_ID = 0.35         # SFace: cùng một người
SUBJECT_MOVE = (0.08, 0.10)
SUBJECT_SCALE = 1.3       # cỡ mặt (khoảng cách máy) gần như không đổi


def _subjects(f: dict) -> list[dict]:
    fs = [x for x in f.get("faces", []) if x.get("id") and x.get("det_score", 1.0) >= 0.8]
    if not fs:
        return []
    big = max(x["px"] for x in fs)
    return [x for x in fs if x["px"] >= max(80, SUBJECT_PX * big)]


def same_subjects(a: dict, b: dict) -> bool:
    """Mọi nhân vật chính của 2 ảnh là cùng người, cùng chỗ, cùng cỡ (bỏ qua người phía sau)."""
    if (a.get("aspect", 1.0) > 1.05) != (b.get("aspect", 1.0) > 1.05):
        return False
    sa, sb = _subjects(a), _subjects(b)
    if not sa or len(sa) != len(sb) or len(sa) > 4:
        return False
    used = set()
    for fa in sa:
        va = _idv(fa["id"])
        best, k = -1.0, None
        for j, fb in enumerate(sb):
            if j in used:
                continue
            if (abs(fb["center"][0] - fa["center"][0]) > SUBJECT_MOVE[0]
                    or abs(fb["center"][1] - fa["center"][1]) > SUBJECT_MOVE[1]):
                continue
            r = fb["px"] / fa["px"]
            if not 1 / SUBJECT_SCALE <= r <= SUBJECT_SCALE:
                continue
            c = float(va @ _idv(fb["id"]))
            if c > best:
                best, k = c, j
        if k is None or best < SUBJECT_ID:
            return False
        used.add(k)
    return pose_change(a, b) <= POSE_LIMB_DIFF


def sim_threshold(gap: float, s: Settings) -> float:
    """Ngưỡng giống nhau theo khoảng cách thời gian: chụp càng sát nhau thì càng chấp nhận
    đổi khung/góc máy (user: cùng người, cùng hành động, vài giây sau = cùng cảnh)."""
    if gap <= 2:
        return s.similar_threshold - 0.10
    if gap <= 6:
        return s.similar_threshold - 0.07
    if gap <= s.max_gap_seconds:
        return s.similar_threshold
    # chụp lại cùng bố cục sau một lúc (chờ khách chỉnh trang phục...): chỉ ghép khi gần như y hệt
    return LONG_GAP_SIM if gap <= LONG_GAP_SECONDS else 2.0


def build_groups(feats: list[dict], s: Settings, lookback: int = 4) -> list[dict]:
    """Xét ảnh theo thời gian chụp, 2 lượt:
    1) nhóm lõi với ngưỡng chuẩn: ảnh vào nhóm nếu giống ảnh gần nhất (>= ngưỡng) VÀ cùng nội dung
       với mọi ảnh trong nhóm (tránh chuỗi giơ tay -> lưng chừng -> hạ tay);
    2) ghép nhóm lân cận với ngưỡng nới theo thời gian (chụp sát nhau, máy xê dịch/đổi góc nhẹ).
    Làm 2 lượt để ảnh "lưng chừng" không chiếm chỗ trước rồi chặn các tấm thật sự giống nhau."""
    order = sorted(range(len(feats)), key=lambda i: (feats[i]["timestamp"], feats[i]["path"]))
    cache: dict = {}

    def cmp(i, j):
        if (i, j) not in cache:          # compare() không đối xứng (căn ảnh j theo ảnh i)
            cache[(i, j)] = compare(feats[i], feats[j])
        return cache[(i, j)]

    def gap_of(g, members):
        return min(abs(feats[i]["timestamp"] - feats[j]["timestamp"]) for i in members for j in g["members"])

    groups: list[dict] = []
    for i in order:
        placed = False
        for g in reversed(groups[-lookback:]):
            gap = gap_of(g, [i])
            if gap > LONG_GAP_SECONDS:
                continue
            cs = [cmp(i, j) for j in g["members"][-8:]]
            best = max(c["sim"] for c in cs)
            thr = s.similar_threshold if gap <= s.max_gap_seconds else LONG_GAP_SIM
            if best >= thr and all(c["same"] for c in cs):
                g["members"].append(i)
                g["similarity"] = min(g["similarity"], best)
                g["_dup"] = g["_dup"] and all(c["duplicate"] for c in cs)
                placed = True
                break
        if not placed:
            groups.append({"members": [i], "similarity": 1.0, "_dup": True})

    # lượt 2: ghép nhóm k vào một nhóm đứng trước (trong lookback) nếu mọi cặp chéo cùng nội dung
    merged: list[dict] = []
    for g in groups:
        target = None
        for h in reversed(merged[-lookback:]):
            gap = gap_of(h, g["members"])
            if gap > LONG_GAP_SECONDS:
                continue
            cs = [cmp(i, j) for i in g["members"][:8] for j in h["members"][-8:]]
            best = max(c["sim"] for c in cs)
            if best >= sim_threshold(gap, s) and all(c["same"] for c in cs):
                target = (h, cs, best)
                break
            # cùng nhân vật chính đứng yên một chỗ, chỉ đổi vật cầm / người nền
            if (best >= SUBJECT_SIM
                    and all(same_subjects(feats[j], feats[i]) for i in g["members"][:8]
                            for j in h["members"][-8:])):
                target = (h, cs, best)
                break
        if target:
            h, cs, best = target
            h["members"] = sorted(h["members"] + g["members"],
                                  key=lambda i: (feats[i]["timestamp"], feats[i]["path"]))
            h["similarity"] = min(h["similarity"], g["similarity"], best)
            h["_dup"] = h["_dup"] and g["_dup"] and all(c["duplicate"] for c in cs)
        else:
            merged.append(g)
    groups = merged
    for g in groups:
        g["kind"] = "single" if len(g["members"]) == 1 else ("duplicate" if g.pop("_dup") else "similar")
        g.pop("_dup", None)
        g["similarity"] = round(float(g["similarity"]), 4)
    for f in feats:
        f.pop("_e", None)
        f.pop("_t", None)
    return groups
