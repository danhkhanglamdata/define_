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


def _tiny_diff(a, b) -> float:
    return float(np.abs(_tiny(a) - _tiny(b)).mean())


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
    a_poses = [p for p in a["poses"] if len(p.get("points", [])) >= 13]
    b_poses = [p for p in b["poses"] if len(p.get("points", [])) >= 13]
    for pa in a_poses:
        A, ca, sa = body(pa)
        if sa < 0.08 or min(A[1, 2], A[2, 2]) < 0.7:
            continue
        cand = [(np.linalg.norm(body(pb)[1] - ca), pb) for pb in b_poses]
        if not cand:
            continue
        d, pb = min(cand, key=lambda t: t[0])
        B, cb, sb = body(pb)
        # người có thể bước đi giữa 2 tấm (chú rể bước tới quỳ) -> cho lệch tới ~1 thân,
        # nhưng phải là cặp gần nhau nhất từ cả 2 phía để không ghép nhầm người bên cạnh
        back = min(np.linalg.norm(body(q)[1] - body(pb)[1]) for q in a_poses)
        if d > POSE_MATCH * max(sa, sb) or d > back + 1e-6 or sb < 0.08:
            continue
        size = max(sa, sb)
        ra, rb = A[:, :2] - ca, B[:, :2] - cb
        moves = [float(np.linalg.norm(ra[k] - rb[k]) / size)
                 for k in LIMBS if A[k, 2] > 0.8 and B[k, 2] > 0.8]
        if moves:
            worst = max(worst, max(moves))
    return worst


ID_SAME = 0.50        # SFace cosine: dưới mức này = người khác (đo trên ảnh cưới: cùng người 0.79-0.93, khác người <= 0.34)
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


def is_duplicate(a: dict, b: dict) -> bool:
    """Cùng 1 ảnh lưu lại / resize / nén lại (đối xứng, không dùng giờ chụp)."""
    d = min(_ham(a["phash"], b["phash"]), _ham(a["dhash"], b["dhash"]))
    if d > 4 or abs(a["aspect"] - b["aspect"]) >= 0.02 or float(np.dot(_emb(a), _emb(b))) < 0.97:
        return False
    if (a["width"], a["height"]) != (b["width"], b["height"]):
        return _tiny_diff(a, b) < 0.03          # bản resize: độ nét đo ở cỡ khác nên không so
    return (abs(a["subject_sharpness"] - b["subject_sharpness"]) < 0.35
            and abs(a["brightness"] - b["brightness"]) < 0.03 and _tiny_diff(a, b) < 0.02)


def _hard_diff(a: dict, b: dict) -> str:
    """Khác cảnh chắc chắn, không gì được bỏ qua: đổi khung, người khác, đổi tư thế.
    Xét CẢ HAI chiều (kết quả không phụ thuộc ảnh nào đứng trước / tên file)."""
    if (a["aspect"] > 1.05) != (b["aspect"] > 1.05):
        return "đổi khung ngang/dọc"
    for x, y in ((a, b), (b, a)):
        idc = identity_changed(x, y)
        if idc is not None and idc < ID_SAME:
            return f"người khác ({idc:.2f})"
    pc = max(pose_change(a, b), pose_change(b, a))
    if pc > POSE_LIMB_DIFF:
        return f"tư thế khác ({pc:.2f})"
    return ""


def _soft_diff(a: dict, b: dict) -> str:
    """Khác biệt có thể chỉ là người phía sau / máy xê dịch."""
    if people_changed(a, b):
        return "số người khác nhau"
    for x, y in ((a, b), (b, a)):
        rmax, rmed = region_change(x, y)
        thr = REGION_DIFF_PEOPLE if (a["faces"] or b["faces"]) else REGION_DIFF
        if rmax > thr and rmax / rmed > REGION_RATIO:
            return f"nội dung vùng khác ({rmax:.2f})"
    return ""


def compare(a: dict, b: dict) -> dict:
    """Trả về {"sim": 0..1, "same": bool, "duplicate": bool, "why": str}. Đối xứng."""
    cos = float(np.dot(_emb(a), _emb(b)))
    if is_duplicate(a, b):
        return {"sim": max(0.97, cos), "same": True, "duplicate": True, "why": "trùng"}
    why = _hard_diff(a, b) or _soft_diff(a, b)
    return {"sim": cos, "same": not why, "duplicate": False, "why": why}


# Gom nhóm CHỈ theo nội dung ảnh, trên toàn bộ thư mục. KHÔNG dùng thời gian chụp
# (user: tên file / giờ chụp / thứ tự không được quyết định 2 ảnh có cùng cảnh hay không).
# ngưỡng giống tổng thể: Settings.similar_threshold (0.85)
# Đường dự phòng khi không có mô hình cặp: cùng nhân vật chính, cùng chỗ đứng, chỉ đổi người phía sau.
# (Đổi vật cầm trên tay, vd. bê lần lượt từng lẵng/mâm lễ = KHÁC cảnh: mô hình cặp học điều này.)
# Nhận theo mặt người chính thay vì cả khung hình.
SUBJECT_SIM = 0.70        # cặp nối 2 nhóm (đường 'cùng nhân vật') phải cùng bối cảnh rõ
SUBJECT_FLOOR = 0.55      # mọi cặp chéo trong nhóm gộp cũng không được khác bối cảnh hẳn
SUBJECT_PX = 0.75         # nhân vật chính = mặt >= 75% mặt lớn nhất
SUBJECT_ID = ID_SAME      # SFace: cùng một người
SUBJECT_LIMBS = [3, 4, 9, 10, 11, 12]   # khuỷu, gối, cổ chân (đơn vị: bề rộng vai)
SUBJECT_WRISTS = [5, 6]   # cổ tay: cho lệch nhiều hơn (máy xê dịch) nhưng giơ ngón cái / tạo dáng tay = khác
WRIST_DIFF = 1.2
SUBJECT_SCALE = 1.3       # cỡ mặt (khoảng cách máy) gần như không đổi


def _subjects(f: dict) -> list[dict]:
    fs = [x for x in f.get("faces", []) if x.get("id") and x.get("det_score", 1.0) >= 0.8]
    if not fs:
        return []
    big = max(x["px"] for x in fs)
    return [x for x in fs if x["px"] >= max(80, SUBJECT_PX * big)]


def _pose_at(f: dict, face: dict):
    """Khung xương của đúng người có khuôn mặt này (mũi gần tâm mặt nhất)."""
    best, bd = None, 0.06
    for p in f.get("poses", []):
        P = np.asarray(p["points"], dtype=float)
        if P[0, 2] < 0.5:
            continue
        d = float(np.hypot(P[0, 0] - face["center"][0], P[0, 1] - face["center"][1]))
        if d < bd:
            best, bd = P, d
    return best


def _limb_move(A: np.ndarray, B: np.ndarray) -> float | None:
    """Đổi tư thế của 1 người (đã khử dịch chuyển), đơn vị = chiều dài thân."""
    if min(A[1, 2], A[2, 2], B[1, 2], B[2, 2]) < 0.7:
        return None
    ca, cb = A[[1, 2], :2].mean(0), B[[1, 2], :2].mean(0)
    size = max(np.linalg.norm(A[1, :2] - A[2, :2]), np.linalg.norm(B[1, :2] - B[2, :2]))
    if size < 0.04:
        return None
    def mv(ks):
        return [float(np.linalg.norm((A[k, :2] - ca) - (B[k, :2] - cb)) / size)
                for k in ks if A[k, 2] > 0.8 and B[k, 2] > 0.8]
    moves = mv(SUBJECT_LIMBS) + [m * POSE_LIMB_DIFF / WRIST_DIFF for m in mv(SUBJECT_WRISTS)]
    return max(moves) if moves else None


def person_pose_change(a: dict, b: dict) -> float:
    """Đổi tư thế lớn nhất của từng người, ghép người theo KHUÔN MẶT (không theo vị trí),
    nên bắt được cả khi người bước sang chỗ khác. Đơn vị đã quy về POSE_LIMB_DIFF."""
    worst = 0.0
    fb_all = [x for x in b.get("faces", []) if x.get("id") and x["px"] >= 80]
    for fa in a.get("faces", []):
        if not fa.get("id") or fa["px"] < 80 or not fb_all:
            continue
        va = _idv(fa["id"])
        c, fb = max(((float(va @ _idv(x["id"])), x) for x in fb_all), key=lambda t: t[0])
        if c < ID_SAME:
            continue
        A, B = _pose_at(a, fa), _pose_at(b, fb)
        if A is None or B is None:
            continue
        m = _limb_move(A, B)
        if m is not None:
            worst = max(worst, m)
    return worst


def _same_subjects_dir(a: dict, b: dict) -> bool:
    sa, sb = _subjects(a), _subjects(b)
    if not sa or len(sa) != len(sb) or len(sa) > 4:
        return False
    used = set()
    for fa in sa:
        va = _idv(fa["id"])
        best, k = -1.0, None
        for j, fb in enumerate(sb):
            if j in used or not 1 / SUBJECT_SCALE <= fb["px"] / fa["px"] <= SUBJECT_SCALE:
                continue
            c = float(va @ _idv(fb["id"]))
            if c > best:
                best, k = c, j
        if k is None or best < SUBJECT_ID:
            return False
        used.add(k)
        A, B = _pose_at(a, fa), _pose_at(b, sb[k])
        mv = _limb_move(A, B) if A is not None and B is not None else None
        if mv is None or mv > POSE_LIMB_DIFF:   # không đo được tư thế = không chắc -> tách
            return False
    return True


def same_subjects(a: dict, b: dict) -> bool:
    """Cùng (các) nhân vật chính — nhận theo khuôn mặt — cùng tư thế, cỡ gần như nhau.
    Vị trí trong khung được phép đổi (máy xê dịch / người bước sang), người nhỏ phía sau được
    bỏ qua. (Đường dự phòng; mô hình cặp còn tách khi đổi vật cầm trên tay.) Xét cả 2 chiều; không chắc thì False (tách)."""
    if (a.get("aspect", 1.0) > 1.05) != (b.get("aspect", 1.0) > 1.05):
        return False
    return _same_subjects_dir(a, b) and _same_subjects_dir(b, a)


NEIGHBORS = 40
# Ghép 2 nhóm: cặp nối phải "cùng cảnh"; xác suất TRUNG BÌNH mọi cặp chéo >= AVG_PROB và không cặp
# nào < VETO_PROB (chắc chắn khác: người khác, đổi cử chỉ, đổi vật cầm). Chọn trên 901 cặp duyệt bằng mắt
# (3 album: cưới, điện thoại, sự kiện sân khấu), 5 cách chia: khớp 91.1% +- 0.9 ở phần giữ riêng.
LINKAGE = "average"
AVG_PROB = 0.5
VETO_PROB = 0.2


from . import pairmodel  # noqa: E402  (pairmodel dùng các hàm ở trên)


def _sim_matrix(feats: list[dict]) -> np.ndarray:
    n = len(feats)
    if all("emb" in f for f in feats):
        E = np.stack([_emb(f) for f in feats]).astype(np.float32)
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
        return E @ E.T
    M = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = compare(feats[i], feats[j])["sim"]
    return M


def build_groups(feats: list[dict], s: Settings) -> list[dict]:
    """(bọc) Ma trận nhỏ (256x64) chạy 1 luồng BLAS nhanh hơn ~40 lần so với để BLAS tự chia luồng."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return _build_groups(feats, s)
    with threadpool_limits(1):
        return _build_groups(feats, s)


def _build_groups(feats: list[dict], s: Settings) -> list[dict]:
    """Gom ảnh cùng cảnh trên toàn thư mục, CHỈ theo nội dung (không giờ chụp, tên hay thứ tự file).

    Hai ảnh "cùng cảnh" (pair_ok) khi không có khác biệt chắc chắn (đổi khung, người khác,
    đổi tư thế) và:
      - giống tổng thể >= similar_threshold và không khác nội dung chi tiết, hoặc
      - cùng nhân vật chính, cùng tư thế, cùng vật cầm tay (bỏ qua người phía sau / máy xê dịch).
    Ghép nhóm theo cặp giống nhất trước; hai nhóm chỉ được ghép khi MỌI cặp chéo đều cùng cảnh
    (complete linkage) -> không nối dây A~B~C khi A khác C. Phân vân thì tách."""
    n = len(feats)
    if n == 0:
        return []
    M = _sim_matrix(feats)
    link = s.similar_threshold
    cache: dict = {}
    probs: dict = {}

    def pair_ok(i: int, j: int) -> tuple[bool, bool]:
        """(cùng cảnh, trùng y hệt) — đối xứng, có cache."""
        k = (i, j) if i < j else (j, i)
        if k in cache:
            return cache[k]
        a, b, sim = feats[i], feats[j], float(M[i, j])
        res = (False, False)
        model = pairmodel.load() if "emb" in a else None
        if sim >= SUBJECT_FLOOR:
            if "emb" in a and is_duplicate(a, b):
                res = (True, True)
            elif model is not None:
                # mô hình học từ các cặp đã duyệt bằng mắt (xem pairmodel.py)
                hard = (a["aspect"] > 1.05) != (b["aspect"] > 1.05)
                pr = 0.0 if hard else pairmodel.prob_same(a, b, sim)
                probs[k] = pr
                res = (pr >= model["threshold"], False)
            elif sim >= link:
                c = compare(a, b)
                res = (c["same"] or (c["why"] in _SOFT_WHY(c["why"]) and same_subjects(a, b)), c["duplicate"])
            elif same_subjects(a, b) and not _hard_diff(a, b):
                res = (True, False)
        cache[k] = res
        return res

    owner = list(range(n))
    groups = {i: {"members": [i], "similarity": 1.0, "_dup": True} for i in range(n)}
    failed: set = set()
    low = min(link, SUBJECT_SIM)
    # ứng viên: mỗi ảnh chỉ xét K ảnh giống nó nhất (thư mục vài nghìn ảnh vẫn nhanh)
    K = min(n - 1, NEIGHBORS)
    cand = set()
    if K > 0:
        nb = np.argpartition(-M, kth=K, axis=1)[:, :K + 1]
        for i in range(n):
            for j in nb[i]:
                j = int(j)
                if j != i and M[i, j] >= low:
                    cand.add((i, j) if i < j else (j, i))
    pairs = sorted(cand, key=lambda p: -M[p])
    for i, j in pairs:
        sim = float(M[i, j])
        gi, gj = owner[i], owner[j]
        if gi == gj:
            continue
        A, B = groups[gi]["members"], groups[gj]["members"]
        sig = (min(gi, gj), max(gi, gj), len(A), len(B))
        if sig in failed:
            continue
        cross = sorted(((a, b) for a in A for b in B), key=lambda p: M[p[0], p[1]])  # khác nhất trước
        ok, dup = True, True
        if LINKAGE == "average" and pairmodel.load() is not None and "emb" in feats[i]:
            # cặp nối phải "cùng cảnh"; cả nhóm: xác suất trung bình đủ cao, không cặp nào chắc chắn khác
            if not pair_ok(i, j)[0]:
                ok = False
            tot = 0.0
            for a, b in cross:
                same, d = pair_ok(a, b)
                pr = 1.0 if d else probs.get((a, b) if a < b else (b, a), 0.0)
                if pr < VETO_PROB:
                    ok = False
                    break
                tot += pr
                dup = dup and d
            if ok and tot / len(cross) < AVG_PROB:
                ok = False
        else:
            for a, b in cross:
                same, d = pair_ok(a, b)
                if not same:
                    ok = False
                    break
                dup = dup and d
        if not ok:
            failed.add(sig)
            continue
        g, h = groups[gi], groups.pop(gj)
        g["members"] = A + B
        g["similarity"] = min(g["similarity"], h["similarity"], sim)
        g["_dup"] = g["_dup"] and h["_dup"] and dup
        for b in B:
            owner[b] = gi
    out = []
    for g in groups.values():
        g["members"] = sorted(g["members"], key=lambda i: feats[i].get("path", ""))   # chỉ để hiển thị
        g["kind"] = "single" if len(g["members"]) == 1 else ("duplicate" if g["_dup"] else "similar")
        g.pop("_dup", None)
        g["similarity"] = round(float(g["similarity"]), 4)
        out.append(g)
    out.sort(key=lambda g: feats[g["members"][0]].get("path", ""))
    for f in feats:
        f.pop("_e", None)
        f.pop("_t", None)
    return out


def _SOFT_WHY(why: str) -> tuple:
    """Lý do 'mềm' mà 'cùng nhân vật chính' được phép bỏ qua (KHÔNG gồm người khác / tư thế)."""
    return (why,) if why.startswith(("số người khác nhau", "nội dung vùng khác")) else ()
