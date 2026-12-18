"""Luồng chính: quét thư mục -> trích đặc trưng (cache) -> gom nhóm -> chấm điểm -> session.json."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Callable, Optional

from ..config import IMAGE_EXTS, Settings

WORK = ".culler"
FLUSH_EVERY = 50
SESSION_LOCK = threading.RLock()   # bảo vệ đọc-sửa-ghi session.json (trong 1 tiến trình)


# ------------------------------------------------------------------ tiện ích file
def work_dir(folder: Path) -> Path:
    d = Path(folder) / WORK
    d.mkdir(parents=True, exist_ok=True)
    return d


def atomic_write_text(path: Path, text: str, retries: int = 8):
    """Ghi tạm rồi thay thế; thử lại khi Windows báo PermissionError (file đang bị quét/đọc)."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    for attempt in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == retries - 1:
                try:
                    tmp.unlink()
                except OSError:
                    pass
                raise
            time.sleep(0.05 * (attempt + 1))


def session_id_for(folder: Path) -> str:
    return hashlib.sha1(str(Path(folder).resolve()).encode("utf-8")).hexdigest()[:12]


def group_key(paths: list[str]) -> str:
    return hashlib.sha1("\n".join(sorted(paths)).encode("utf-8")).hexdigest()[:16]


# ------------------------------------------------------------------ session
def session_path(folder: Path) -> Path:
    return Path(folder).resolve() / WORK / "session.json"


def load_session(folder: Path) -> Optional[dict]:
    p = session_path(folder)
    with SESSION_LOCK:
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))


def save_session(folder: Path, session: dict):
    with SESSION_LOCK:
        work_dir(Path(folder).resolve())
        atomic_write_text(session_path(folder), json.dumps(session, ensure_ascii=False))


def update_session(folder: Path, fn: Callable[[dict], object]):
    """Đọc-sửa-ghi trong một khoá. fn(session) sửa tại chỗ, giá trị trả về được trả ra."""
    with SESSION_LOCK:
        sess = load_session(folder)
        if sess is None:
            raise FileNotFoundError("Chưa có phiên làm việc cho thư mục này")
        res = fn(sess)
        save_session(folder, sess)
        return res


# ------------------------------------------------------------------ quét thư mục
def scan(folder: Path, out_dir: Optional[Path] = None) -> list[Path]:
    folder = Path(folder).resolve()
    skip = Path(out_dir).resolve() if out_dir else None
    found = []
    for root, dirs, files in os.walk(folder):
        keep = []
        for d in dirs:
            if d.startswith("."):
                continue
            if skip is not None and (Path(root) / d).resolve() == skip:
                continue
            keep.append(d)
        dirs[:] = keep
        for f in files:
            if f.startswith("."):
                continue
            if Path(f).suffix.lower() in IMAGE_EXTS:
                found.append(Path(root) / f)
    return sorted(found)


# ------------------------------------------------------------------ cache đặc trưng
def _cache_key(p: Path, st: os.stat_result, settings: Settings) -> str:
    # đổi phiên bản đặc trưng / kích thước phân tích -> phân tích lại
    from ..engine import features
    FEATURE_VERSION = getattr(features, "FEATURE_VERSION", 0)
    return (f"{p}|{st.st_mtime_ns}|{st.st_size}|{settings.analysis_size}|{settings.face_size}"
            f"|v{FEATURE_VERSION}")


def _load_cache(f: Path) -> dict:
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _job(path: str, settings: Settings):
    from ..engine import features
    try:
        return path, features.extract(path, settings), None
    except Exception as e:  # ảnh hỏng không làm dừng cả lô
        return path, None, f"{type(e).__name__}: {e}"


def _worker_init(settings: Settings):
    from ..engine import models
    models.init_worker(settings)



CRASH_MSG = "Ảnh làm tiến trình phân tích bị dừng đột ngột (ảnh lỗi hoặc thiếu RAM), đã bỏ qua"
WORKER_RAM_MB = 1300   # mỗi tiến trình nạp đủ model + 1 ảnh lớn: ~1 GB đo trên ảnh 33 MP


def _ram_workers() -> int:
    """Số tiến trình tối đa mà RAM còn trống cho phép (không đo được thì không giới hạn)."""
    try:
        import psutil
        avail = psutil.virtual_memory().available
    except Exception:
        try:
            with open("/proc/meminfo") as f:
                info = {l.split(":")[0]: int(l.split()[1]) * 1024 for l in f}
            avail = info["MemAvailable"]
        except Exception:
            return 1 << 30
    return max(1, int(avail // (WORKER_RAM_MB * 2**20)))


def _new_pool(n: int, settings: Settings) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn"),
                               initializer=_worker_init, initargs=(settings,))


def _run_pool(todo: list[str], settings: Settings, workers: int, record) -> None:
    """Chạy song song; nếu một tiến trình con chết đột ngột (BrokenProcessPool), không
    bỏ cả lô: chạy lại từng ảnh đang dở trong một tiến trình riêng để tìm đúng ảnh gây
    lỗi (ghi lỗi cho ảnh đó), rồi tiếp tục song song với số luồng giảm dần."""
    remaining = list(todo)
    while remaining:
        finished = set()
        try:
            with _new_pool(workers, settings) as ex:
                futs = {ex.submit(_job, p, settings): p for p in remaining}
                for fu in as_completed(futs):
                    res = fu.result()
                    record(*res)
                    finished.add(futs[fu])
            return
        except BrokenProcessPool:
            remaining = [p for p in remaining if p not in finished]
        # các ảnh đang dở nằm ở đầu hàng đợi: thử từng ảnh một, tiến trình riêng
        suspects, remaining = remaining[:workers + 2], remaining[workers + 2:]
        crashed = False
        with _new_pool(1, settings) as ex1:
            pool = ex1
            for p in suspects:
                try:
                    record(*pool.submit(_job, p, settings).result())
                except BrokenProcessPool:
                    record(p, None, CRASH_MSG)
                    crashed = True
                    pool.shutdown(wait=False)
                    pool = _new_pool(1, settings)
            if pool is not ex1:
                pool.shutdown()
        if not crashed:          # không ảnh nào tự gây lỗi: nhiều khả năng thiếu RAM
            workers = max(1, workers - 1)


# ---- dữ liệu hình học lớn (patch token DINOv2 + điểm ORB): mỗi ảnh 1 file .npz cạnh cache
def _save_geo(geo_dir: Path, key: str, geo: dict) -> str:
    import numpy as np
    geo_dir.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha1(key.encode("utf-8")).hexdigest()[:20] + ".npz"
    tmp = geo_dir / (name + ".part")
    with open(tmp, "wb") as fh:
        np.savez(fh, **geo)
    os.replace(tmp, geo_dir / name)
    return name


def _attach_geo(feat: dict, geo_dir: Path) -> None:
    """Gắn đường dẫn tuyệt đối (không lưu vào cache, vì thư mục có thể bị chuyển chỗ)."""
    name = feat.get("geo")
    if name and (geo_dir / name).is_file():
        feat["_geo_path"] = str(geo_dir / name)
    else:
        feat.pop("_geo_path", None)


def _prune_geo(geo_dir: Path, live: set) -> None:
    if not geo_dir.is_dir():
        return
    for f in geo_dir.iterdir():
        if f.name not in live:
            try:
                f.unlink()
            except OSError:
                pass


def extract_all(paths: list[Path], settings: Settings, cache_file: Path,
                workers: Optional[int] = None,
                progress: Optional[Callable[[int, int], None]] = None,
                phase: Optional[Callable[[str], None]] = None):
    """Trả (feats {path: dict}, errors {path: msg}). Lỗi không được cache."""
    from ..engine import models
    cache = _load_cache(cache_file)
    geo_dir = cache_file.parent / "geo"
    total = len(paths)
    feats, errors, todo, keys = {}, {}, [], {}
    for p in paths:
        try:
            k = _cache_key(p, p.stat(), settings)
        except OSError as e:
            errors[str(p)] = str(e)
            continue
        keys[str(p)] = k
        if k in cache:
            f = dict(cache[k])
            f["path"] = str(p)
            _attach_geo(f, geo_dir)
            feats[str(p)] = f
        else:
            todo.append(str(p))
    done = total - len(todo)
    if progress:
        progress(done, total)

    pending_flush = 0

    def record(path, feat, err):
        nonlocal done, pending_flush
        done += 1
        if err is not None:
            errors[path] = err
        else:
            feat = dict(feat)
            geo = feat.pop("_geo", None)
            if geo is not None:
                feat["geo"] = _save_geo(geo_dir, keys[path], geo)
            feat["path"] = path
            _attach_geo(feat, geo_dir)
            feats[path] = feat
            cache[keys[path]] = {k: v for k, v in feat.items() if k != "_geo_path"}
            pending_flush += 1
            if pending_flush >= FLUSH_EVERY:
                atomic_write_text(cache_file, json.dumps(cache))
                pending_flush = 0
        if progress:
            progress(done, total)

    if todo:
        if phase:
            phase("Đang tải model")
        models.download_models()
        if phase:
            phase("Đang phân tích ảnh")
        if workers is None:
            workers = int(os.environ.get("CULLER_WORKERS", max(1, (os.cpu_count() or 2) - 1)))
        if workers <= 0:   # chạy ngay trong tiến trình này (gỡ lỗi / test)
            models.init_worker(settings)
            for p in todo:
                record(*_job(p, settings))
        else:
            _run_pool(todo, settings, min(workers, _ram_workers()), record)

    # lưu cache cuối, bỏ các mục không còn dùng
    live = set(keys.values())
    cache = {k: v for k, v in cache.items() if k in live}
    _prune_geo(geo_dir, {v.get("geo") for v in cache.values()})
    if todo or len(cache) != len(live):
        atomic_write_text(cache_file, json.dumps(cache))
    return feats, errors


# ------------------------------------------------------------------ phân tích toàn bộ
def analyze(folder: Path, settings: Settings, out_dir: Optional[Path] = None,
            workers: Optional[int] = None,
            progress: Optional[Callable[[int, int], None]] = None,
            phase: Optional[Callable[[str], None]] = None,
            log: Callable[[str], None] = lambda s: None) -> dict:
    from ..engine import learn, scoring, similarity
    folder = Path(folder).resolve()
    if not folder.is_dir():
        raise NotADirectoryError(f"Không tìm thấy thư mục: {folder}")
    out_dir = Path(out_dir).resolve() if out_dir else default_out_dir(folder)
    check_out_dir(folder, out_dir)
    wd = work_dir(folder)

    if phase:
        phase("Đang quét thư mục")
    paths = scan(folder, out_dir)
    log(f"Tìm thấy {len(paths)} ảnh")
    t0 = time.time()
    feat_map, errors = extract_all(paths, settings, wd / "features.json", workers, progress, phase)
    feats = [feat_map[str(p)] for p in paths if str(p) in feat_map]
    log(f"Phân tích xong trong {time.time() - t0:.1f}s, {len(errors)} ảnh lỗi")

    if phase:
        phase("Đang gom nhóm và chấm điểm")
    weights = learn.load_weights()
    raw_groups = similarity.build_groups(feats, settings) if feats else []
    groups = []
    for g in raw_groups:
        idx = list(g["members"])
        members = [feats[i] for i in idx]
        paths_g = [m["path"] for m in members]
        d = scoring.decide(members, settings, weights, kind=g.get("kind"))
        need = bool(d.get("need_review"))
        groups.append({
            "id": len(groups), "key": group_key(paths_g), "members": paths_g,
            "kind": g.get("kind", "single"), "similarity": g.get("similarity"),
            "use_case": d.get("use_case"), "category": d.get("category"),
            "rank": d.get("rank", list(range(len(paths_g)))), "keep": d.get("keep"),
            "scores": d.get("scores", []), "faults": d.get("faults", []),
            "vectors": d.get("vectors", []), "info": d.get("info", []),
            "need_review": need, "reasons": d.get("reasons", []),
            "status": "pending" if need else "auto", "chosen": None,
        })

    with SESSION_LOCK:
        old = load_session(folder)
        merged = _merge(old, groups)
        session = {
            "id": session_id_for(folder), "folder": str(folder), "out_dir": str(out_dir),
            "created": time.time(), "mode": settings.mode,
            "analysis_size": settings.analysis_size,
            "groups": groups, "errors": errors, "merged_reviews": merged,
        }
        save_session(folder, session)
    log(f"{len(groups)} nhóm, cần duyệt: {sum(g['status'] == 'pending' for g in groups)}, "
        f"giữ lại {merged} lựa chọn cũ")
    return session


def _merge(old: Optional[dict], groups: list[dict]) -> int:
    """Nhóm có danh sách ảnh y hệt nhóm cũ đã duyệt thì giữ nguyên lựa chọn của user."""
    if not old:
        return 0
    by_members = {tuple(sorted(g["members"])): g for g in old.get("groups", [])
                  if g.get("status") == "reviewed" and g.get("chosen") is not None}
    n = 0
    for g in groups:
        og = by_members.get(tuple(sorted(g["members"])))
        if og is None:
            continue
        try:
            chosen_paths = [og["members"][i] for i in og["chosen"]]
            g["chosen"] = sorted(g["members"].index(p) for p in chosen_paths)
        except (IndexError, ValueError):
            continue
        g["status"] = "reviewed"
        n += 1
    return n


def check_out_dir(folder: Path, out: Path) -> None:
    """Đầu ra không được trùng, chứa, hay nằm TRONG thư mục ảnh gốc (ảnh gốc luôn tách biệt)."""
    folder, out = Path(folder).resolve(), Path(out).resolve()
    if out == folder or out in folder.parents or folder in out.parents:
        raise ValueError("Thư mục đầu ra không được trùng, chứa, hoặc nằm bên trong thư mục ảnh gốc")


def default_out_dir(folder: Path) -> Path:
    folder = Path(folder).resolve()
    return folder.parent / (folder.name + "_da_loc")


# ------------------------------------------------------------------ tóm tắt
USE_CASE_LABELS = {
    "UC1": "Trùng gần y hệt",
    "UC2": "Tương tự, không có người",
    "UC3": "Tương tự, có người",
    "UC5": "Ảnh đơn có lỗi",
    "single": "Ảnh đơn không lỗi",
}


def summarize(session: dict) -> dict:
    gs = session["groups"]
    by_uc = {}
    for g in gs:
        by_uc[g["use_case"]] = by_uc.get(g["use_case"], 0) + 1
    return {
        "photos": sum(len(g["members"]) for g in gs),
        "groups": len(gs),
        "errors": len(session.get("errors", {})),
        "by_use_case": [{"uc": k, "label": USE_CASE_LABELS.get(k, str(k)), "count": v}
                        for k, v in sorted(by_uc.items(), key=lambda kv: str(kv[0]))],
        "need_review": sum(g["need_review"] for g in gs),
        "pending": sum(g["status"] == "pending" for g in gs),
        "reviewed": sum(g["status"] == "reviewed" for g in gs),
        "mode": session.get("mode"), "out_dir": session.get("out_dir"),
    }
