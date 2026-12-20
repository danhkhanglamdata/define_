"""Sổ album đánh giá + lockbox cho album khoá (SPEC §12.1, PLAN §5–6).

    python tools/stage2_lockbox.py register THƯ_MỤC --code K1 --genre cưới --role lock [--labeler user]
    python tools/stage2_lockbox.py list
    python tools/stage2_lockbox.py open K1            # album khoá đã "mở" -> chuyển sang dev
    python tools/stage2_lockbox.py run THƯ_MỤC --release [--labels nhãn.json] [--json out.json]

Sổ: ~/.photo-culler/eval/registry.json (mã album, thể loại chung, vai trò, hash = sha1 các id nội dung
ảnh, ngày nhãn, người gắn; KHÔNG có tên khách hay tên album thật). Nhật ký chạy khoá:
~/.photo-culler/eval/lockbox_log.json. Lần chạy thứ 2 trên cùng album + cùng phiên bản code bị từ chối.
D1 không bao giờ được làm album khoá.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from culler.app import stage2_labels as SL  # noqa: E402

# Album phát triển D1: chặn cứng theo mã và theo hash (sha1 các id nội dung của U, tầng 1 auto).
D1_CODES = {"D1"}
D1_HASHES = {"9979b1f7a4dfd40e"}


class LockboxError(Exception):
    pass


def is_locked(folder) -> bool:
    """Cho pipeline: album khoá thì không ghi learn."""
    return SL.is_locked(Path(folder))


def log_file() -> Path:
    return SL.eval_dir() / "lockbox_log.json"


def code_version() -> dict:
    """commit git + hash mã nguồn tầng 2 (engine, tham số, app tầng 2) để nhận ra 'cùng phiên bản'."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                timeout=10).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        commit = "unknown"
    h = hashlib.sha1()
    files = sorted((ROOT / "culler" / "engine" / "stage2").glob("*.py")) + \
        [ROOT / "culler" / "data" / "stage2_defaults.json"] + sorted((ROOT / "culler" / "app").glob("stage2_*.py"))
    for f in files:
        if f.is_file():
            h.update(f.relative_to(ROOT).as_posix().encode())
            h.update(f.read_bytes())
    return {"commit": commit, "code_hash": h.hexdigest()[:16]}


# ------------------------------------------------------------------ sổ
def register(code: str, genre: str, role: str, ids: list, labeler: str = "user",
             labeled_at: str | None = None) -> dict:
    """Đăng ký (hoặc cập nhật) album. ids = id nội dung ảnh U. Không nhận tên/đường dẫn."""
    code = code.strip().upper()
    if role not in SL.ROLES:
        raise LockboxError(f"Vai trò phải là một trong {SL.ROLES}")
    if not code or len(code) > 8:
        raise LockboxError("Mã album ngắn kiểu D2, K1 (không dùng tên thật)")
    h = SL.album_hash(ids)
    reg = SL.load_registry()
    other = SL.find_album(h, ids, reg)
    if other and other.get("code") != code:
        raise LockboxError(f"Album này đã đăng ký với mã {other['code']} ({other['role']})")
    if role == "lock":
        if code in D1_CODES or h in D1_HASHES:
            raise LockboxError("D1 không bao giờ được làm album khoá (chỉ dùng phát triển).")
        old = reg["albums"].get(code)
        if old and old.get("role") != "lock":
            raise LockboxError(f"{code} đã là album {old['role']} (đã bị xem): không thể chuyển thành khoá. "
                               "Đăng ký album mới làm khoá.")
        if old and old.get("opened"):
            raise LockboxError(f"{code} đã bị mở; đăng ký album khoá thay thế.")
    entry = reg["albums"].get(code, {})
    entry.update({"code": code, "genre": genre, "role": role, "hash": h, "n": len(set(ids)),
                  "ids": sorted(set(ids)), "labeler": labeler,
                  "labeled_at": labeled_at or entry.get("labeled_at") or time.strftime("%Y-%m-%d"),
                  "registered_at": entry.get("registered_at") or time.strftime("%Y-%m-%d %H:%M:%S")})
    reg["albums"][code] = entry
    SL.write_json(SL.registry_file(), reg)
    return entry


def open_album(code: str) -> dict:
    """Album khoá bị xem chi tiết để sửa lỗi -> chuyển sang dev (phải đăng ký album khoá thay thế)."""
    reg = SL.load_registry()
    e = reg["albums"].get(code.upper())
    if not e:
        raise LockboxError(f"Không có album {code}")
    e["role"], e["opened"] = "dev", time.strftime("%Y-%m-%d %H:%M:%S")
    SL.write_json(SL.registry_file(), reg)
    return e


def list_albums() -> list:
    return [{k: v for k, v in e.items() if k != "ids"} for e in SL.load_registry()["albums"].values()]


# ------------------------------------------------------------------ nhật ký chạy khoá
def load_log() -> list:
    return SL.read_json(log_file(), []) or []


def check_release(album_hash: str, version: dict, release: bool) -> int:
    """Kiểm quyền chạy chi tiết trên album khoá. Trả số lần chạy trước đó. Ném LockboxError nếu từ chối."""
    if not release:
        raise LockboxError("Album khoá: cần --release (chỉ chạy một lần ở mốc phát hành).")
    runs = [r for r in load_log() if r.get("hash") == album_hash]
    for r in runs:
        if r.get("commit") == version["commit"] and r.get("code_hash") == version["code_hash"]:
            raise LockboxError(f"Đã chạy album này với cùng phiên bản ({r['date']}, commit {r['commit'][:10]}). "
                               "Không chạy lại khoá trên cùng album + cùng phiên bản.")
    return len(runs)


def record_run(code: str, album_hash: str, version: dict) -> dict:
    log = load_log()
    n = sum(1 for r in log if r.get("hash") == album_hash) + 1
    try:
        user = getpass.getuser()
    except Exception:
        user = "?"
    entry = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "album": code, "hash": album_hash,
             "commit": version["commit"], "code_hash": version["code_hash"], "user": user, "run": n}
    log.append(entry)
    SL.write_json(log_file(), log)
    return entry


def run_locked(folder: Path, release: bool, labels: str | None = None, json_out=None, boot: int = 500):
    idx = SL.album_index(folder, with_feats=False)
    e = SL.find_album(idx["hash"], idx["ids"])
    if not e or e.get("role") != "lock":
        raise LockboxError("Album không phải album khoá: dùng tools/eval_stage2.py --split dev|val.")
    lab = SL.load_labels(Path(labels) if labels else SL.label_file(idx["hash"]))
    if lab is None:
        raise LockboxError("Album khoá chưa có nhãn: gắn nhãn đầy đủ L1–L4 trước.")
    if (lab.get("labeler") or "user") != "user":
        raise LockboxError("Tập khoá chỉ dùng nhãn của người dùng (labeler = user).")
    v = code_version()
    check_release(idx["hash"], v, release)
    rec = record_run(e["code"], idx["hash"], v)
    print(f"Chạy khoá {e['code']} lần {rec['run']} · commit {v['commit'][:10]} · code {v['code_hash']}")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import eval_stage2  # noqa: E402  (cùng thư mục tools/)
    return eval_stage2.run_eval([folder], "dev", [labels] if labels else [], boot=boot,
                                json_out=json_out, allow_lock=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Sổ album đánh giá và lockbox tầng 2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register")
    r.add_argument("folder", type=Path)
    r.add_argument("--code", required=True)
    r.add_argument("--genre", required=True, help="thể loại chung: cưới, sân khấu, chạy, đời thường…")
    r.add_argument("--role", required=True, choices=SL.ROLES)
    r.add_argument("--labeler", default="user")
    r.add_argument("--labeled-at")
    sub.add_parser("list")
    o = sub.add_parser("open")
    o.add_argument("code")
    x = sub.add_parser("run")
    x.add_argument("folder", type=Path)
    x.add_argument("--release", action="store_true")
    x.add_argument("--labels")
    x.add_argument("--json", type=Path)
    x.add_argument("--boot", type=int, default=500)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "register":
            idx = SL.album_index(a.folder, with_feats=False)
            e = register(a.code, a.genre, a.role, idx["ids"], a.labeler, a.labeled_at)
            print(f"Đã đăng ký {e['code']} ({e['role']}, {e['genre']}, {e['n']} ảnh, hash {e['hash']})")
        elif a.cmd == "list":
            for e in list_albums():
                print(f"{e['code']:5} {e['role']:5} {e.get('genre', ''):12} {e['n']:5} ảnh  hash {e['hash']}  "
                      f"nhãn {e.get('labeled_at', '')} ({e.get('labeler', '')}){'  đã mở' if e.get('opened') else ''}")
        elif a.cmd == "open":
            e = open_album(a.code)
            print(f"{e['code']} đã chuyển sang dev. Hãy đăng ký album khoá thay thế.")
        elif a.cmd == "run":
            run_locked(a.folder, a.release, a.labels, a.json, a.boot)
    except LockboxError as e:
        print("Từ chối:", e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
