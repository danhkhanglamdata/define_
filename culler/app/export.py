"""Xuất kết quả: chép ảnh được chọn sang thư mục đầu ra. Không bao giờ sửa/xoá/di chuyển ảnh gốc."""
from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path
from typing import Optional

from .pipeline import check_out_dir, default_out_dir, load_session


def effective_choice(g: dict) -> list[int]:
    """Danh sách chỉ số ảnh được giữ: user đã duyệt thì theo user, nếu không thì theo đề xuất."""
    if g.get("status") == "reviewed" and g.get("chosen") is not None:
        return list(g["chosen"])
    keep = g.get("keep")
    return [] if keep is None else [keep]


MANIFEST = ".photo_culler_export.json"   # danh sách file do CHÍNH công cụ chép ra (chỉ dọn những file này)


def _load_manifest(out: Path) -> dict:
    try:
        return json.loads((out / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_manifest(out: Path, man: dict) -> None:
    tmp = out / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, out / MANIFEST)


def _unique_target(dst: Path) -> Path:
    """Không ghi đè file có sẵn mà công cụ không tạo; trùng tên thì thêm ' (1)'."""
    n, cand = 0, dst
    while cand.exists():
        n += 1
        cand = dst.with_name(f"{dst.stem} ({n}){dst.suffix}")
    return cand


def _copy_atomic(src: Path, dst: Path) -> None:
    """Chép ra file tạm rồi đổi tên: bị ngắt giữa chừng thì không để lại ảnh hỏng."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    shutil.copy2(src, part)
    os.replace(part, dst)


def export(folder: Path, out_dir: Optional[Path] = None, log=lambda s: None) -> dict:
    folder = Path(folder).resolve()
    sess = load_session(folder)
    if sess is None:
        raise FileNotFoundError("Chưa phân tích thư mục này")
    out = Path(out_dir) if out_dir else Path(sess.get("out_dir") or default_out_dir(folder))
    out = out.resolve()
    check_out_dir(folder, out)
    out.mkdir(parents=True, exist_ok=True)

    old = _load_manifest(out)            # {đường dẫn gốc: tên tương đối trong thư mục đầu ra}
    new: dict = {}
    pending = sum(1 for g in sess["groups"] if g.get("status") == "pending")
    if pending:
        log(f"Lưu ý: còn {pending} nhóm chưa duyệt — dùng ảnh máy đề xuất cho các nhóm này")

    def put(src: Path, rel: Path) -> str:
        """Chép 1 ảnh được giữ; trả về quyết định ghi vào báo cáo."""
        prev = old.get(str(src))
        if prev:
            d = out / prev
            if d.exists() and d.stat().st_size == src.stat().st_size:
                new[str(src)] = prev
                return "existed"
        dst = _unique_target(out / rel)
        _copy_atomic(src, dst)
        new[str(src)] = str(dst.relative_to(out))
        return "copied"

    copied = existed = failed = rejected = removed = 0
    report = out / "report.csv"
    rows = []
    items = []
    for g in sess["groups"]:
        chosen = set(effective_choice(g))
        for i, p in enumerate(g["members"]):
            items.append((g, i, Path(p), i in chosen))
    # ảnh không đọc/phân tích được: KHÔNG được lặng lẽ biến mất -> giữ nguyên, ghi rõ trong báo cáo
    for p, err in (sess.get("errors") or {}).items():
        items.append((None, err, Path(p), True))
    for g, i, src, keep in items:
        try:
            rel = src.relative_to(folder)
        except ValueError:
            rel = Path(src.name)
        if g is None:
            faults, reasons, gid, uc = f"không đọc được: {i}", "", "", "lỗi đọc ảnh"
        else:
            faults = "; ".join(g["faults"][i]) if i < len(g.get("faults", [])) else ""
            reasons = "; ".join(g.get("reasons", []))
            gid, uc = g["id"], g.get("use_case", "")
        if not keep:
            decision = "loại"
            rejected += 1
        else:
            try:
                r = put(src, rel)
                if r == "existed":
                    existed += 1
                    decision = "giữ (đã có sẵn)"
                else:
                    copied += 1
                    decision = "giữ" if g is not None else "giữ (chưa phân tích được)"
            except Exception as e:
                failed += 1
                decision = f"lỗi: {e}"
                log(f"Lỗi chép {src}: {e}")
        rows.append([gid, str(rel), decision, uc, faults, reasons])
    # lần xuất trước đã chép mà nay không còn được chọn -> xoá bản chép (chỉ file công cụ tạo ra)
    for src, prev in old.items():
        if src in new:
            continue
        d = out / prev
        try:
            if d.exists() and out in d.resolve().parents:
                d.unlink()
                removed += 1
        except OSError as e:
            log(f"Không xoá được bản chép cũ {d}: {e}")
    _save_manifest(out, new)
    with open(report, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "file", "decision", "use_case", "faults", "reasons"])
        w.writerows(rows)
    log(f"Đã chép {copied} ảnh -> {out}" + (f", xoá {removed} bản chép cũ không còn được chọn" if removed else ""))
    return {"copied": copied, "existed": existed, "failed": failed, "rejected": rejected,
            "removed": removed, "pending": pending, "out": str(out), "report": str(report)}
