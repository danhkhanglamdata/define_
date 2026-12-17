"""Xuất kết quả: chép ảnh được chọn sang thư mục đầu ra. Không bao giờ sửa/xoá/di chuyển ảnh gốc."""
from __future__ import annotations

import csv
import shutil
from pathlib import Path
from typing import Optional

from .pipeline import default_out_dir, load_session


def effective_choice(g: dict) -> list[int]:
    """Danh sách chỉ số ảnh được giữ: user đã duyệt thì theo user, nếu không thì theo đề xuất."""
    if g.get("status") == "reviewed" and g.get("chosen") is not None:
        return list(g["chosen"])
    keep = g.get("keep")
    return [] if keep is None else [keep]


def _unique_target(dst: Path, src: Path) -> tuple[Path, bool]:
    """(đường dẫn đích, đã_có). Không ghi đè; trùng tên thì thêm ' (1)'.
    Nếu đích là bản chép trước đó của chính file này (cùng dung lượng + mtime) thì coi như đã có."""
    n = 0
    cand = dst
    st = src.stat()
    while cand.exists():
        cs = cand.stat()
        if cs.st_size == st.st_size and cs.st_mtime_ns == st.st_mtime_ns:
            return cand, True
        n += 1
        cand = dst.with_name(f"{dst.stem} ({n}){dst.suffix}")
    return cand, False


def export(folder: Path, out_dir: Optional[Path] = None, log=lambda s: None) -> dict:
    folder = Path(folder).resolve()
    sess = load_session(folder)
    if sess is None:
        raise FileNotFoundError("Chưa phân tích thư mục này")
    out = Path(out_dir) if out_dir else Path(sess.get("out_dir") or default_out_dir(folder))
    out = out.resolve()
    if out == folder or out in folder.parents:
        raise ValueError("Thư mục đầu ra không được trùng hoặc chứa thư mục ảnh gốc")
    out.mkdir(parents=True, exist_ok=True)

    copied = existed = failed = rejected = 0
    report = out / "report.csv"
    with open(report, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "file", "decision", "use_case", "faults", "reasons"])
        fh.flush()
        for g in sess["groups"]:
            chosen = set(effective_choice(g))
            for i, p in enumerate(g["members"]):
                src = Path(p)
                try:
                    rel = src.relative_to(folder)
                except ValueError:
                    rel = Path(src.name)
                faults = "; ".join(g["faults"][i]) if i < len(g.get("faults", [])) else ""
                reasons = "; ".join(g.get("reasons", []))
                if i not in chosen:
                    decision = "loại"
                    rejected += 1
                else:
                    try:
                        dst, already = _unique_target(out / rel, src)
                        if already:
                            existed += 1
                            decision = "giữ (đã có sẵn)"
                        else:
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(src, dst)
                            copied += 1
                            decision = "giữ"
                    except Exception as e:
                        failed += 1
                        decision = f"lỗi: {e}"
                        log(f"Lỗi chép {src}: {e}")
                w.writerow([g["id"], str(rel), decision, g.get("use_case", ""), faults, reasons])
                fh.flush()
    log(f"Đã chép {copied} ảnh -> {out}")
    return {"copied": copied, "existed": existed, "failed": failed, "rejected": rejected,
            "out": str(out), "report": str(report)}
