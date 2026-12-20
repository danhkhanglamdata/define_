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


def export(folder: Path, out_dir: Optional[Path] = None, log=lambda s: None, stage: str = "1",
           force: bool = False) -> dict:
    """stage="1": xuất tầng 1 (như cũ). stage="filter"|"topn": xuất tầng 2 ra thư mục riêng."""
    stage = str(stage or "1")
    if stage != "1":
        return export_stage2(folder, stage, out_dir, log=log, force=force)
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


# ------------------------------------------------------------------ tầng 2 (SPEC §9.4)
STAGE2_COLUMNS = ["file", "decision", "series", "subgroup", "person", "phase", "kind", "q01", "fault",
                  "reject", "replaced_by", "p_same", "stage2_decision", "stage2_reason", "topn_rank",
                  "topn_selected", "topn_reason"]


class SameAsStage1Error(ValueError):
    """Đích trùng thư mục xuất tầng 1 (cần xác nhận / --force)."""


def stage2_default_out(folder: Path, suffix: str) -> Path:
    folder = Path(folder).resolve()
    return folder.parent / (folder.name + suffix)


def export_stage2(folder: Path, stage: str, out_dir: Optional[Path] = None, log=lambda s: None,
                  force: bool = False) -> dict:
    """Chép ảnh tầng 2 chọn ra thư mục RIÊNG. Chỉ chép; ảnh gốc không bị chạm tới."""
    from .stage2_pipeline import export_selection
    folder = Path(folder).resolve()
    sess = load_session(folder)
    if sess is None:
        raise FileNotFoundError("Chưa phân tích thư mục này")
    if stage not in ("filter", "topn"):
        raise ValueError("Giai đoạn xuất phải là 1, filter hoặc topn")
    ids, st, info = export_selection(folder, stage)
    out = Path(out_dir) if out_dir else stage2_default_out(folder, info["suffix"])
    out = out.resolve()
    check_out_dir(folder, out)
    s1 = Path(sess.get("out_dir") or default_out_dir(folder)).resolve()
    # thư mục "của tầng 1": thư mục xuất mặc định của phiên, HOẶC có manifest tầng 1 (vd. --out tự chọn)
    s1_dir = out == s1 or (out / MANIFEST).is_file()
    if s1_dir and not force:
        raise SameAsStage1Error(
            f"Thư mục đầu ra {out} là thư mục xuất của tầng 1. Để không lẫn hai kết quả, hãy chọn "
            "thư mục khác, hoặc xác nhận để vẫn xuất vào đây (ảnh tầng 1 trong thư mục được giữ "
            "nguyên; dòng lệnh: thêm --force).")
    if st.get("stale"):
        log("Lưu ý: kết quả lọc thêm đã cũ (tầng 1 vừa thay đổi). Nên chạy lại Lọc thêm.")
    out.mkdir(parents=True, exist_ok=True)
    s1_man = _load_manifest(out)               # bản chép tầng 1: KHÔNG BAO GIỜ xoá/ghi đè
    protected = {str(v) for v in s1_man.values()}
    old = _load_manifest_s2(out)
    new: dict = {}
    sel = set(ids)
    items = st.get("items", {})
    f, t = st.get("filter") or {}, st.get("topn") or {}
    rank = {cid: r + 1 for r, cid in enumerate(t.get("order", []))}
    from .stage2_pipeline import name_map, render
    names = name_map(st)
    tsel = set(t.get("order", [])[:t.get("n", 0)])
    copied = existed = failed = skipped = removed = 0
    rows = []

    def order_key(cid):
        return (rank.get(cid, 10 ** 9), items[cid].get("series") or "", cid)
    for cid in sorted(items, key=order_key):
        v = items[cid]
        src = Path(v.get("file") or "")
        try:
            rel = src.relative_to(folder)
        except ValueError:
            rel = Path(src.name)
        if cid in sel:
            try:
                prev = old.get(str(src)) or s1_man.get(str(src))
                d = out / prev if prev else None
                if d is not None and d.exists() and d.stat().st_size == src.stat().st_size:
                    new[str(src)] = prev
                    existed += 1
                    decision = "giữ (đã có sẵn)"
                else:
                    dst = _unique_target(out / rel)
                    _copy_atomic(src, dst)
                    new[str(src)] = str(dst.relative_to(out))
                    copied += 1
                    decision = "giữ"
            except Exception as e:
                failed += 1
                decision = f"lỗi: {e}"
                log(f"Lỗi chép {src}: {e}")
        else:
            skipped += 1
            decision = "không chép"
        dec = (f.get("decisions") or {}).get(cid, {})
        s2d = "" if not f else ("giữ" if dec.get("keep", cid in set(f.get("keep", []))) else "bỏ")
        rows.append([str(rel), decision, v.get("series") or "", v.get("subgroup") or "",
                     ";".join(v.get("persons") or []), v.get("phase") or "", v.get("kind") or "",
                     "" if v.get("q01") is None else f"{v['q01']:.3f}", "; ".join(v.get("faults") or []),
                     v.get("reject") or "", _name(items, dec.get("replaced_by")),
                     "" if dec.get("p_same") is None else f"{dec['p_same']:.2f}", s2d,
                     render(dec.get("reason"), names) or "", rank.get(cid, "") if t else "",
                     ("có" if cid in tsel else "không") if t else "",
                     render((t.get("reasons") or {}).get(cid), names) or (
                         f"Đã có ảnh đại diện: {_name(items, t['represented_by'][cid])}"
                         if t and (t.get("represented_by") or {}).get(cid) else "")])
    for src, prev in old.items():
        if src in new or str(prev) in protected:
            continue
        d = out / prev
        try:
            if d.exists() and out in d.resolve().parents:
                d.unlink()
                removed += 1
        except OSError as e:
            log(f"Không xoá được bản chép cũ {d}: {e}")
    _save_manifest_s2(out, stage, new)
    # thư mục có tầng 1: không ghi đè report.csv của tầng 1
    report = out / ("report.csv" if not s1_man and not s1_dir else f"report_{stage}.csv")
    with open(report, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(STAGE2_COLUMNS)
        w.writerows(rows)
    log(f"Đã chép {copied} ảnh -> {out}" + (f", xoá {removed} bản chép cũ" if removed else ""))
    return {"stage": stage, "copied": copied, "existed": existed, "failed": failed,
            "rejected": skipped, "removed": removed, "pending": 0, "selected": len(sel),
            "out": str(out), "report": str(report)}


MANIFEST_S2 = ".photo_culler_export_stage2.json"   # manifest RIÊNG của tầng 2 (khác tầng 1)


def _load_manifest_s2(out: Path) -> dict:
    try:
        d = json.loads((out / MANIFEST_S2).read_text(encoding="utf-8"))
        files = d.get("files") if isinstance(d, dict) else None
        return dict(files) if isinstance(files, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_manifest_s2(out: Path, stage: str, files: dict) -> None:
    tmp = out / (MANIFEST_S2 + ".tmp")
    tmp.write_text(json.dumps({"stage": stage, "files": files}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    os.replace(tmp, out / MANIFEST_S2)


def _name(items: dict, cid) -> str:
    if not cid:
        return ""
    return os.path.basename((items.get(cid) or {}).get("file") or "") or str(cid)
