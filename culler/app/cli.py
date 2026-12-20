"""Dòng lệnh:
  python -m culler web [--port 8765] [--host 127.0.0.1]
  python -m culler run <thư-mục> --mode balanced --out <thư-mục-đầu-ra>
  python -m culler export <thư-mục> [--out <thư-mục-đầu-ra>]
  python -m culler train
  python -m culler refine <thư-mục> [--level 1|2|3] [--drop-rejects]
  python -m culler topn <thư-mục> --n 100 | --pct 30 [--balance 1.0]
  python -m culler export <thư-mục> --stage 1|filter|topn [--out <thư-mục-đầu-ra>] [--force]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..config import MODES, Settings


def main(argv=None):
    ap = argparse.ArgumentParser(prog="culler", description="Lọc ảnh trùng và chọn ảnh đẹp nhất")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("web", help="mở giao diện web")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--no-browser", action="store_true")
    p = sub.add_parser("run", help="phân tích không giao diện")
    p.add_argument("folder", type=Path)
    p.add_argument("--mode", choices=MODES, default="balanced")
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int)
    p = sub.add_parser("export", help="xuất ảnh đã chọn")
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--stage", choices=("1", "filter", "topn"), default="1",
                   help="1 = tầng 1 (mặc định), filter = lọc mạnh hơn, topn = N ảnh đẹp")
    p.add_argument("--force", action="store_true",
                   help="vẫn xuất tầng 2 khi đích trùng thư mục xuất tầng 1")
    p = sub.add_parser("refine", help="tầng 2: lọc mạnh hơn")
    p.add_argument("folder", type=Path)
    p.add_argument("--level", type=int, choices=(1, 2, 3), default=2,
                   help="1 = Gọn, 2 = Mạnh (mặc định), 3 = Rất mạnh")
    p.add_argument("--drop-rejects", action="store_true", help="bỏ luôn ảnh lỗi")
    p.add_argument("--recompute", action="store_true", help="tính lại toàn bộ (bỏ cache tầng 2)")
    p = sub.add_parser("topn", help="tầng 2: chọn N ảnh đẹp")
    p.add_argument("folder", type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--n", type=int)
    g.add_argument("--pct", type=float)
    p.add_argument("--balance", type=float, default=None,
                   help="0 = ưu tiên ảnh đẹp … 2 = ưu tiên đủ chuỗi (mặc định 1.0)")
    p.add_argument("--within-filter", action="store_true", help="chỉ chọn trong ảnh đã lọc mạnh")
    p.add_argument("--always-manual", action="store_true", help="luôn lấy ảnh đã chọn tay ở tầng 1")
    p.add_argument("--recompute", action="store_true", help="tính lại toàn bộ (bỏ cache tầng 2)")
    sub.add_parser("train", help="học lại trọng số từ các lựa chọn đã lưu")
    a = ap.parse_args(argv)

    if a.cmd == "web":
        from .server import serve
        serve(a.host, a.port, open_browser=not a.no_browser)
    elif a.cmd == "run":
        from . import pipeline
        sess = pipeline.analyze(a.folder, Settings(mode=a.mode), out_dir=a.out, workers=a.workers,
                                progress=_bar, log=lambda s: print(s, file=sys.stderr))
        print(file=sys.stderr)
        s = pipeline.summarize(sess)
        print(f"{s['photos']} ảnh, {s['groups']} nhóm, {s['errors']} ảnh lỗi")
        for u in s["by_use_case"]:
            print(f"  {u['label']}: {u['count']} nhóm")
        if a.mode != "auto":
            print(f"Cần bạn duyệt: {s['pending']} nhóm. Chạy `python -m culler web` để duyệt.")
        print(f"Xuất kết quả: python -m culler export \"{a.folder}\"")
    elif a.cmd == "export":
        from .export import export
        try:
            r = export(a.folder, a.out, log=lambda s: print(s, file=sys.stderr), stage=a.stage,
                       force=a.force)
        except (FileNotFoundError, ValueError) as e:
            print(f"Lỗi: {e}", file=sys.stderr)
            sys.exit(2)
        print(f"Đã chép {r['copied']} ảnh (đã có sẵn {r['existed']}, lỗi {r['failed']}) -> {r['out']}")
        print(f"Báo cáo: {r['report']}")
    elif a.cmd in ("refine", "topn"):
        _stage2(a)
    elif a.cmd == "train":
        from ..engine import learn
        print(json.dumps(learn.train(), ensure_ascii=False, indent=2))


def _stage2(a):
    import time
    from . import stage2_pipeline as s2
    log = lambda s: print(s, file=sys.stderr)
    t0 = time.time()
    try:
        if a.cmd == "refine":
            blk = s2.refine(a.folder, a.level, a.drop_rejects, log=log, progress=_bar,
                            phase=lambda s: log(s), force=a.recompute)
        else:
            opts = {}
            if a.balance is not None:
                opts["balance"] = a.balance
            if a.within_filter:
                opts["within_filter"] = True
            if a.always_manual:
                opts["always_manual"] = True
            blk = s2.topn(a.folder, a.n, a.pct, opts, log=log, progress=_bar,
                          phase=lambda s: log(s), force=a.recompute)
    except (s2.Stage2Error, FileNotFoundError) as e:
        print(f"Lỗi: {e}", file=sys.stderr)
        sys.exit(2)
    dt = time.time() - t0
    total = len(blk["items"])
    if a.cmd == "refine":
        f = blk["filter"]
        print(f"Mức {f['level']} ({s2.LEVEL_NAMES[f['level']]}): còn {len(f['keep'])} / {total} ảnh"
              f" · {len(blk['series'])} chuỗi · cần bạn xem {len(f['queue'])} cặp")
        print("Các mức: " + " · ".join(f"{s2.LEVEL_NAMES[int(k)]} {v}" for k, v in sorted(f["counts"].items())))
        stage = "filter"
    else:
        t = blk["topn"]
        names = s2.name_map(blk)
        print(s2.render(t["summary"]["line"], names))
        for n in t["summary"].get("notes", []):
            print("  " + s2.render(n, names))
        stage = "topn"
    if blk.get("missing"):
        print(f"Lưu ý: {blk['missing']} ảnh tầng 1 không còn trên đĩa/không có đặc trưng, đã bỏ qua.")
    print(f"Thời gian: {dt:.1f}s ({dt / max(1, total):.2f}s/ảnh)")
    print(f"Xuất kết quả: python -m culler export \"{a.folder}\" --stage {stage}")


def _bar(done, total):
    if total:
        print(f"\r  {done}/{total} ảnh", end="", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
