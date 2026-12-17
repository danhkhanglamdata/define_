"""Dòng lệnh:
  python -m culler web [--port 8765] [--host 127.0.0.1]
  python -m culler run <thư-mục> --mode balanced --out <thư-mục-đầu-ra>
  python -m culler export <thư-mục> [--out <thư-mục-đầu-ra>]
  python -m culler train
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
        r = export(a.folder, a.out, log=lambda s: print(s, file=sys.stderr))
        print(f"Đã chép {r['copied']} ảnh (đã có sẵn {r['existed']}, lỗi {r['failed']}) -> {r['out']}")
        print(f"Báo cáo: {r['report']}")
    elif a.cmd == "train":
        from ..engine import learn
        print(json.dumps(learn.train(), ensure_ascii=False, indent=2))


def _bar(done, total):
    if total:
        print(f"\r  {done}/{total} ảnh", end="", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
