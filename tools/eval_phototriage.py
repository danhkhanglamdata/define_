"""Đánh giá trên bộ Princeton-Adobe Photo Triage (Chang et al., SIGGRAPH 2016).

Bộ dữ liệu: ảnh "#SERIES(%06d)-#IND(%02d).JPG", file cặp "#SERIES #P1 #P2 [#PREF_RATIO_P1 ...]".
- Có cột tỉ lệ ưa thích (train/val): đo
    * độ chính xác theo cặp (máy chấm ảnh nào cao hơn so với đa số người chấm),
      bỏ qua cặp người chấm phân vân (|tỉ lệ - 0.5| < --margin), giống cách bài báo báo cáo;
    * top-1: ảnh máy giữ có phải ảnh được người chấm thích nhất trong chuỗi không.
- Không có cột tỉ lệ (test): chỉ đo gom nhóm — mỗi chuỗi nên là 1 nhóm, chuỗi khác nhau không bị gộp.

Trước khi chạy: `python -m culler run <thư mục ảnh>` để trích đặc trưng (.culler/features.json).

    python tools/eval_phototriage.py <thư mục ảnh> <pairlist.txt> [--margin 0.1] [--limit N]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from culler.config import Settings  # noqa: E402

NAME = re.compile(r"^(\d{6})-(\d{2})\.jpe?g$", re.I)


def load_feats(folder: Path) -> dict:
    data = json.loads((folder / ".culler" / "features.json").read_text(encoding="utf-8"))
    out = {}
    for v in data.values():
        if isinstance(v, dict) and "path" in v:
            m = NAME.match(Path(v["path"]).name)
            if m:
                out[(int(m.group(1)), int(m.group(2)))] = v
    return out


def load_pairs(path: Path):
    series = collections.defaultdict(list)
    for line in path.read_text().split("\n"):
        p = line.split()
        if len(p) < 3:
            continue
        s, a, b = int(p[0]), int(p[1]), int(p[2])
        pref = float(p[3]) if len(p) >= 4 else None
        series[s].append((a, b, pref))
    return series


def eval_picks(feats, series, margin, limit):
    from culler.engine import learn, scoring
    weights = learn.load_weights()
    settings = Settings()
    n_pairs = ok_pairs = 0
    n_ser = top1 = 0
    by_cat = collections.defaultdict(lambda: [0, 0])
    for s, pairs in sorted(series.items())[:limit]:
        idx = sorted({i for a, b, _ in pairs for i in (a, b)})
        if any((s, i) not in feats for i in idx) or len(idx) < 2:
            continue
        members = [feats[(s, i)] for i in idx]
        d = scoring.decide(members, settings, weights, "similar")
        score = dict(zip(idx, d["scores"]))
        wins = collections.Counter()
        for a, b, pref in pairs:
            wins[a] += pref
            wins[b] += 1 - pref
            if abs(pref - 0.5) < margin:
                continue
            n_pairs += 1
            hit = (score[a] > score[b]) == (pref > 0.5)
            ok_pairs += hit
            by_cat[d["category"]][0] += 1
            by_cat[d["category"]][1] += hit
        n_ser += 1
        top1 += idx[d["keep"]] == max(idx, key=lambda i: wins[i])
    print(f"Cặp rõ ràng (|tỉ lệ-0.5| >= {margin}): máy đúng {ok_pairs}/{n_pairs} = {ok_pairs / max(n_pairs, 1):.1%}")
    for cat, (n, ok) in sorted(by_cat.items()):
        print(f"   {cat}: {ok}/{n} = {ok / max(n, 1):.1%}")
    print(f"Top-1 (ảnh giữ = ảnh người chấm thích nhất): {top1}/{n_ser} = {top1 / max(n_ser, 1):.1%}")


def eval_grouping(feats, series, no_time):
    from culler.engine import similarity
    keys = sorted(k for k in feats if k[0] in series)
    fs = []
    for k in keys:
        f = dict(feats[k])
        if no_time:
            # ảnh bộ này mất EXIF -> giả lập trường hợp KHÓ: ảnh trong chuỗi cách nhau 1s, và chuỗi sau
            # chụp ngay 5s sau chuỗi trước -> chỉ nội dung ảnh mới tách được các chuỗi khác nhau
            f["timestamp"] = keys.index(k) * 1.0 + k[0] * 5.0
        fs.append(f)
    groups = similarity.build_groups(fs, Settings())
    gid = {}
    for g, grp in enumerate(groups):
        for i in grp["members"]:
            gid[keys[i]] = g
    split = sum(len({gid[k] for k in keys if k[0] == s}) > 1 for s in {k[0] for k in keys})
    owner = collections.defaultdict(set)
    for k, g in gid.items():
        owner[g].add(k[0])
    merged = sum(len(v) > 1 for v in owner.values())
    n_ser = len({k[0] for k in keys})
    print(f"Gom nhóm ({'thời gian giả lập' if no_time else 'thời gian EXIF/tệp'}): {n_ser} chuỗi, "
          f"bị tách {split} ({split / max(n_ser, 1):.1%}), nhóm lẫn nhiều chuỗi {merged}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("pairlist", type=Path)
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    feats = load_feats(a.folder)
    series = load_pairs(a.pairlist)
    print(f"{len(feats)} ảnh có đặc trưng, {len(series)} chuỗi trong {a.pairlist.name}")
    has_pref = any(p is not None for v in series.values() for _, _, p in v)
    eval_grouping(feats, series, no_time=True)
    if has_pref:
        eval_picks(feats, series, a.margin, a.limit)


if __name__ == "__main__":
    main()
