"""Đánh giá máy so với nhãn của người duyệt + học có kiểm tra chéo.

    python tools/eval_labels.py <thư-mục-ảnh> <labels.json> [--confident] [--commit]

Nhãn theo TÊN FILE (không phụ thuộc cách gộp nhóm hiện tại):
  [{"files": [...], "best": "x.jpg", "acceptable": [...], "mixed": bool,
    "scenes": [[...], [...]], "confidence": "high|medium|low"}]

Đo 3 thứ:
  1. Gộp nhóm: cảnh khác nhau (theo nhãn) có bị gộp chung không; cảnh giống nhau có bị tách không.
  2. Chọn ảnh: chạy chấm điểm trên đúng tập ảnh của nhãn -> ảnh máy chọn có "chấp nhận được" không.
  3. Kiểm tra chéo: học trên 1 phần, đo trên phần máy chưa thấy (trước / sau khi học).
--commit: ghi nhãn vào bộ nhớ thật (~/.photo-culler) và học lại.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from culler.config import Settings  # noqa: E402


def load(folder: Path, label_file: str):
    sess = json.loads((folder / ".culler" / "session.json").read_text())
    feats = json.loads((folder / ".culler" / "features.json").read_text())
    byname = {Path(v["path"]).name: v for v in feats.values() if isinstance(v, dict) and "path" in v}
    labels = json.loads(Path(label_file).read_text())
    return sess, byname, labels


def pct(a, n):
    return f"{100 * a / n:.1f}%" if n else "-"


def grouping_report(sess, labels):
    gid = {Path(p).name: g["id"] for g in sess["groups"] for p in g["members"]}
    merged_wrong = merged_total = split_wrong = split_total = 0
    for lb in labels:
        scenes = lb["scenes"] if lb.get("mixed") and lb.get("scenes") else [lb["files"]]
        for sc in scenes:                       # cùng cảnh -> nên chung nhóm
            split_total += 1
            split_wrong += len({gid[f] for f in sc}) > 1
        for i in range(len(scenes)):            # khác cảnh -> nên khác nhóm
            for j in range(i + 1, len(scenes)):
                merged_total += 1
                merged_wrong += bool({gid[f] for f in scenes[i]} & {gid[f] for f in scenes[j]})
    print(f"GỘP NHÓM: cặp cảnh khác nhau bị gộp chung {merged_wrong}/{merged_total}; "
          f"cảnh giống nhau bị tách {split_wrong}/{split_total} ({pct(split_wrong, split_total)})")


def _members(lb, byname):
    return [byname[f] for f in lb["files"]]


def evaluate(byname, labels, weights, settings=None):
    from culler.engine import scoring
    settings = settings or Settings()
    n = ok = best = 0
    for lb in labels:
        if lb.get("mixed"):
            continue
        d = scoring.decide(_members(lb, byname), settings, weights, "similar")
        pick = lb["files"][d["keep"]]
        n += 1
        ok += pick in lb["acceptable"]
        best += pick == lb["best"]
    return {"n": n, "acceptable": ok, "best": best}


def record(byname, labels, session_id="labels"):
    from culler.engine import learn, scoring
    n = 0
    for k, lb in enumerate(labels):
        if lb.get("mixed") or len(set(lb["acceptable"])) == len(lb["files"]):
            continue
        d = scoring.decide(_members(lb, byname), Settings(), scoring.DEFAULT_WEIGHTS, "similar")
        chosen = [i for i, f in enumerate(lb["files"]) if f in lb["acceptable"]]
        n += learn.record_choice(session_id, f"lb{k}:{lb['files'][0]}", d["category"],
                                 lb["files"], d["vectors"], chosen)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("labels")
    ap.add_argument("--commit", action="store_true")
    ap.add_argument("--confident", action="store_true", help="bỏ nhãn confidence=low")
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    sess, byname, labels = load(a.folder.resolve(), a.labels)
    if a.confident:
        labels = [lb for lb in labels if lb.get("confidence") != "low"]
    from culler.engine import learn, scoring
    print(f"Nhãn: {len(labels)} nhóm ({sum(bool(lb.get('mixed')) for lb in labels)} nhóm người duyệt "
          f"thấy lẫn nhiều cảnh)")
    grouping_report(sess, labels)

    current = learn.load_weights()
    defaults = {k: list(v) for k, v in scoring.DEFAULT_WEIGHTS.items()}
    r = evaluate(byname, labels, defaults)
    print(f"CHỌN ẢNH (tiêu chuẩn chung): chấp nhận được {pct(r['acceptable'], r['n'])}, "
          f"trùng đúng ảnh tốt nhất {pct(r['best'], r['n'])} ({r['n']} nhóm)")

    usable = [lb for lb in labels if not lb.get("mixed")]
    tb = ta = tn = 0
    for seed in range(a.seeds):
        random.Random(seed).shuffle(usable)
        folds = [usable[i::a.folds] for i in range(a.folds)]
        for k in range(a.folds):
            test = folds[k]
            train = [lb for j, f in enumerate(folds) if j != k for lb in f]
            with tempfile.TemporaryDirectory() as tmp:
                old = learn.HOME_DIR
                learn.HOME_DIR = Path(tmp)
                try:
                    record(byname, train)
                    learn.train()
                    w = learn.load_weights()
                finally:
                    learn.HOME_DIR = old
            b, af = evaluate(byname, test, defaults), evaluate(byname, test, w)
            tb, ta, tn = tb + b["acceptable"], ta + af["acceptable"], tn + b["n"]
    print(f"KIỂM TRA CHÉO ({a.seeds}x{a.folds} phần, đo trên nhóm máy chưa thấy): "
          f"trước khi học {pct(tb, tn)} -> sau khi học {pct(ta, tn)}")
    if current != defaults:
        r2 = evaluate(byname, labels, current)
        print(f"(Trọng số đang lưu trong bộ nhớ: {pct(r2['acceptable'], r2['n'])})")

    if a.commit:
        n = record(byname, labels, session_id="labels-" + sess["id"])
        print(f"Đã ghi {n} cặp vào bộ nhớ thật; học lại:")
        print(json.dumps(learn.train(), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
