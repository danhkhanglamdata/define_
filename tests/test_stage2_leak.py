"""Tầng 2 — test rò rỉ tĩnh (SPEC §1.4 R1; PLAN §7 "Rò rỉ").

Quét AST mọi file culler/engine/stage2/*.py:
- không truy cập khoá "timestamp", "path", "mtime", "file_size" (chuỗi hằng);
- không thuộc tính .st_mtime/.st_ctime/.timestamp/.mtime;
- không liệt kê thư mục (os.listdir, os.scandir, os.walk, glob, .iterdir, .glob, .rglob);
- không .argsort().argsort() / np.argsort(np.argsort(...)); rankdata không dùng method ordinal/first;
- không sorted()/min()/max()/.sort() hay so sánh trên tên đường dẫn/tên file;
- np.random phải có seed (default_rng(seed) / RandomState(seed)), không gọi np.random.<hàm> toàn cục.
Ngoại lệ ghi tường minh trong EXCEPTIONS.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parents[1] / "culler" / "engine" / "stage2"
FILES = sorted(p for p in ENGINE.glob("*.py"))

FORBIDDEN_STR = {"timestamp", "path", "mtime", "file_size"}
FORBIDDEN_ATTR = {"st_mtime", "st_ctime", "st_atime", "st_size", "mtime", "timestamp"}
LISTING_ATTR = {"listdir", "scandir", "walk", "glob", "iglob", "rglob", "iterdir"}
PATHY_NAMES = {"path", "paths", "image_path", "files", "filename", "fname", "file", "name", "names"}
ORDER_FUNCS = {"sorted", "min", "max"}

# (file, luật) được miễn — có lý do
EXCEPTIONS = {
    # ids.py định nghĩa danh sách khoá cấm (FORBIDDEN_KEYS) để xoá chúng
    ("ids.py", "forbidden_str"),
    # ids.py / load_params dùng .is_file() & đọc file tham số; items.py đọc file geo qua đường dẫn
    # (không liệt kê thư mục) — không cần miễn luật nào khác.
}
# person.py được nhận đường dẫn ảnh để đọc điểm ảnh (image_path / path / files); cấm dùng trong
# so sánh/sắp xếp — luật "pathy_order" vẫn áp dụng cho nó.


def _exempt(fname: str, rule: str) -> bool:
    return (fname, rule) in EXCEPTIONS


def _names_in(node) -> set[str]:
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
    return out


def _is_call_attr(node, attr: str) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == attr


def scan(src: str, fname: str) -> list[str]:
    tree = ast.parse(src)
    bad = []

    def hit(node, rule, msg):
        if not _exempt(fname, rule):
            bad.append(f"{fname}:{getattr(node, 'lineno', '?')}: [{rule}] {msg}")

    for node in ast.walk(tree):
        # chuỗi hằng là khoá cấm (bỏ qua docstring: chỉ xét Constant nằm trong biểu thức)
        if isinstance(node, (ast.Subscript, ast.Call, ast.Compare, ast.Dict, ast.Tuple, ast.List, ast.Set)):
            for c in ast.iter_child_nodes(node):
                cands = [c]
                if isinstance(node, ast.Subscript):
                    cands = [node.slice]
                for cc in cands:
                    if isinstance(cc, ast.Constant) and cc.value in FORBIDDEN_STR:
                        hit(cc, "forbidden_str", f"khoá cấm {cc.value!r}")
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if isinstance(kw.value, ast.Constant) and kw.value.value in FORBIDDEN_STR:
                        hit(kw.value, "forbidden_str", f"khoá cấm {kw.value.value!r}")
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTR:
            hit(node, "forbidden_attr", f"thuộc tính cấm .{node.attr}")
        # liệt kê thư mục
        if isinstance(node, ast.Attribute) and node.attr in LISTING_ATTR:
            hit(node, "listing", f"liệt kê thư mục .{node.attr}")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] + ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            if any(m.split(".")[0] == "glob" for m in mods):
                hit(node, "listing", "import glob")
        # argsort().argsort()
        if _is_call_attr(node, "argsort"):
            inner = node.func.value
            if _is_call_attr(inner, "argsort"):
                hit(node, "argsort2", ".argsort().argsort()")
            if node.args and _is_call_attr(node.args[0], "argsort"):
                hit(node, "argsort2", "argsort(argsort(...))")
        # rankdata ordinal/first
        if isinstance(node, ast.Call) and (getattr(node.func, "id", None) == "rankdata"
                                           or getattr(node.func, "attr", None) == "rankdata"):
            for kw in node.keywords:
                if kw.arg == "method" and isinstance(kw.value, ast.Constant) and kw.value.value in ("ordinal", "first"):
                    hit(node, "rank_ties", "rankdata method phá hoà theo thứ tự")
        # sắp xếp / min / max theo đường dẫn, tên file
        if isinstance(node, ast.Call):
            fn = node.func
            is_order = (isinstance(fn, ast.Name) and fn.id in ORDER_FUNCS) or \
                       (isinstance(fn, ast.Attribute) and fn.attr == "sort")
            if is_order:
                used = set()
                for a in list(node.args) + [kw.value for kw in node.keywords]:
                    used |= _names_in(a)
                if isinstance(fn, ast.Attribute):
                    used |= _names_in(fn.value)
                if used & PATHY_NAMES:
                    hit(node, "pathy_order", f"sắp/so theo {sorted(used & PATHY_NAMES)}")
        if isinstance(node, ast.Compare):
            used = _names_in(node)
            # "x in files" (tra cứu thành viên) thì được; so sánh thứ tự/bằng với đường dẫn thì không
            ops_order = any(isinstance(o, (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq))
                            for o in node.ops)
            if ops_order and used & PATHY_NAMES:
                hit(node, "pathy_order", f"so sánh trên {sorted(used & PATHY_NAMES)}")
        # np.random không seed
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            v = node.func.value
            if isinstance(v, ast.Attribute) and v.attr == "random" and isinstance(v.value, ast.Name) \
                    and v.value.id in ("np", "numpy"):
                if node.func.attr in ("default_rng", "RandomState", "seed"):
                    if not node.args and not node.keywords:
                        hit(node, "rng_seed", f"np.random.{node.func.attr}() không seed")
                else:
                    hit(node, "rng_seed", f"np.random.{node.func.attr} toàn cục")
    return bad


def test_engine_files_found():
    assert any(p.name == "ids.py" for p in FILES)


@pytest.mark.parametrize("path", FILES, ids=[p.name for p in FILES])
def test_no_leak(path):
    bad = scan(path.read_text(encoding="utf-8"), path.name)
    assert not bad, "\n".join(bad)


# ---------------------------------------------------------------- tự kiểm bộ quét
@pytest.mark.parametrize("src", [
    "x = feat['timestamp']",
    "x = feat.get('path')",
    "t = os.stat(p).st_mtime",
    "fs = os.listdir(d)",
    "import glob",
    "r = v.argsort().argsort()",
    "r = np.argsort(np.argsort(v))",
    "o = sorted(ids, key=lambda i: files[i])",
    "o = sorted(paths)",
    "if image_path < other: pass",
    "r = rankdata(v, method='ordinal')",
    "z = np.random.rand(3)",
    "g = np.random.default_rng()",
])
def test_scanner_catches(src):
    assert scan(src, "x.py"), src


@pytest.mark.parametrize("src", [
    "g = np.random.default_rng(0)",
    "r = rankdata(v, method='average')",
    "o = sorted(items, key=lambda it: it['id'])",
    "rgb = _load_rgb(image_path)",
    "if it['id'] in files: pass",
    '"""docstring nhắc path và timestamp"""',
])
def test_scanner_allows(src):
    assert not scan(src, "x.py"), src
