"""Tầng 2 — luồng ứng dụng: Lọc mạnh hơn (refine) và Chọn N ảnh đẹp (topn). SPEC §3, §6, §7, §9.

Bước 1–8 (nạp, chủ thể, đặc trưng người, pha, cấu trúc, điểm) tính MỘT lần và cache ở
`<thư mục>/.culler/stage2/` (JSON, không pickle) + bộ nhớ; đổi mức lọc / đổi N chỉ chạy bước 9 (< 1 s)
hoặc chỉ cắt thứ tự (không gọi engine). Ghi kết quả vào session["stage2"] (§3.1).

File này KHÔNG chứa logic engine: mọi quyết định do culler.engine.stage2.* đưa ra; ở đây chỉ
điều phối, cache, ghi đè tay của người dùng và ghi nhãn học.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional

from . import pipeline
from .pipeline import SESSION_LOCK, load_session, update_session

VERSION = 1
LEVEL_NAMES = {1: "Gọn", 2: "Mạnh", 3: "Rất mạnh"}
LEVEL_HELP = {1: "Mỗi nhóm nhỏ giữ 1 ảnh", 2: "Mỗi chuỗi giữ vài ảnh tiêu biểu",
              3: "Mỗi chuỗi chỉ giữ 1 ảnh, có thể bỏ sót người"}
DEFAULT_TOPN_OPTIONS = {"balance": 1.0, "per_person_min": True, "scene_per_phase": True,
                        "within_filter": False, "always_manual": False}
EMPTY_OVERRIDES = {"pin": [], "ban": [], "keep": [], "drop": [], "pair_answers": [], "swap": [],
                   "skip": []}

_LOCK = threading.RLock()        # một lượt tính bước 1–8 tại một thời điểm
_MEM: dict = {}                  # {thư mục: {"core": ..., "inputs": ..., "base": ...}} (1 thư mục)


class Stage2Error(Exception):
    """Lỗi có thông báo tiếng Việt cho người dùng."""


# ------------------------------------------------------------------ engine (nạp trễ)
def _eng() -> SimpleNamespace:
    """Các hàm engine theo CONTRACT.md. Test thay hàm này bằng engine giả."""
    from ..engine.stage2 import ids, subjects, person, phase, structure, score
    from ..engine.stage2 import filter as flt
    from ..engine.stage2 import topn
    from .stage2_io import load_inputs
    try:
        from ..engine.stage2 import explain as expl
    except ImportError:
        expl = None
    ctx_cls = None
    try:
        from ..engine.stage2.select import Ctx as ctx_cls
    except ImportError:
        pass

    def represented(S, E, params, order, n):
        if ctx_cls is None or not hasattr(topn, "represented"):
            return None
        return topn.represented(S, E, _ctx(S, E, params), order, n)

    def topn_summary(S, E, params, order, n):
        if not hasattr(topn, "summary"):
            return None
        return topn.summary(order, n, S, E, ctx=_ctx(S, E, params), params=params)

    def ban_replace(S, E, params, order, n, x, pins, bans, options):
        if not hasattr(topn, "ban_replace"):
            return None
        return topn.ban_replace(S, E, params, order, n, x, pins=pins, bans=bans, options=options,
                                ctx=_ctx(S, E, params))

    ctx_cache: dict = {}

    def _ctx(S, E, params):
        """select.Ctx dựng một lần cho mỗi (S, E, params) — đổi mức/đổi N nhanh hơn."""
        if ctx_cls is None:
            return None
        k = (id(S), id(E), _h(params))
        c = ctx_cache.get(k)
        if c is None or c[0] is not S or c[1] is not E:
            ctx_cache.clear()
            c = ctx_cache[k] = (S, E, ctx_cls(S, E, params))
        return c[2]

    def select_level(S, E, params, level, drop_rejects=False, overrides=None):
        c = _ctx(S, E, params)
        kw = {"ctx": c} if c is not None else {}
        return flt.select_level(S, E, params, level, drop_rejects=drop_rejects, overrides=overrides, **kw)

    def rank_topn(S, E, params, pins, bans, options):
        c = _ctx(S, E, params)
        kw = {"ctx": c} if c is not None else {}
        return topn.rank_topn(S, E, params, pins, bans, options, **kw)

    return SimpleNamespace(
        load_inputs=load_inputs, load_params=ids.load_params,
        main_subjects=subjects.main_subjects, compute_person_feats=person.compute_person_feats,
        phase_labels=phase.phase_labels, build_structure=structure.build_structure,
        evaluate=score.evaluate, select_level=select_level, rank_topn=rank_topn,
        represented=represented, topn_summary=topn_summary, ban_replace=ban_replace,
        explain=getattr(expl, "explain", None),
        feature_version=getattr(ids, "STAGE2_FEATURE_VERSION", "s2-1"))


def engine_status() -> tuple[bool, str]:
    try:
        _eng()
        return True, ""
    except ImportError as e:
        return False, f"Bộ máy tầng 2 chưa sẵn sàng ({e.name or e})"


def _need_engine():
    try:
        return _eng()
    except ImportError as e:
        raise Stage2Error(f"Bộ máy tầng 2 chưa sẵn sàng (thiếu {e.name or e}).") from e


# ------------------------------------------------------------------ tiện ích
def _h(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
                        .encode("utf-8")).hexdigest()[:16]


def jsonable(x, keep_nan: bool = False):
    """Chuyển kiểu numpy/tuple/set sang JSON thuần (NaN/inf -> None trừ khi keep_nan)."""
    try:
        import numpy as np
    except ImportError:          # pragma: no cover
        np = None
    if isinstance(x, dict):
        return {str(k): jsonable(v, keep_nan) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v, keep_nan) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted(jsonable(v, keep_nan) for v in x)
    if np is not None:
        if isinstance(x, np.generic):
            x = x.item()
        elif isinstance(x, np.ndarray):
            return jsonable(x.tolist(), keep_nan)
    if isinstance(x, float) and not math.isfinite(x) and not keep_nan:
        return None
    return x


def stage2_dir(folder: Path) -> Path:
    d = Path(folder).resolve() / pipeline.WORK / "stage2"
    d.mkdir(parents=True, exist_ok=True)
    return d


# Cache tầng 2 trong thư mục album chỉ dùng JSON (không bao giờ pickle: thư mục ảnh có thể
# đến từ người khác). Tên file mới (*.json) nên các file .pkl cũ bị bỏ qua.
CORE_FILE, BASE_FILE = "core.json", "base.json"


def _json_load(f: Path):
    try:
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else None
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def _json_save(f: Path, obj) -> None:
    pipeline.atomic_write_text(f, json.dumps(obj, ensure_ascii=False))


def _plain(obj):
    """Bản JSON thuần (giữ NaN) — dùng cùng một dạng cho bộ nhớ và đĩa."""
    return json.loads(json.dumps(jsonable(obj, keep_nan=True)))


def quick_fingerprint(sess: dict) -> str:
    """Dấu vân tay nhanh của lựa chọn tầng 1 (theo đường dẫn, không đọc file). Chỉ dùng để biết
    có cần tính lại dấu vân tay nội dung hay không."""
    from .export import effective_choice
    rows = [[g.get("key"), [g["members"][i] for i in effective_choice(g)],
             bool(g.get("status") == "reviewed" and g.get("chosen") is not None)]
            for g in sess.get("groups", [])]
    return _h(rows)


def content_fingerprint(folder: Path, sess: dict) -> str:
    """Dấu vân tay nội dung như stage2_io.load_inputs, nhưng không nạp token (rẻ)."""
    from . import stage2_io as io
    sel = io.stage1_selection(sess)
    index, _ = io._feature_index(folder)
    have = [(p, m, index[str(Path(p))]) for p, m in sel
            if str(Path(p)) in index and Path(p).is_file()]
    ids = io._content_ids(folder, [(p, hit[0]) for p, _, hit in have])
    man: dict = {}
    for p, m, _ in have:
        man[ids[p]] = man.get(ids[p], False) or bool(m)
    return io.fingerprint(list(man.items()))


def _lock_check(folder: Path) -> bool:
    """Kiểm sổ lockbox (không nuốt lỗi)."""
    from . import stage2_labels as SL
    reg = SL.load_registry()
    if not any(e.get("role") == "lock" for e in (reg.get("albums") or {}).values()):
        return False
    idx = SL.album_index(Path(folder).resolve(), with_feats=False)
    e = SL.find_album(idx["hash"], idx["ids"], reg)
    return bool(e and e.get("role") == "lock")


def _is_locked(folder: Path) -> bool:
    """Album khoá không bao giờ được đưa vào học (§11). Kiểm lỗi -> coi như KHOÁ (fail-closed)."""
    try:
        return bool(_lock_check(folder))
    except Exception:
        return True


def _learn(folder: Path, sess: dict, category: str, key: str, a: str, b: str, xa=None, xb=None,
           label=None) -> bool:
    if _is_locked(folder):
        return False
    try:
        from ..engine import learn
        learn.record_stage2(category, sess.get("id", ""), key, a, b, jsonable(xa), jsonable(xb), label)
        return True
    except Exception:
        return False


def name_map(st: dict) -> dict:
    """{id: tên file} để thay token {#id} trong câu lý do của engine (chỉ tầng ứng dụng)."""
    return {cid: os.path.basename(v.get("file") or "") or cid[:8]
            for cid, v in (st.get("items") or {}).items()}


def render(text, names: dict):
    """explain.render_names: token {#id} -> tên file. Giữ nguyên None / chuỗi không có token."""
    if not isinstance(text, str) or "{#" not in text:
        return text
    try:
        from ..engine.stage2.explain import render_names
    except ImportError:
        import re
        return re.sub(r"\{#([0-9a-f]+)\}", lambda m: str(names.get(m.group(1), m.group(1)[:8])), text)
    return render_names(text, names)


# ------------------------------------------------------------------ bước 1–8 (có cache)
def _links(ov: dict) -> tuple[list, list]:
    must, cannot = [], []
    for a, b, ans in ov.get("pair_answers", []):
        pair = tuple(sorted((a, b)))
        (must if ans == "same" else cannot if ans == "diff" else []).append(pair)
    return sorted(set(must)), sorted(set(cannot))


def _workers() -> Optional[int]:
    try:
        w = int(os.environ.get("CULLER_WORKERS", ""))
        return w if w > 0 else None
    except ValueError:
        return None


def ensure_core(folder: Path, sess: dict, params: dict, ov: dict, *, force: bool = False,
                phase: Callable[[str], None] = lambda s: None,
                progress: Optional[Callable[[int, int], None]] = None,
                log: Callable[[str], None] = lambda s: None,
                eng: Optional[SimpleNamespace] = None) -> dict:
    """Trả core = {S, E, phase, files, manual, fp, quick, ...}. Không tính lại nếu không đổi."""
    eng = eng or _need_engine()
    folder = Path(folder).resolve()
    fkey = str(folder)
    must, cannot = _links(ov)
    quick = quick_fingerprint(sess)
    ph, lh = _h(params), _h([must, cannot])
    with _LOCK:
        mem = _MEM.get(fkey)
        if mem is None:
            _MEM.clear()
            mem = _MEM[fkey] = {}
        core_f = stage2_dir(folder) / CORE_FILE
        core = mem.get("core")
        if core is None:
            core = _json_load(core_f)

        def same(c):
            return (c is not None and c.get("version") == VERSION and c.get("params_hash") == ph
                    and c.get("links_hash") == lh and c.get("feature_version") == eng.feature_version)

        if not force and same(core) and core.get("quick") == quick:
            mem["core"] = core
            return core
        # cần đầu vào (đọc features.json + token); dấu vân tay nội dung quyết định có tính lại không
        inputs = mem.get("inputs")
        if inputs is None or inputs["quick"] != quick:
            phase("Đang nạp kết quả tầng 1")
            t0 = time.time()
            items, files, fp, missing = eng.load_inputs(folder, sess)
            if not items:
                raise Stage2Error("Tầng 1 chưa giữ lại ảnh nào để lọc thêm.")
            inputs = mem["inputs"] = {"quick": quick, "items": items, "files": files, "fp": fp,
                                      "missing": missing}
            log(f"Nạp {len(items)} ảnh từ tầng 1 trong {time.time() - t0:.1f}s"
                + (f" ({len(missing)} ảnh thiếu)" if missing else ""))
        items, files, fp = inputs["items"], inputs["files"], inputs["fp"]
        if not force and same(core) and core.get("fp") == fp:     # chỉ đổi tên/đường dẫn
            core["quick"], core["files"] = quick, dict(files)
            _json_save(core_f, core)
            mem["core"] = core
            return core
        # bước 1–4: chủ thể, đặc trưng người, pha (cache theo fp + params)
        bkey = (fp, ph, eng.feature_version)
        base = mem.get("base")
        if force or base is None or base.get("key") != list(bkey):
            base_f = stage2_dir(folder) / BASE_FILE
            disk = None if force else _json_load(base_f)
            if disk is not None and disk.get("key") == list(bkey):
                base = disk
            else:
                phase("Đang xác định người chính")
                subj = _plain({it["id"]: eng.main_subjects(it["feat"], params) for it in items})
                base = {"key": list(bkey), "subj": subj, "phase": None}
            base["pfeat"] = None
            mem["base"] = base
        if base.get("pfeat") is None:
            phase("Đang phân tích người trong ảnh (lần đầu sẽ chậm)")
            t0 = time.time()
            base["pfeat"] = eng.compute_person_feats(items, files, stage2_dir(folder), _workers(),
                                                     progress=progress, params=params,
                                                     subj=base["subj"])
            log(f"Đặc trưng người: {time.time() - t0:.1f}s")
        if base.get("phase") is None:
            phase("Đang chia pha buổi chụp")
            base["phase"] = _plain(_phase_labels(eng, items, params, base["pfeat"]))
            _json_save(stage2_dir(folder) / BASE_FILE,
                       {"key": base["key"], "subj": base["subj"], "phase": base["phase"]})
        phase("Đang gom chuỗi và nhóm nhỏ")
        t0 = time.time()
        S = eng.build_structure(items, base["subj"], base["pfeat"], base["phase"], params,
                                must_link=[list(p) for p in must], cannot_link=[list(p) for p in cannot])
        phase("Đang chấm điểm ảnh")
        E = eng.evaluate(items, base["subj"], base["pfeat"], S, base["phase"], params)
        log(f"Cấu trúc + điểm: {time.time() - t0:.1f}s")
        core = {"version": VERSION, "feature_version": eng.feature_version, "params_hash": ph,
                "links_hash": lh, "fp": fp, "quick": quick, "S": S, "E": E,
                "phase": dict(base["phase"]), "files": dict(files),
                "manual": {it["id"]: bool(it.get("stage1_manual")) for it in items},
                "missing": list(inputs["missing"]), "built": time.time()}
        core = _plain(core)
        _json_save(core_f, core)
        mem["core"] = core
        return core


def _phase_labels(eng, items, params, pfeat):
    import inspect
    try:
        takes = "pfeat" in inspect.signature(eng.phase_labels).parameters
    except (TypeError, ValueError):
        takes = False
    return eng.phase_labels(items, params, pfeat=pfeat) if takes else eng.phase_labels(items, params)


def clear_memory():
    with _LOCK:
        _MEM.clear()


# ------------------------------------------------------------------ khối session["stage2"]
def _overrides(st: Optional[dict]) -> dict:
    ov = {k: list(v) for k, v in EMPTY_OVERRIDES.items()}
    for k, v in ((st or {}).get("overrides") or {}).items():
        ov[k] = list(v)
    return ov


def _base_block(core: dict, params: dict, old: Optional[dict]) -> dict:
    S, E, phs = core["S"], core["E"], core["phase"]
    items = {}
    for cid, e in E.items():
        si = S.get("item", {}).get(cid, {})
        items[cid] = {
            "file": core["files"].get(cid, ""), "series": si.get("series"),
            "subgroup": si.get("subgroup"), "persons": list(si.get("persons", [])),
            "phase": phs.get(cid), "kind": e.get("kind"), "q": e.get("q"), "q01": e.get("q01"),
            "parts": e.get("parts", {}), "parts_sub": e.get("parts_sub", {}),
            "rank_in_subgroup": e.get("rank_in_subgroup"), "faults": list(e.get("faults") or []),
            "reject": e.get("reject"), "tier": e.get("tier"), "close": bool(e.get("close")),
            "stage1_manual": bool(core["manual"].get(cid, False))}
    series = {sid: {"subgroups": list(s.get("subgroups", [])), "persons": list(s.get("persons", [])),
                    "confidence": s.get("confidence"), "weak_links": list(s.get("weak_links", []))}
              for sid, s in S.get("series", {}).items()}
    pairs = {cid: [list(x) for x in nb] for cid, nb in (S.get("neighbors") or {}).items()}
    blk = {"version": VERSION, "stage1_fingerprint": core["fp"], "stage1_quick": core["quick"],
           "feature_version": core["feature_version"], "params": params,
           "items": items, "series": series, "pairs": pairs, "stale": False,
           "missing": len(core.get("missing", [])),
           "overrides": _overrides(old)}
    for k in ("filter", "topn"):
        if old and old.get(k):
            blk[k] = old[k]
    return jsonable(blk)


def _apply_filter_overrides(res: dict, ov: dict, E: dict) -> tuple[list, dict]:
    keep = [i for i in res.get("keep", []) if i in E]
    ks = set(keep)
    dec = {k: dict(v) for k, v in (res.get("decisions") or {}).items()}
    for cid in ov.get("drop", []):
        if cid in E:
            ks.discard(cid)
            d = dec.setdefault(cid, {})
            d.update(keep=False, reason="Bạn đã chọn bỏ ảnh này", manual=True)
    for cid in ov.get("keep", []):
        if cid in E:
            ks.add(cid)
            d = dec.setdefault(cid, {})
            d.update(keep=True, reason="Bạn đã chọn giữ ảnh này", manual=True)
            d.pop("replaced_by", None)
    for cid in E:
        dec.setdefault(cid, {}).setdefault("keep", cid in ks)
        dec[cid]["keep"] = cid in ks
    order = [i for i in keep if i in ks] + sorted(ks - set(keep))
    return order, dec


def _select(eng, core, params, level, drop_rejects, ov):
    res = eng.select_level(core["S"], core["E"], params, int(level), drop_rejects=bool(drop_rejects),
                           overrides={"keep": ov.get("keep", []), "drop": ov.get("drop", []),
                                      "pair_answers": ov.get("pair_answers", [])})
    keep, dec = _apply_filter_overrides(res, ov, core["E"])
    return res, keep, dec


def _filter_block(eng, core, params, level, drop_rejects, ov) -> dict:
    res, keep, dec = _select(eng, core, params, level, drop_rejects, ov)
    answered = {tuple(sorted(p[:2])) for p in ov.get("pair_answers", [])}
    answered |= {tuple(sorted(p[:2])) for p in ov.get("skip", [])}
    queue = [list(q) for q in res.get("queue", []) if tuple(sorted(q[:2])) not in answered]
    counts = {}
    for lv in (1, 2, 3):
        if lv == int(level):
            counts[str(lv)] = len(keep)
        else:
            counts[str(lv)] = len(_select(eng, core, params, lv, drop_rejects, ov)[1])
    return jsonable({"level": int(level), "drop_rejects": bool(drop_rejects), "keep": keep,
                     "decisions": dec, "queue": queue, "per_series": res.get("per_series", {}),
                     "counts": counts, "total": len(core["E"]), "stats": res.get("stats", {}),
                     "warning": res.get("warning")})


def _resolve_n(n, pct, total: int) -> int:
    if n is not None and str(n).strip() != "":
        try:
            n = int(n)
        except (TypeError, ValueError):
            raise Stage2Error("Số ảnh N không hợp lệ.")
    elif pct is not None and str(pct).strip() != "":
        try:
            p = float(pct)
        except (TypeError, ValueError):
            raise Stage2Error("Tỉ lệ % không hợp lệ.")
        if not 0 < p <= 100:
            raise Stage2Error("Tỉ lệ % phải trong khoảng 1–100.")
        n = int(round(p / 100.0 * total))
    else:
        n = 100
    if n < 1:
        raise Stage2Error("N phải lớn hơn 0.")
    return n


def _apply_swaps(order: list, swaps: list) -> list:
    order = list(order)
    for a, b in swaps:
        if a in order and b in order:
            i, j = order.index(a), order.index(b)
            order[i], order[j] = b, a
        elif a in order:
            order[order.index(a)] = b
    return order


def _effective_n(E: dict, order: list, n: int) -> int:
    """§7.4: N ≥ số ảnh -> lấy hết trừ ảnh xếp cuối (R1/R2)."""
    if n >= len(order):
        return sum(1 for i in order if (E.get(i) or {}).get("tier") not in ("R1", "R2"))
    return n


def _topn_summary(core: dict, order: list, n: int, scope_n: Optional[int], eng=None, params=None,
                  messages=None) -> dict:
    S, E = core["S"], core["E"]
    sel = order[:n]
    it = S.get("item", {})
    ser_all = set(S.get("series", {}))
    ser_sel = {it.get(i, {}).get("series") for i in sel} - {None}
    per_all = set(S.get("persons", {}))
    per_sel = {p for i in sel for p in it.get(i, {}).get("persons", [])}
    missing = sorted(per_all - per_sel)
    rep = {}
    for p in missing:        # ảnh tốt nhất của người chưa có ảnh (để hiện)
        mem = [i for i in S["persons"].get(p, []) if i in E]
        if mem:
            rep[p] = max(mem, key=lambda i: (E[i].get("q01") or 0.0, i))
    total = len(E)
    rejects = sum(1 for i in E if E[i].get("reject") or E[i].get("tier") in ("R1", "R2"))
    notes = []
    eng_sum = None
    if eng is not None and getattr(eng, "topn_summary", None):
        try:
            eng_sum = eng.topn_summary(S, E, params, order, n)
        except Exception:
            eng_sum = None
    if eng_sum is not None:
        notes = list(messages or []) + [m for m in eng_sum.get("messages", [])
                                        if m not in (messages or [])]
    elif n >= len(order):
        notes.append(f"Album chỉ còn {total} ảnh sau bước lọc trùng; đã giữ {len(sel)}"
                     + (f", bỏ {total - len(sel)} ảnh lỗi." if total > len(sel) else "."))
    if eng_sum is None and scope_n is not None and n > scope_n:
        notes.append(f"N lớn hơn số ảnh đã lọc mạnh ({scope_n}); chỉ chọn được {min(n, len(order))} ảnh.")
    if eng_sum is None and len(ser_sel) < len(ser_all) and n < len(ser_all):
        notes.append(f"Với {n} ảnh, khoảng {len(ser_all) - len(ser_sel)} chuỗi (ước tính) không có ảnh.")
    if eng_sum is None and n < len(per_all):
        notes.append("N nhỏ hơn số người chính; ưu tiên ảnh nhóm.")
    line = (f"Đã chọn {len(sel)}/{total} ảnh · có ảnh ở {len(ser_sel)}/{len(ser_all)} chuỗi (ước tính)"
            f" · {len(per_sel)}/{len(per_all)} người chính")
    if missing:
        line += f" · {len(missing)} người chưa có ảnh ▸"
    return {"selected": len(sel), "total": total, "series_with": len(ser_sel),
            "series_total": len(ser_all), "persons_with": len(per_sel), "persons_total": len(per_all),
            "persons_missing": missing, "persons_missing_best": rep, "rejects": rejects,
            "notes": notes, "line": line}


def _topn_key(core, opts, pins, bans) -> str:
    return _h([core["fp"], core["params_hash"], core["links_hash"], opts, sorted(pins), sorted(bans)])


def _scope(eng, core, params, st, opts, ov):
    if not opts.get("within_filter"):
        return None
    f = (st or {}).get("filter")
    if f:
        return list(f["keep"])
    _, keep, _ = _select(eng, core, params, params.get("DEFAULT_LEVEL", 2), False, ov)
    return keep


def _topn_block(eng, core, params, st, n, opts, ov, prev: Optional[dict] = None,
                force_rank: bool = False, raw: Optional[dict] = None) -> dict:
    """Bước 9b. Cùng tuỳ chọn/ghim/không lấy như lần trước -> chỉ cắt lại thứ tự (không gọi engine).
    raw: kết quả có sẵn (ví dụ ✕ Không lấy theo ban_replace)."""
    E = core["E"]
    pins = [i for i in ov.get("pin", []) if i in E]
    if opts.get("always_manual"):
        pins += [i for i, m in core["manual"].items() if m and i not in pins and i in E]
    bans = [i for i in ov.get("ban", []) if i in E and i not in pins]
    if len(pins) > n:
        raise Stage2Error(f"Bạn đã ghim {len(pins)} ảnh, nhiều hơn N = {n}. "
                          "Hãy bỏ ghim bớt hoặc tăng N.")
    scope = _scope(eng, core, params, st, opts, ov)
    eng_opts = {"balance": float(opts.get("balance", 1.0)),
                "per_person": bool(opts.get("per_person_min", True)),
                "scene_per_phase": bool(opts.get("scene_per_phase", True)),
                "filter_keep": scope, "n": n}
    key = _topn_key(core, [eng_opts[k] for k in ("balance", "per_person", "scene_per_phase")]
                    + [scope], pins, bans)
    messages = []
    rerun = False
    if raw is not None:
        raw = dict(raw)
    elif prev and not force_rank and prev.get("key") == key and prev.get("raw_order"):
        raw = {"order": prev["raw_order"], "reasons": prev.get("reasons", {}),
               "represented_by": prev.get("represented_by", {})}
    else:
        try:
            raw = eng.rank_topn(core["S"], E, params, pins, bans, eng_opts)
        except ValueError as e:          # TopNError: thông báo tiếng Việt của engine
            raise Stage2Error(str(e)) from e
        messages = list(raw.get("messages") or [])
        rerun = True
    swaps = [s for s in ov.get("swap", []) if s[0] in E and s[1] in E]
    order = _apply_swaps(list(raw["order"]), swaps)
    n_eff = _effective_n(E, order, n)
    reasons = dict(raw.get("reasons", {}))
    rep = raw.get("represented_by", {})
    if not rerun or swaps:               # N đổi / có đổi tay: ảnh đại diện theo Top-N mới (rẻ)
        try:
            r2 = eng.represented(core["S"], E, params, order, n_eff) if getattr(eng, "represented", None) else None
        except Exception:
            r2 = None
        if r2 is not None:
            rep, why = r2
            for i in list(reasons):
                if i not in rep and str(reasons[i]).startswith("Đã có ảnh đại diện"):
                    reasons.pop(i)
            reasons.update(why)
    for a, b in swaps:
        reasons[b] = "Bạn đã đổi sang ảnh này"
    blk = {"order": order, "raw_order": list(raw["order"]), "reasons": reasons,
           "represented_by": rep, "n": n_eff, "n_asked": n, "key": key,
           "options": dict(opts), "pins": pins, "bans": bans,
           "summary": _topn_summary(core, order, n_eff, len(scope) if scope is not None else None,
                                    eng, params, messages)}
    return jsonable(blk)


def _transact(folder: Path, body: Callable, *, force: bool = False, phase=lambda s: None,
              progress=None, log=lambda s: None):
    """Đọc-sửa-ghi session["stage2"] TRONG pipeline.update_session (SESSION_LOCK).

    Bước nặng (1–8) được làm nóng trước, ngoài khoá; trong khoá đọc lại session hiện tại
    (overrides mới nhất), gọi body(eng, sess, st, ov, params, core, blk) -> (blk mới, extra) rồi ghi.
    Hai thao tác đồng thời vì vậy không xoá thay đổi của nhau."""
    eng = _need_engine()
    folder = Path(folder).resolve()
    sess0 = load_session(folder)
    if sess0 is None or not sess0.get("groups"):
        raise Stage2Error("Chưa chạy tầng 1 cho thư mục này. Hãy phân tích ảnh trước.")
    st0 = sess0.get("stage2")
    params = eng.load_params((st0 or {}).get("params_override") or None)
    ensure_core(folder, sess0, params, _overrides(st0), force=force, phase=phase, progress=progress,
                log=log, eng=eng)
    out: dict = {}

    def apply(sess):
        st = sess.get("stage2")
        ov = _overrides(st)
        core = ensure_core(folder, sess, params, ov, phase=phase, progress=progress, log=log, eng=eng)
        blk = _base_block(core, params, st)
        if st and st.get("params_override"):
            blk["params_override"] = st["params_override"]
        blk, extra = body(eng, sess, st, ov, params, core, blk)
        sess["stage2"] = blk
        out["blk"], out["extra"] = blk, extra or {}
    update_session(folder, apply)
    blk = dict(out["blk"])
    blk["_extra"] = out["extra"]
    return blk


# ------------------------------------------------------------------ API mức cao
def refine(folder: Path, level: int = 2, drop_rejects: bool = False,
           log: Callable[[str], None] = lambda s: None,
           progress: Optional[Callable[[int, int], None]] = None,
           phase: Callable[[str], None] = lambda s: None, force: bool = False) -> dict:
    """Lọc mạnh hơn ở `level` (1/2/3). Trả session["stage2"] mới."""
    if int(level) not in LEVEL_NAMES:
        raise Stage2Error("Mức lọc phải là 1 (Gọn), 2 (Mạnh) hoặc 3 (Rất mạnh).")

    def body(eng, sess, st, ov, params, core, blk):
        phase("Đang chọn ảnh")
        blk["filter"] = _filter_block(eng, core, params, level, drop_rejects, ov)
        if blk.get("topn"):           # Top-N theo cấu trúc mới (nhanh)
            t = blk["topn"]
            blk["topn"] = _topn_block(eng, core, params, blk, t.get("n_asked", t["n"]),
                                      t.get("options", {}), ov, t)
        return blk, None
    return _transact(folder, body, force=force, phase=phase, progress=progress, log=log)


def topn(folder: Path, n=None, pct=None, options: Optional[dict] = None,
         log: Callable[[str], None] = lambda s: None,
         progress: Optional[Callable[[int, int], None]] = None,
         phase: Callable[[str], None] = lambda s: None, force: bool = False) -> dict:
    """Chọn N ảnh đẹp. Đổi N với cùng tuỳ chọn chỉ cắt lại thứ tự (không gọi engine)."""
    def body(eng, sess, st, ov, params, core, blk):
        prev = blk.get("topn")
        opts = dict(DEFAULT_TOPN_OPTIONS)
        if prev:
            opts.update(prev.get("options", {}))
        opts.update({k: v for k, v in (options or {}).items() if k in DEFAULT_TOPN_OPTIONS})
        try:
            opts["balance"] = max(0.0, min(2.0, float(opts["balance"])))
        except (TypeError, ValueError):
            raise Stage2Error("Giá trị cân bằng không hợp lệ (0–2).")
        nn = _resolve_n(n, pct, len(core["E"]))
        phase("Đang xếp hạng ảnh")
        blk["topn"] = _topn_block(eng, core, params, blk, nn, opts, ov, prev)
        if pct is not None and (n is None or str(n).strip() == ""):
            blk["topn"]["pct"] = float(pct)
        return blk, None
    return _transact(folder, body, force=force, phase=phase, progress=progress, log=log)


def _edit(folder: Path, mutate: Callable[[dict, dict, dict], Optional[dict]], rerun_topn=True,
          topn_raw: Optional[Callable] = None, need: str = "stage2"):
    """Sửa overrides rồi chạy lại bước 9 (rẻ). mutate(ov, blk, core) -> thông tin phụ.
    Toàn bộ chạy trong khoá phiên (xem _transact)."""
    def body(eng, sess, st, ov, params, core, blk):
        if not st:
            raise Stage2Error("Chưa chạy Lọc thêm cho thư mục này.")
        if need == "topn" and not st.get("topn"):
            raise Stage2Error("Chưa chạy Chọn N ảnh cho thư mục này.")
        extra = mutate(ov, blk, core) or {}
        for k in ov:
            seen, out = set(), []
            for v in ov[k]:
                t = json.dumps(v)
                if t not in seen:
                    seen.add(t)
                    out.append(v)
            ov[k] = out
        if _h(_links(ov)) != _h(_links(_overrides(st))):   # câu trả lời cặp -> dựng lại cấu trúc
            core = ensure_core(Path(folder).resolve(), sess, params, ov, eng=eng)
            blk = _base_block(core, params, st)
            if st.get("params_override"):
                blk["params_override"] = st["params_override"]
        blk["overrides"] = ov
        if blk.get("filter"):
            f = blk["filter"]
            blk["filter"] = _filter_block(eng, core, params, f["level"], f["drop_rejects"], ov)
        if blk.get("topn") and rerun_topn:
            t = blk["topn"]
            raw = topn_raw(eng, core, params, blk, ov, extra) if topn_raw else None
            blk["topn"] = _topn_block(eng, core, params, blk, t.get("n_asked", t["n"]),
                                      t.get("options", {}), ov, t, raw=raw)
        return blk, extra
    return _transact(folder, body)


def _sub(blk, cid):
    return (blk["items"].get(cid) or {}).get("subgroup")


def _ser(blk, cid):
    return (blk["items"].get(cid) or {}).get("series")


def refine_edit(folder: Path, data: dict) -> dict:
    """data: {"keep": id} | {"drop": id} | {"swap_best": [cũ, mới]} | {"clear": id} | {"reset": true}."""
    sess = load_session(folder) or {}

    def mut(ov, blk, core):
        E = core["E"]
        if data.get("reset"):
            ov["keep"], ov["drop"] = [], []
            return {"msg": "Đã khôi phục tất cả về đề xuất của máy."}
        if data.get("keep") in E:
            c = data["keep"]
            ov["drop"] = [x for x in ov["drop"] if x != c]
            ov["keep"].append(c)
            return {}
        if data.get("drop") in E:
            c = data["drop"]
            ov["keep"] = [x for x in ov["keep"] if x != c]
            ov["drop"].append(c)
            return {}
        if data.get("clear") in E:
            c = data["clear"]
            ov["keep"] = [x for x in ov["keep"] if x != c]
            ov["drop"] = [x for x in ov["drop"] if x != c]
            return {}
        sw = data.get("swap_best")
        if isinstance(sw, (list, tuple)) and len(sw) == 2 and sw[0] in E and sw[1] in E:
            old, new = sw
            ov["keep"] = [x for x in ov["keep"] if x != old] + [new]
            ov["drop"] = [x for x in ov["drop"] if x != new] + [old]
            if _sub(blk, old) and _sub(blk, old) == _sub(blk, new):
                _learn(folder, sess, "s2_pick", f"{_sub(blk, old)}", new, old,
                       E[new].get("parts_sub") or E[new].get("parts"),
                       E[old].get("parts_sub") or E[old].get("parts"))
            return {"msg": "Đã đổi ảnh đại diện."}
        raise Stage2Error("Thao tác không hợp lệ.")
    return _edit(folder, mut)


def refine_pair(folder: Path, a: str, b: str, answer: str) -> dict:
    """Trả lời hàng đợi "Cần bạn xem": answer = same | diff | skip."""
    if answer not in ("same", "diff", "skip"):
        raise Stage2Error("Câu trả lời không hợp lệ.")
    sess = load_session(folder) or {}

    def mut(ov, blk, core):
        if a not in core["E"] or b not in core["E"] or a == b:
            raise Stage2Error("Cặp ảnh không còn trong kết quả. Hãy tải lại trang.")
        key = sorted((a, b))
        ov["pair_answers"] = [p for p in ov["pair_answers"] if sorted(p[:2]) != key]
        ov["skip"] = [p for p in ov["skip"] if sorted(p[:2]) != key]
        if answer == "skip":
            ov["skip"].append(key)
            return {}
        ov["pair_answers"].append([key[0], key[1], answer])
        pp = _pair_p(core["S"], key[0], key[1])
        _learn(folder, sess, "s2_pair", "|".join(key), key[0], key[1], list(pp), None,
               1.0 if answer == "same" else 0.0)
        return {}
    return _edit(folder, mut)


def _pair_p(S, a, b):
    a, b = sorted((a, b))
    v = (S.get("pairs") or {}).get(f"{a}|{b}")
    return tuple(v) if v else (0.0, 0.0)


def topn_edit(folder: Path, data: dict) -> dict:
    """data: {"pin": id} | {"unpin": id} | {"ban": id} | {"unban": id} | {"swap": [ra, vào]} | {"reset": true}."""
    sess = load_session(folder) or {}
    old: dict = {}

    def mut(ov, blk, core):
        E = core["E"]
        t0 = blk.get("topn") or {}
        old["sel"] = list(t0.get("order", []))[:t0.get("n", 0)]
        if data.get("reset"):
            ov["pin"], ov["ban"], ov["swap"] = [], [], []
            return {"msg": "Đã khôi phục tất cả về đề xuất của máy."}
        for k, add, rm in (("pin", "pin", "ban"), ("ban", "ban", "pin")):
            c = data.get(k)
            if c in E:
                ov[rm] = [x for x in ov[rm] if x != c]
                ov[add].append(c)
                ov["swap"] = [s for s in ov["swap"] if c not in s]
                return {"action": k, "id": c}
        for k, rm in (("unpin", "pin"), ("unban", "ban")):
            c = data.get(k)
            if c in E:
                ov[rm] = [x for x in ov[rm] if x != c]
                return {}
        sw = data.get("swap")
        if isinstance(sw, (list, tuple)) and len(sw) == 2 and sw[0] in E and sw[1] in E:
            out_, in_ = sw
            ov["swap"] = [s for s in ov["swap"] if out_ not in s and in_ not in s] + [[out_, in_]]
            if _sub(blk, out_) and _sub(blk, out_) == _sub(blk, in_):
                _learn(folder, sess, "s2_pick", _sub(blk, out_), in_, out_,
                       E[in_].get("parts_sub") or E[in_].get("parts"),
                       E[out_].get("parts_sub") or E[out_].get("parts"))
            elif _same_unit(blk, out_, in_):
                _learn(folder, sess, "s2_global", f"swap:{out_}", in_, out_,
                       E[in_].get("parts"), E[out_].get("parts"))
            return {"msg": "Đã đổi ảnh."}
        raise Stage2Error("Thao tác không hợp lệ.")
    def ban_raw(eng, core, params, blk, ov, extra):
        """✕ Không lấy: giữ Top-N còn lại, thêm ảnh có ΔG lớn nhất (§7.5) nếu engine có."""
        if extra.get("action") != "ban" or not getattr(eng, "ban_replace", None):
            return None
        t = blk["topn"]
        if extra["id"] not in t["order"][:t["n"]]:
            return None
        pins = [i for i in ov.get("pin", []) if i in core["E"]]
        bans = [i for i in ov.get("ban", []) if i != extra["id"]]
        scope = _scope(eng, core, params, blk, t.get("options", {}), ov)
        try:
            r = eng.ban_replace(core["S"], core["E"], params, t["raw_order"], t["n"], extra["id"], pins,
                                bans, {"filter_keep": scope,
                                       "balance": float(t.get("options", {}).get("balance", 1.0)),
                                       "per_person": bool(t.get("options", {}).get("per_person_min", True)),
                                       "scene_per_phase": bool(t.get("options", {}).get("scene_per_phase", True))})
        except ValueError:
            return None
        if r is None:
            return None
        order = [i for i in r["order"] if i != extra["id"]]
        reasons = dict(t.get("reasons", {}))
        if r.get("added"):
            reasons[r["added"]] = "Thay cho ảnh bạn không lấy"
        return {"order": order, "reasons": reasons, "represented_by": {}}
    blk = _edit(folder, mut, topn_raw=ban_raw, need="topn")
    old_sel = old.get("sel", [])
    extra = blk.get("_extra", {})
    if extra.get("action") == "ban":
        t = blk["topn"]
        new_sel = t["order"][:t["n"]]
        added = [i for i in new_sel if i not in old_sel]
        x = extra["id"]
        if added:
            y = added[-1]
            name = os.path.basename(blk["items"].get(y, {}).get("file", "")) or y
            extra["msg"] = f"Đã thay bằng ảnh {name}"
            if _same_unit(blk, x, y):
                E = blk["items"]
                _learn(folder, sess, "s2_global", f"ban:{x}", y, x,
                       E[y].get("parts"), E[x].get("parts"))
    return blk


def _same_unit(blk, a, b) -> bool:
    """s2_global chỉ khi cùng chuỗi; không có chuỗi thì cùng pha (§11)."""
    sa, sb = _ser(blk, a), _ser(blk, b)
    if sa and sb:
        return sa == sb
    pa, pb = blk["items"].get(a, {}).get("phase"), blk["items"].get(b, {}).get("phase")
    return bool(pa) and pa == pb


# ------------------------------------------------------------------ trạng thái / khung nhìn
def check_stale(folder: Path, sess: Optional[dict] = None) -> bool:
    """Tầng 1 đổi (dấu vân tay nội dung khác) -> đánh dấu stage2["stale"] = True."""
    folder = Path(folder).resolve()
    sess = sess or load_session(folder)
    st = (sess or {}).get("stage2")
    if not st:
        return False
    q = quick_fingerprint(sess)
    if q == st.get("stage1_quick"):
        return bool(st.get("stale"))
    try:
        fp = content_fingerprint(folder, sess)
    except Exception:
        fp = None
    stale = fp != st.get("stage1_fingerprint")

    def fn(s):
        b = s.get("stage2")
        if b is not None:
            b["stale"] = stale
            if not stale:
                b["stage1_quick"] = q
    update_session(folder, fn)
    return stale


def status(folder: Optional[Path]) -> dict:
    """Tóm tắt cho trang chủ."""
    ok, why = engine_status()
    out = {"engine": ok, "engine_msg": why, "stage1_done": False, "has": False}
    if folder is None:
        return out
    sess = load_session(folder)
    if not sess or not sess.get("groups"):
        return out
    out["stage1_done"] = True
    st = sess.get("stage2")
    if not st:
        return out
    out.update(has=True, stale=check_stale(folder, sess), total=len(st.get("items", {})))
    f = st.get("filter")
    if f:
        out["filter"] = {"level": f["level"], "drop_rejects": f["drop_rejects"], "kept": len(f["keep"]),
                         "counts": f.get("counts", {}), "queue": len(f.get("queue", []))}
    t = st.get("topn")
    if t:
        names = name_map(st)
        sm = dict(t.get("summary", {}))
        sm["notes"] = [render(x, names) for x in sm.get("notes", [])]
        sm["line"] = render(sm.get("line"), names)
        sm.pop("persons_missing_best", None)
        out["topn"] = {"n": t["n"], "options": t.get("options", {}), "summary": sm,
                       "pct": t.get("pct")}
    return out


def _series_order(st: dict) -> list:
    items = st["items"]

    def key(sid):
        s = st["series"][sid]
        mem = [i for i, v in items.items() if v.get("series") == sid]
        best = max((items[i].get("q01") or 0.0 for i in mem), default=0.0)
        phs = sorted(items[i].get("phase") or "" for i in mem)
        return (phs[len(phs) // 2] if phs else "", -best, sid)
    return sorted(st["series"], key=key)


def series_view(folder: Path, view: str = "filter") -> dict:
    """Dữ liệu cho trang /series: chuỗi -> nhóm nhỏ -> ảnh, kèm quyết định của khung nhìn."""
    folder = Path(folder).resolve()
    sess = load_session(folder)
    st = (sess or {}).get("stage2")
    if not st:
        raise Stage2Error("Chưa chạy Lọc thêm cho thư mục này.")
    stale = check_stale(folder, sess)
    items = st["items"]
    f, t = st.get("filter"), st.get("topn")
    ov = _overrides(st)
    subs: dict = {}
    for cid, v in items.items():
        subs.setdefault(v.get("subgroup"), []).append(cid)
    for g in subs:
        subs[g].sort(key=lambda i: (items[i].get("rank_in_subgroup") if items[i].get("rank_in_subgroup")
                                    is not None else 1e9, -(items[i].get("q01") or 0.0), i))
    rank = {}
    if t:
        rank = {cid: r + 1 for r, cid in enumerate(t["order"])}
    names = name_map(st)
    rows = []
    for sid in _series_order(st):
        s = st["series"][sid]
        gs = [{"id": g, "members": subs.get(g, [])} for g in s["subgroups"]]
        rows.append({"id": sid, "confidence": s.get("confidence"), "weak_links": s.get("weak_links", []),
                     "persons": s.get("persons", []), "subgroups": gs})
    out_items = {}
    for cid, v in items.items():
        d = {"file": v.get("file"), "name": os.path.basename(v.get("file") or ""),
             "kind": v.get("kind"), "q01": v.get("q01"), "parts": v.get("parts", {}),
             "parts_sub": v.get("parts_sub", {}),
             "faults": v.get("faults", []), "reject": v.get("reject"), "close": v.get("close"),
             "tier": v.get("tier"), "manual": v.get("stage1_manual"), "series": v.get("series"),
             "subgroup": v.get("subgroup"), "persons": v.get("persons", []), "phase": v.get("phase"),
             "pinned": cid in ov["pin"], "banned": cid in ov["ban"]}
        if f:
            dec = f["decisions"].get(cid, {})
            d.update(keep=bool(dec.get("keep")), replaced_by=dec.get("replaced_by"),
                     p_same=dec.get("p_same"), reason=render(dec.get("reason"), names),
                     user=bool(dec.get("manual")))
        if t:
            d.update(rank=rank.get(cid), topn_reason=render(t.get("reasons", {}).get(cid), names),
                     represented_by=t.get("represented_by", {}).get(cid))
        out_items[cid] = d
    queue = []
    if f:
        for a, b, p in f.get("queue", [])[:30]:
            if a in items and b in items:
                queue.append({"a": a, "b": b, "p": p})
    return jsonable({"view": view, "stale": stale, "series": rows, "items": out_items,
                     "filter": {k: f[k] for k in ("level", "drop_rejects", "counts", "total")} | {"kept": len(f["keep"])} if f else None,
                     "topn": {"n": t["n"], "order": t["order"],
                              "summary": {**(t.get("summary") or {}),
                                          "notes": [render(x, names) for x in (t.get("summary") or {}).get("notes", [])]},
                              "options": t.get("options")} if t else None,
                     "queue": queue, "level_names": LEVEL_NAMES,
                     "persons": {p: [i for i in items if p in items[i].get("persons", [])]
                                 for p in sorted({p for v in items.values() for p in v.get("persons", [])})}})


def export_selection(folder: Path, stage: str) -> tuple[list, dict, dict]:
    """-> (danh sách id được chép, khối stage2, nhãn thư mục). Dùng bởi export.py."""
    sess = load_session(folder)
    st = (sess or {}).get("stage2")
    if not st:
        raise FileNotFoundError("Chưa chạy Lọc thêm (tầng 2) cho thư mục này")
    if stage == "filter":
        if not st.get("filter"):
            raise FileNotFoundError("Chưa chạy Lọc mạnh hơn cho thư mục này")
        return list(st["filter"]["keep"]), st, {"suffix": "_loc_manh"}
    if stage == "topn":
        t = st.get("topn")
        if not t:
            raise FileNotFoundError("Chưa chạy Chọn N ảnh đẹp cho thư mục này")
        return list(t["order"][:t["n"]]), st, {"suffix": f"_top{t['n']}"}
    raise ValueError("stage phải là 1, filter hoặc topn")
