"""Web app (Flask) cục bộ: bắt đầu phân tích, duyệt ảnh, xuất kết quả."""
from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from typing import Optional

from flask import Flask, abort, jsonify, render_template, request, send_file

from ..config import MODES, Settings
from . import export as export_mod
from . import pipeline
from .pipeline import load_session, update_session

RETRAIN_EVERY = 10
MODE_LABELS = {"auto": "Tự động", "balanced": "Cân bằng", "careful": "Cẩn thận"}
MODE_HELP = {
    "auto": "Không bao giờ hỏi, máy tự chọn.",
    "balanced": "Hỏi ở ca khó có người và ảnh đơn bị lỗi.",
    "careful": "Hỏi ở mọi nhóm có người và nhóm không người khi điểm sát nhau.",
}


def _clamp_size(raw, default=640) -> int:
    try:
        v = int(raw)
    except (TypeError, ValueError):
        v = default
    return max(64, min(2400, v))


def _public_group(g: dict, detail: bool = True) -> dict:
    out = {k: g[k] for k in ("id", "status", "use_case", "category", "need_review", "reasons",
                             "keep", "chosen", "kind", "similarity", "key") if k in g}
    out["count"] = len(g["members"])
    out["names"] = [os.path.basename(m) for m in g["members"]]
    if detail:
        for k in ("members", "rank", "scores", "faults", "info"):
            out[k] = g.get(k, [])
    return out


def create_app(folder: Optional[Path] = None, out_dir: Optional[Path] = None) -> Flask:
    app = Flask(__name__)
    state = {
        "folder": None, "allowed": set(), "since_train": 0,
        "job": {"state": "idle", "done": 0, "total": 0, "phase": "", "error": None},
        "lock": threading.Lock(),
    }
    app.config["CULLER_STATE"] = state

    def set_folder(f: Path):
        f = Path(f).resolve()
        with state["lock"]:
            state["folder"] = f
            sess = load_session(f)
            state["allowed"] = {m for g in sess["groups"] for m in g["members"]} if sess else set()

    def cur_folder() -> Path:
        if state["folder"] is None:
            abort(404)
        return state["folder"]

    def thumbs_dir() -> Path:
        d = pipeline.work_dir(cur_folder()) / "thumbs"
        d.mkdir(exist_ok=True)
        return d

    def get_group(gid) -> tuple[dict, dict]:
        try:
            gid = int(gid)
        except (TypeError, ValueError):
            abort(400)
        sess = load_session(cur_folder())
        if sess is None or not (0 <= gid < len(sess["groups"])):
            abort(404)
        return sess, sess["groups"][gid]

    # ------------------------------------------------------------ trang
    @app.get("/")
    def home():
        return render_template("home.html", modes=[(m, MODE_LABELS[m], MODE_HELP[m]) for m in MODES],
                               default_folder=str(state["folder"] or ""),
                               default_out=str(out_dir or ""))

    @app.get("/review")
    def review_page():
        return render_template("review.html")

    @app.get("/groups")
    def groups_page():
        return render_template("groups.html")

    # ------------------------------------------------------------ phân tích
    @app.post("/api/start")
    def start():
        data = request.get_json(silent=True) or {}
        raw = str(data.get("folder", "")).strip().strip('"')
        folder = Path(raw).expanduser()
        mode = data.get("mode", "balanced")
        if mode not in MODES:
            return jsonify(error="Chế độ không hợp lệ"), 400
        if not raw or not folder.is_dir():
            return jsonify(error="Không tìm thấy thư mục ảnh. Hãy kiểm tra lại đường dẫn."), 400
        folder = folder.resolve()
        out_raw = str(data.get("out", "")).strip().strip('"')
        out = Path(out_raw).expanduser().resolve() if out_raw else pipeline.default_out_dir(folder)
        try:
            pipeline.check_out_dir(folder, out)
        except ValueError as e:
            return jsonify(error=str(e) + "."), 400
        with state["lock"]:
            if state["job"]["state"] == "running":
                return jsonify(error="Đang có một lượt phân tích chạy."), 409
            job = {"state": "running", "done": 0, "total": 0, "phase": "Đang bắt đầu", "error": None}
            state["job"] = job

        def run():
            try:
                def prog(d, t):
                    job["done"], job["total"] = d, t

                def phase(s):
                    job["phase"] = s
                pipeline.analyze(folder, Settings(mode=mode), out_dir=out,
                                 progress=prog, phase=phase)
                set_folder(folder)
                state["since_train"] = 0
                job["state"] = "done"
            except Exception as e:
                job["error"] = f"{type(e).__name__}: {e}"
                job["state"] = "error"

        threading.Thread(target=run, daemon=True).start()
        return jsonify(ok=True)

    @app.get("/api/status")
    def status():
        job = dict(state["job"])
        summary = None
        if state["folder"] is not None:
            sess = load_session(state["folder"])
            if sess:
                summary = pipeline.summarize(sess)
                summary["folder"] = sess["folder"]
        return jsonify(job=job, summary=summary)

    # ------------------------------------------------------------ nhóm
    @app.get("/api/groups")
    def groups():
        sess = load_session(state["folder"]) if state["folder"] else None
        if sess is None:
            return jsonify(groups=[], stats={"pending": 0, "reviewed": 0})
        which = request.args.get("filter", "pending")
        gs = sess["groups"]
        if which in ("pending", "reviewed", "auto"):
            sel = [g for g in gs if g["status"] == which]
        elif which == "multi":
            sel = [g for g in gs if len(g["members"]) > 1]
        else:
            sel = gs
        detail = request.args.get("detail") == "1"
        return jsonify(groups=[_public_group(g, detail) for g in sel],
                       stats=pipeline.summarize(sess))

    @app.get("/api/group/<gid>")
    def group(gid):
        _, g = get_group(gid)
        return jsonify(_public_group(g))

    @app.post("/api/choose")
    def choose():
        data = request.get_json(silent=True) or {}
        sess0, g0 = get_group(data.get("group"))
        gid = g0["id"]
        # nhóm được nhận theo khoá (tập ảnh), không chỉ theo số thứ tự: phân tích lại thì số đổi
        if data.get("key") is not None and data.get("key") != g0.get("key"):
            return jsonify(error="Nhóm này đã thay đổi (vừa phân tích lại). Hãy tải lại trang."), 409
        try:
            chosen = sorted({int(i) for i in data.get("chosen", [])})
        except (TypeError, ValueError):
            abort(400)
        n = len(g0["members"])
        if any(i < 0 or i >= n for i in chosen):
            abort(400)
        if len(chosen) > 1 or (not chosen and n > 1):
            return jsonify(error="Hãy chọn đúng 1 ảnh."), 400

        def apply(sess):
            g = sess["groups"][gid]
            if g.get("key") != g0.get("key"):
                raise ValueError("Nhóm đã thay đổi")
            g["chosen"], g["status"] = chosen, "reviewed"
            return g
        try:
            g = update_session(cur_folder(), apply)
        except ValueError:
            return jsonify(error="Nhóm này đã thay đổi (vừa phân tích lại). Hãy tải lại trang."), 409
        keep = g.get("keep")
        agreed = set(chosen) == (set() if keep is None else {keep})   # so sánh bằng set
        if n > 1 and chosen:
            try:
                from ..engine import learn
                learn.record_choice(sess0["id"], g["key"], g.get("category"), g["members"],
                                    g.get("vectors", []), chosen)
            except Exception as e:
                app.logger.warning("record_choice lỗi: %s", e)
        trained = None
        with state["lock"]:
            state["since_train"] += 1
            do_train = state["since_train"] >= RETRAIN_EVERY
            if do_train:
                state["since_train"] = 0
        if do_train:
            try:
                from ..engine import learn
                trained = learn.train()
            except Exception as e:
                app.logger.warning("train lỗi: %s", e)
        return jsonify(ok=True, agreed=agreed, trained=trained,
                       stats=pipeline.summarize(load_session(cur_folder())))

    @app.post("/api/train")
    def train():
        from ..engine import learn
        return jsonify(learn.train())

    # ------------------------------------------------------------ ảnh
    @app.get("/img")
    def img():
        if state["folder"] is None:
            abort(404)
        p = request.args.get("p", "")
        if p not in state["allowed"]:
            abort(404)
        size = _clamp_size(request.args.get("s"))
        src = Path(p)
        try:
            mt = src.stat().st_mtime_ns
        except OSError:
            abort(404)
        h = hashlib.sha1(f"{p}|{size}|{mt}".encode("utf-8")).hexdigest()
        t = thumbs_dir() / f"{h}.jpg"
        if not t.exists():
            from PIL import Image, ImageOps
            tmp = t.with_name(f"{t.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                with Image.open(src) as im:
                    im = ImageOps.exif_transpose(im)
                    im.thumbnail((size, size))
                    from ..imaging import to_8bit
                    im = to_8bit(im).convert("RGB")
                    im.save(tmp, "JPEG", quality=85)
            except Exception:
                abort(404)
            try:
                os.replace(tmp, t)
            except PermissionError:
                if not t.exists():
                    raise
        return send_file(t, mimetype="image/jpeg", max_age=3600)

    # ------------------------------------------------------------ xuất
    @app.post("/api/export")
    def do_export():
        data = request.get_json(silent=True) or {}
        out = str(data.get("out", "")).strip().strip('"') or None
        try:
            res = export_mod.export(cur_folder(), Path(out).expanduser() if out else None)
        except (FileNotFoundError, ValueError) as e:
            return jsonify(error=str(e)), 400
        return jsonify(res)

    if folder is not None:
        set_folder(folder)
    return app


def serve(host: str = "127.0.0.1", port: int = 8765, folder: Optional[Path] = None,
          open_browser: bool = True):
    app = create_app(folder)
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}"
    print(f"Mở trình duyệt tại: {url}")
    if open_browser and host in ("127.0.0.1", "localhost"):
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=host, port=port, debug=False, threaded=True)


def run_in_colab(port: int = 8765, folder: Optional[Path] = None):
    """Chạy server trong một thread và mở giao diện qua proxy của Colab."""
    app = create_app(folder)
    t = threading.Thread(target=lambda: app.run(host="127.0.0.1", port=port, debug=False,
                                                threaded=True, use_reloader=False), daemon=True)
    t.start()
    try:
        from google.colab import output  # type: ignore
    except ImportError:
        print(f"Không phải Colab. Mở http://127.0.0.1:{port}")
        return t
    try:
        print("Proxy:", output.eval_js(f"google.colab.kernel.proxyPort({port})"))
    except Exception:
        pass
    output.serve_kernel_port_as_window(port)
    return t
