"""Engine giả CHỈ để test tầng app khi engine thật chưa có. Dùng: install()."""
import sys
import types
from pathlib import Path

CALLS = {"record": [], "train": 0, "download": 0, "init": 0}


def install():
    import culler
    pkg = types.ModuleType("culler.engine")
    pkg.__path__ = []
    models = types.ModuleType("culler.engine.models")
    features = types.ModuleType("culler.engine.features")
    similarity = types.ModuleType("culler.engine.similarity")
    scoring = types.ModuleType("culler.engine.scoring")
    learn = types.ModuleType("culler.engine.learn")

    def download_models(): CALLS["download"] += 1
    def init_worker(settings): CALLS["init"] += 1
    models.download_models, models.init_worker = download_models, init_worker

    def extract(path, settings):
        from PIL import Image
        if "broken" in Path(path).name:
            raise ValueError("ảnh hỏng")
        with Image.open(path) as im:
            w, h = im.size
        return {"w": w, "h": h, "stem": Path(path).stem.rsplit("_", 1)[0], "path": str(path)}
    features.extract = extract

    def build_groups(feats, settings):
        by = {}
        for i, f in enumerate(sorted(range(len(feats)), key=lambda i: feats[i]["path"])):
            by.setdefault(feats[f]["stem"], []).append(f)
        return [{"members": m, "similarity": 0.9, "kind": "similar" if len(m) > 1 else "single"}
                for m in by.values()]
    similarity.build_groups = build_groups

    def decide(mf, settings, weights, kind=None):
        n = len(mf)
        order = sorted(range(n), key=lambda i: -mf[i]["w"] * mf[i]["h"])
        if n == 1:
            bad = "blur" in mf[0]["path"]
            return {"use_case": "UC5" if bad else "single", "category": "scene", "rank": [0],
                    "keep": None if bad else 0, "scores": [1.0], "faults": [["Ảnh bị mờ"] if bad else []],
                    "vectors": [[0.1, 0.2]], "need_review": bad and settings.mode != "auto",
                    "reasons": ["Ảnh đơn bị lỗi"] if bad else [],
                    "info": [{"sharpness": 3.2, "exposure": 0.8, "people": 0, "eyes_open": None, "smile": None}]}
        ppl = "person" in mf[0]["path"]
        return {"use_case": "UC3" if ppl else "UC2", "category": "people" if ppl else "scene",
                "rank": order, "keep": order[0], "scores": [float(n - i) for i in range(n)],
                "faults": [["Nhắm mắt"] if i == order[-1] else [] for i in range(n)],
                "vectors": [[float(i), 1.0] for i in range(n)],
                "need_review": ppl and settings.mode != "auto" or settings.mode == "careful",
                "reasons": ["2 ảnh cùng 1 người nhắm mắt"] if ppl else [],
                "info": [{"sharpness": 5.0, "exposure": 0.7, "people": 2 if ppl else 0,
                          "eyes_open": 0.9 if ppl else None, "smile": 0.5 if ppl else None} for _ in range(n)]}
    scoring.decide = decide

    learn.load_weights = lambda: {}
    learn.record_choice = lambda *a, **k: CALLS["record"].append(a)
    def train():
        CALLS["train"] += 1
        return {"pairs": 1}
    learn.train = train

    for name, mod in [("models", models), ("features", features), ("similarity", similarity),
                      ("scoring", scoring), ("learn", learn)]:
        setattr(pkg, name, mod)
        sys.modules[f"culler.engine.{name}"] = mod
    sys.modules["culler.engine"] = pkg
    culler.engine = pkg
