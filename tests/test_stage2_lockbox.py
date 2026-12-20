"""Sổ album + lockbox tầng 2 (tools/stage2_lockbox.py), HOME tạm."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import stage2_lockbox as LB  # noqa: E402
from culler.app import stage2_labels as SL  # noqa: E402

IDS_A = [f"{i:020x}" for i in range(10)]
IDS_B = [f"{i:020x}" for i in range(100, 110)]
V1 = {"commit": "c1", "code_hash": "h1"}
V2 = {"commit": "c2", "code_hash": "h2"}


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.delenv("PHOTO_CULLER_EVAL_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def test_register_list_paths(home):
    e = LB.register("d2", "chạy", "dev", IDS_A)
    assert e["code"] == "D2" and e["hash"] == SL.album_hash(IDS_A) and e["n"] == 10
    assert (home / ".photo-culler" / "eval" / "registry.json").is_file()
    rows = LB.list_albums()
    assert [r["code"] for r in rows] == ["D2"] and "ids" not in rows[0]
    with pytest.raises(LB.LockboxError):
        LB.register("D3", "chạy", "dev", IDS_A[:8])            # trùng ≥ 50% với D2
    with pytest.raises(LB.LockboxError):
        LB.register("D4", "chạy", "kiểm", IDS_B)               # vai trò sai


def test_d1_never_lock(monkeypatch):
    with pytest.raises(LB.LockboxError):
        LB.register("D1", "chạy", "lock", IDS_A)
    monkeypatch.setattr(LB, "D1_HASHES", {SL.album_hash(IDS_B)})
    with pytest.raises(LB.LockboxError):
        LB.register("K9", "chạy", "lock", IDS_B)
    assert LB.register("D1", "chạy", "dev", IDS_A)["role"] == "dev"
    with pytest.raises(LB.LockboxError):
        LB.register("D1", "chạy", "lock", IDS_A)


def test_dev_cannot_become_lock_and_open():
    LB.register("D2", "cưới", "dev", IDS_A)
    with pytest.raises(LB.LockboxError):
        LB.register("D2", "cưới", "lock", IDS_A)
    LB.register("K1", "cưới", "lock", IDS_B)
    e = LB.open_album("K1")
    assert e["role"] == "dev" and e["opened"]
    with pytest.raises(LB.LockboxError):
        LB.register("K1", "cưới", "lock", IDS_B)


def test_release_log():
    h = SL.album_hash(IDS_B)
    with pytest.raises(LB.LockboxError):
        LB.check_release(h, V1, release=False)
    assert LB.check_release(h, V1, release=True) == 0
    r = LB.record_run("K1", h, V1)
    assert r["run"] == 1 and r["commit"] == "c1" and r["date"]
    with pytest.raises(LB.LockboxError):
        LB.check_release(h, V1, release=True)                   # lần 2, cùng album + cùng phiên bản
    assert LB.check_release(h, V2, release=True) == 1
    assert LB.record_run("K1", h, V2)["run"] == 2
    assert LB.check_release(SL.album_hash(IDS_A), V1, release=True) == 0
    assert len(LB.load_log()) == 2
    assert LB.code_version()["code_hash"]


def test_is_locked(monkeypatch, tmp_path):
    LB.register("D2", "chạy", "dev", IDS_A)
    fake = {"a": {"ids": IDS_A, "hash": SL.album_hash(IDS_A)},
            "b": {"ids": IDS_B[:9], "hash": SL.album_hash(IDS_B[:9])}}
    monkeypatch.setattr(SL, "album_index", lambda folder, with_feats=True: fake[Path(folder).name])
    assert LB.is_locked(tmp_path / "a") is False
    assert LB.is_locked(tmp_path / "b") is False                  # chưa có album khoá
    LB.register("K1", "sân khấu", "lock", IDS_B)
    assert LB.is_locked(tmp_path / "b") is True                   # trùng 9/10 id dù hash khác
    assert LB.is_locked(tmp_path / "a") is False
    monkeypatch.setattr(SL, "album_index", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
    assert LB.is_locked(tmp_path / "b") is False


def test_eval_refuses_lock(monkeypatch, tmp_path):
    import eval_stage2 as ev
    LB.register("K1", "cưới", "lock", IDS_B)
    LB.register("V1", "cưới", "val", IDS_A)
    fake = {"k": {"ids": IDS_B, "hash": SL.album_hash(IDS_B)}, "v": {"ids": IDS_A, "hash": SL.album_hash(IDS_A)}}
    monkeypatch.setattr(SL, "album_index", lambda folder, with_feats=True: fake[Path(folder).name])
    with pytest.raises(SystemExit, match="KHOÁ"):
        ev.resolve_album(tmp_path / "k", None, "dev")
    with pytest.raises(SystemExit, match="dev"):
        ev.resolve_album(tmp_path / "v", None, "dev")
    with pytest.raises(SystemExit, match="nhãn"):
        ev.resolve_album(tmp_path / "v", None, "val")             # đúng vai trò nhưng chưa có nhãn
    SL.save_labels(SL.album_hash(IDS_A), SL.empty_labels())
    lab, code, _ = ev.resolve_album(tmp_path / "v", None, "val")
    assert code == "V1" and lab["stars"] == {}
    with pytest.raises(LB.LockboxError, match="release"):
        LB.check_release(SL.album_hash(IDS_B), V1, release=False)
