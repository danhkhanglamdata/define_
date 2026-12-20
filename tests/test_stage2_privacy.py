"""Tầng 2 — riêng tư (SPEC §1.4 R4; PLAN §7 "Riêng tư").

- Không file ảnh/video nào được theo dõi hoặc sắp được thêm vào git (ngoài tests/fixtures/ nếu có).
- Không file nhãn D1 tầng 2 trong data/ (nhãn D1 để ngoài repo).
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MEDIA_EXT = (".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".mp4", ".mov", ".dng", ".cr2",
             ".cr3", ".nef", ".arw", ".raf", ".tif", ".tiff")
ALLOWED_PREFIX = ("tests/fixtures/",)


def _git(*args) -> list[str]:
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("không phải kho git")
    return [ln for ln in out.stdout.splitlines() if ln.strip()]


def _repo_files() -> list[str]:
    # đã theo dõi + chưa theo dõi nhưng không bị .gitignore (tức là có thể bị `git add .`)
    return _git("ls-files") + _git("ls-files", "--others", "--exclude-standard")


def test_no_media_files_in_repo():
    bad = [f for f in _repo_files()
           if f.lower().endswith(MEDIA_EXT) and not f.startswith(ALLOWED_PREFIX)]
    assert not bad, f"file ảnh/video trong repo: {bad[:10]}"


def test_no_stage2_label_files_in_data():
    bad = [f for f in _repo_files() if f.startswith("data/") and "stage2" in Path(f).name.lower()]
    on_disk = [str(p.relative_to(ROOT)) for p in (ROOT / "data").glob("*stage2*")] \
        if (ROOT / "data").is_dir() else []
    assert not bad and not on_disk, f"nhãn D1 tầng 2 phải để ngoài repo: {bad or on_disk}"
