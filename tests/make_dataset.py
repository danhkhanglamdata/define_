"""Tạo bộ ảnh thử: mỗi ảnh gốc -> 1 "burst" gồm bản nét, bản mờ, bản lệch khung, bản cháy sáng."""
import sys, random
from pathlib import Path
from PIL import Image, ImageFilter, ImageEnhance

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
random.seed(0)
for k, p in enumerate(sorted(src.glob("*.jpg"))):
    im = Image.open(p).convert("RGB")
    w, h = im.size
    variants = {
        "a_sharp": im,
        "b_blur": im.filter(ImageFilter.GaussianBlur(3)),
        "c_shift": im.crop((int(w*.03), int(h*.02), w, h)).resize((w, h)),
        "d_bright": ImageEnhance.Brightness(im).enhance(1.9),
        "e_motion": im.filter(ImageFilter.BoxBlur(2)),
    }
    for name, v in variants.items():
        v.save(dst / f"{p.stem}_{name}.jpg", quality=92)
print("ok", len(list(dst.glob('*.jpg'))))
