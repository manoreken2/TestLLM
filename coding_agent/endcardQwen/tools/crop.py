"""画像の一部を切り出して拡大表示する（顔まわりの確認用）.

使い方: python tools/crop.py out/stills/t5.00.png 380 380 700 620 -o out/crop.png --scale 2
"""

import argparse
from pathlib import Path

from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("src", type=Path)
ap.add_argument("box", type=int, nargs=4, help="left top right bottom")
ap.add_argument("-o", "--out", type=Path, default=Path("out/crop.png"))
ap.add_argument("--scale", type=float, default=2.0)
a = ap.parse_args()

img = Image.open(a.src).convert("RGB").crop(tuple(a.box))
img = img.resize((int(img.width * a.scale), int(img.height * a.scale)), Image.LANCZOS)
a.out.parent.mkdir(parents=True, exist_ok=True)
img.save(a.out)
print(f"-> {a.out} {img.size}")
