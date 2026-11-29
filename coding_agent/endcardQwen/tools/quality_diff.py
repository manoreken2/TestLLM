"""2 枚の画像の差分統計を出す（エンコード画質の確認用）.

使い方: python tools/quality_diff.py out/stills/t5.00.png out/q_h265.png
"""

import sys

import numpy as np
from PIL import Image

if len(sys.argv) != 3:
    raise SystemExit(__doc__)

a = np.asarray(Image.open(sys.argv[1]).convert("RGB"), dtype=np.int16)
b = np.asarray(Image.open(sys.argv[2]).convert("RGB"), dtype=np.int16)
if a.shape != b.shape:
    raise SystemExit(f"サイズ不一致: {a.shape} vs {b.shape}")

d = np.abs(a - b)
per_px = d.max(axis=2)
print(f"{sys.argv[2]}")
print(f"  平均絶対差分 : {d.mean():.2f} / 255")
print(f"  最大差分     : {d.max()}")
print(f"  差分>8 の画素: {(per_px > 8).mean() * 100:.2f} %")
print(f"  差分>16 の画素: {(per_px > 16).mean() * 100:.2f} %")
