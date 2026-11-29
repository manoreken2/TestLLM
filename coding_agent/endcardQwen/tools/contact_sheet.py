"""キーフレームを 1 枚のコンタクトシートにまとめて確認用にする.

使い方: python tools/contact_sheet.py [png...] -o out/contact_sheet.png
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image


def build(paths: list[Path], out: Path, cols: int = 2, cell_w: int = 960) -> None:
    if not paths:
        raise SystemExit("画像が見つかりません")
    cell_h = int(cell_w * 9 / 16)
    rows = math.ceil(len(paths) / cols)
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (16, 18, 16))
    for i, p in enumerate(paths):
        img = Image.open(p).convert("RGB").resize((cell_w, cell_h), Image.LANCZOS)
        sheet.paste(img, ((i % cols) * cell_w, (i // cols) * cell_h))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"-> {out} ({out.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("out/contact_sheet.png"))
    ap.add_argument("--cols", type=int, default=2)
    args = ap.parse_args()

    paths = args.paths or sorted(Path("out/stills").glob("*.png"))
    build(paths, args.out, args.cols)


if __name__ == "__main__":
    main()
