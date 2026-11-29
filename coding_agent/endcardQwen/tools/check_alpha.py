"""透過が効いているか、完成動画を簡易チェックする."""

from pathlib import Path

from PIL import Image

f = Image.open("frames/frame_0050.png")
a = f.getchannel("A")
print("frame mode:", f.mode, "alpha min/max:", a.getextrema())

# 透過プレビュー: マゼンタ背景に合成して 1 コマ確認
bg = Image.new("RGBA", f.size, (255, 0, 255, 255))
bg.alpha_composite(f)
bg.convert("RGB").save("out/check_alpha.png")

# WebP のアルファ確認
w = Image.open("out/preview_alpha.webp")
print("webp:", w.mode, w.size, getattr(w, "n_frames", 1), "frames")
wa = w.convert("RGBA")
print("webp alpha min/max:", wa.getchannel("A").getextrema())
print("-> out/check_alpha.png")
