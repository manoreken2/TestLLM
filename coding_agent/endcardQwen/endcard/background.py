"""背景（森の地面）の生成。1 枚作って全フレームで使い回す.

設計は 1x（1920x1080）座標で行い、SS 倍キャンバスに描いてから縮小する。
"""

from __future__ import annotations

import math
import random

import numpy as np
from PIL import Image, ImageDraw

from . import config, drawing

S = config.SS
W = config.WIDTH
H = config.HEIGHT
GY = config.GROUND_Y


def _layer() -> tuple[Image.Image, drawing.ScaleDraw]:
    img = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    return img, drawing.ScaleDraw(ImageDraw.Draw(img), S)


def _blur(img: Image.Image, r: float) -> Image.Image:
    return drawing.blur(img, r * S)


def _gradient() -> Image.Image:
    """上部の森 → 地面際の階調（1x で作り SS へ拡大して使う）."""
    rows = np.zeros((H, 3), dtype=float)
    top = np.array(config.BG_TOP, dtype=float)
    mid = np.array(config.BG_MID, dtype=float)
    hor = np.array(config.BG_HORIZON, dtype=float)
    split = GY * 0.55
    for y in range(H):
        if y < split:
            rows[y] = top + (mid - top) * (y / split)
        elif y < GY:
            rows[y] = mid + (hor - mid) * ((y - split) / (GY - split))
        else:
            rows[y] = hor
    img = np.repeat(rows[:, None, :], W, axis=1).astype(np.uint8)
    return Image.fromarray(img, "RGB").resize((W * S, H * S), Image.BICUBIC)


def _trunks(layer: Image.Image) -> None:
    """奥の木立（ぼかし）."""
    s, d = _layer()
    rng = random.Random(4)
    for i in range(9):
        cx = -60 + i * (W + 160) / 8 + rng.uniform(-40, 40)
        w_top = rng.uniform(26, 46)
        w_bot = w_top * rng.uniform(1.25, 1.7)
        top = rng.uniform(-40, 90)
        bot = GY + rng.uniform(-16, 26)
        shade = rng.randint(-14, 12)
        col = tuple(max(0, min(255, c + shade)) for c in config.TRUNK[:3])
        d.polygon([(cx - w_top, top), (cx + w_top, top),
                   (cx + w_bot, bot), (cx - w_bot, bot)],
                  fill=col + (rng.randint(120, 190),))
        d.ellipse([cx - w_bot * 1.8, bot - 20, cx + w_bot * 1.8, bot + 24],
                  fill=col + (rng.randint(110, 170),))
        # 幹の明るい側面
        d.polygon([(cx - w_top * 0.2, top), (cx + w_top * 0.45, top),
                   (cx + w_bot * 0.5, bot), (cx - w_bot * 0.1, bot)],
                  fill=tuple(min(255, c + 34) for c in config.TRUNK[:3]) + (70,))
    drawing.paste(layer, _blur(s, 6))


def _canopy(layer: Image.Image) -> None:
    """上部の茂み."""
    s, d = _layer()
    rng = random.Random(11)
    for _ in range(52):
        cx = rng.uniform(-120, W + 120)
        cy = rng.uniform(-150, 200)
        r = rng.uniform(90, 250)
        d.ellipse([cx - r, cy - r * 0.68, cx + r, cy + r * 0.68],
                  fill=(44, 78, 52, rng.randint(110, 195)))
    drawing.paste(layer, _blur(s, 5))


def _light_shafts(layer: Image.Image) -> None:
    """木漏れ日の光柱."""
    s, d = _layer()
    rng = random.Random(7)
    for _ in range(6):
        x = rng.uniform(60, W - 60)
        w = rng.uniform(70, 150)
        skew = rng.uniform(120, 280)
        d.polygon([(x, -40), (x + w, -40), (x + w + skew, GY + 150), (x + skew, GY + 150)],
                  fill=(255, 246, 200, rng.randint(24, 44)))
    drawing.paste(layer, _blur(s, 24))


def _blade(d, x: float, y: float, h: float, lean: float, w: float, col) -> None:
    """湾曲した草の一本. 先端は y-h まで（必要なら呼び出し側で床丸め）."""
    if h <= 1:
        return
    d.line([(x, y),
            (x + lean * h * 0.22, y - h * 0.55),
            (x + lean * h * 0.68, y - h)],
           fill=col, width=w)


PAL_MID = [(108, 150, 70), (140, 178, 84), (176, 204, 106), (92, 132, 62), (206, 222, 132)]
PAL_CLUMP = [(98, 148, 66), (114, 164, 74), (86, 134, 60), (128, 178, 84)]
OUTLINE = (26, 26, 26, 255)          # アニメ風の黒輪郭


def _clump(d, cx: float, cy: float, r: float, rng: random.Random) -> None:
    """丸っこい葉が固まったアニメ風の草の株（黒輪郭）.

    中心を画面外に置き、上部の_scallop_（波打つ縁）だけを見せる。
    """
    ow = max(3.0, r * 0.030)                      # 輪郭の太さ
    base = PAL_CLUMP[rng.randrange(len(PAL_CLUMP))]
    dark = tuple(int(c * 0.72) for c in base)
    light = tuple(min(255, int(c * 1.16) + 8) for c in base)

    # 株の輪郭を作る円（本体 + 上部の膨らみ）
    lobes = [(cx, cy, r)]
    n = max(8, int(r / 24))
    for i in range(n):
        a = math.radians(-98 + 196 * i / (n - 1))
        rr = r * 0.92
        lobes.append((cx + math.sin(a) * rr,
                      cy - math.cos(a) * rr * 0.96,
                      r * rng.uniform(0.19, 0.30)))

    # 1) 黒い輪郭（全円を太く） → 2) 塗り（全円） で外周にだけ線が出る
    for x, y, rr in lobes:
        d.ellipse([x - rr - ow, y - rr - ow, x + rr + ow, y + rr + ow], fill=OUTLINE)
    for x, y, rr in lobes:
        d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=base + (255,))

    # 3) 内側の陰影（下に濃い三日月、左上に明るい面）。輪郭は描かない
    d.ellipse([cx - r * 0.86, cy - r * 0.80, cx + r * 0.86, cy + r * 0.98], fill=dark + (255,))
    d.ellipse([cx - r * 0.86, cy - r * 0.92, cx + r * 0.80, cy + r * 0.62], fill=base + (255,))
    d.ellipse([cx - r * 0.66, cy - r * 0.72, cx + r * 0.10, cy - r * 0.26], fill=light + (255,))


def _clumps() -> Image.Image:
    """前景の丸い草の株を独立 RGBA レイヤー（1x）で返す（動物より手前）."""
    s, d = _layer()
    rng = random.Random(2024)
    # 奥の株（小さめ・低め）
    for cx, cy, r in [(330, 1128, 228), (760, 1140, 222), (1190, 1132, 230), (1620, 1140, 224)]:
        _clump(d, cx, cy, r, rng)
    # 手前の株（大きく、互いに重なる）
    for cx, cy, r in [(120, 1152, 300), (545, 1186, 286), (980, 1108, 302),
                      (1405, 1178, 292), (1830, 1146, 300)]:
        _clump(d, cx, cy, r, rng)
    return drawing.downscale(s)


def _ground(layer: Image.Image) -> None:
    """低い草の地面（手前ほど密で背の高いボリュームに）."""
    s, d = _layer()
    far = np.array(config.GRASS_FAR, dtype=float)
    near = np.array(config.GRASS_NEAR, dtype=float)
    deep = np.array((78, 116, 58), dtype=float)
    for i, y in enumerate(range(GY - 30, H)):
        t = i / max(1, H - GY)
        base = far + (near - far) * min(1.0, t * 1.35)
        if t > 0.55:  # 手前ほど濃くして奥行きを出す
            base = base + (deep - base) * ((t - 0.55) / 0.45) * 0.55
        col = tuple(int(c) for c in base) + (255,)
        d.rectangle([0, y, W, y + 1], fill=col)
    # 奥の縁をぼかして背景と溶かす
    edge = Image.new("RGBA", s.size, (0, 0, 0, 0))
    ed = drawing.ScaleDraw(ImageDraw.Draw(edge), S)
    ed.ellipse([-260, GY - 96, W + 260, GY + 96], fill=tuple(int(c) for c in far) + (255,))
    s.paste(_blur(edge, 20), (0, 0), _blur(edge, 20))
    drawing.paste(layer, s)

    g, gd = _layer()
    rng = random.Random(23)

    # --- 中景（動物の足元より上は低く抑える）-------------------------------
    for _ in range(5200):
        y = rng.uniform(GY - 8, 812)
        depth = (y - GY) / max(1.0, H - GY)
        x = rng.uniform(-20, W + 20)
        hgt = rng.uniform(7, 15) + depth * rng.uniform(12, 30)
        hgt = min(hgt, max(4.0, y - (794.0 + rng.uniform(0, 22))))   # 動物の足より上に出さない
        lean = rng.uniform(-0.6, 0.6)
        col = PAL_MID[rng.randrange(len(PAL_MID))] + (rng.randint(150, 240),)
        _blade(gd, x, y, hgt, lean, max(1.0, hgt * 0.17), col)

    # 手前の高い草は置かない（丸い草の株のみが前景）。
    # 株で覆われない領域には追加の草を生やさない方針。
    drawing.paste(layer, g)

    # 地面の光だまり
    b, bd = _layer()
    for _ in range(28):
        cx = rng.uniform(0, W)
        cy = rng.uniform(GY + 16, 900)
        rx = rng.uniform(90, 270)
        bd.ellipse([cx - rx, cy - rx * 0.3, cx + rx, cy + rx * 0.3],
                   fill=tuple(config.GRASS_LIGHT) + (rng.randint(24, 58),))
    drawing.paste(layer, _blur(b, 15))


def _flowers_and_stones(layer: Image.Image) -> None:
    s, d = _layer()
    rng = random.Random(99)
    for _ in range(70):
        y = rng.uniform(GY + 26, 830)
        depth = (y - GY) / max(1.0, H - GY)
        x = rng.uniform(10, W - 10)
        r = 2.0 + depth * 4.4
        col = rng.choice([(252, 250, 236), (250, 226, 128), (238, 200, 226)])
        for k in range(5):
            a = math.radians(k * 72 + rng.uniform(0, 20))
            px, py = x + math.cos(a) * r, y + math.sin(a) * r * 0.6
            d.ellipse([px - r * 0.55, py - r * 0.55, px + r * 0.55, py + r * 0.55],
                      fill=col + (235,))
        d.ellipse([x - r * 0.5, y - r * 0.5, x + r * 0.5, y + r * 0.5],
                  fill=(244, 196, 92, 235))
    for _ in range(10):
        y = rng.uniform(GY + 50, 856)
        depth = (y - GY) / max(1.0, H - GY)
        x = rng.uniform(20, W - 20)
        rx = 8 + depth * 26
        base = tuple(int(168 - depth * 22 + k) for k in (0, -4, -12))
        d.ellipse([x - rx, y - rx * 0.55, x + rx, y + rx * 0.55], fill=base + (225,))
        d.ellipse([x - rx * 0.8, y - rx * 0.62, x + rx * 0.45, y - rx * 0.08],
                  fill=tuple(min(255, c + 26) for c in base) + (120,))
    drawing.paste(layer, s)


def _vignette() -> Image.Image:
    """画面端を暗くする RGBA レイヤー（1x）を返す（最前面）."""
    y, x = np.mgrid[0:H, 0:W].astype(float)
    cx, cy = W / 2, H * 0.5
    r = np.sqrt(((x - cx) / (W * 0.74)) ** 2 + ((y - cy) / (H * 0.80)) ** 2)
    mask = np.clip((r - 0.60) / 0.55, 0, 1) ** 1.7 * 96
    arr = np.zeros((H, W, 4), dtype=np.uint8)
    arr[..., :3] = (24, 38, 28)
    arr[..., 3] = mask.astype(np.uint8)
    vig = Image.fromarray(arr, "RGBA").resize((W * S, H * S), Image.BICUBIC)
    return drawing.downscale(vig)


def build_layers() -> dict:
    """合成用レイヤーを返す: base(後景 RGB) / fg(前景草 RGBA) / vig(RGBA)."""
    base, _ = _layer()
    base.paste(_gradient(), (0, 0))
    _trunks(base)
    _canopy(base)
    _light_shafts(base)
    _ground(base)
    _flowers_and_stones(base)
    return {"base": drawing.downscale(base).convert("RGB"),
            "fg": _clumps(),
            "vig": _vignette()}


def compose_full(layers: dict) -> Image.Image:
    """後景 + 前景草 + ヴィネットを合成した 1 枚の背景（RGB）."""
    img = layers["base"].convert("RGBA")
    img.alpha_composite(layers["fg"])
    img.alpha_composite(layers["vig"])
    return img.convert("RGB")


def build() -> Image.Image:
    """背景を 1 枚返す（RGB, 1x）."""
    return compose_full(build_layers())
