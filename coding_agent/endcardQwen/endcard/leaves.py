"""落ち葉レイヤー（紅葉＝もみじ／カエデ＝楓／イチョウ＝銀杏）。バイバイ区間に降らせる。

葉の位置・回転・めくれは「葉番号と時刻 t の決定論的な関数」として計算する。
乱数は毎回その場でシードするので、ProcessPoolExecutor の各ワーカーで
フレームを描いても完全に同じ結果になる（背景と同じ方針）。

形状は 3 種:
  - momiji : 鋭く深く裂けたイロハモミジ風の星型
  - kaede  : 掌状に 5 裂したカエデ（楓）。左右の翼が大きく広がる
  - icho   : 中央に切れ込みのある扇形。放射脈と長い茎（黄金色に寄せる）
"""

from __future__ import annotations

import math
import random

from PIL import Image, ImageDraw

from . import config, drawing

_CACHE: dict = {}
M = 200  # マスター葉の一辺 px（大きくしたので精細さ確保）


# (塗り, 縁) — 秋の色
LEAF_PALETTE = [
    ((199, 63, 45), (120, 34, 26)),    # 0 赤
    ((224, 120, 40), (146, 68, 20)),   # 1 橙
    ((233, 162, 54), (158, 98, 28)),   # 2 琥珀
    ((232, 196, 74), (170, 132, 40)),  # 3 黄
    ((168, 52, 46), (96, 26, 24)),     # 4 深紅
    ((214, 148, 66), (140, 88, 30)),   # 5 金
]
_ICHO_COLORS = [2, 3, 5]               # イチョウは黄金色系に寄せる
SHAPES = ("momiji", "kaede", "icho")


# --- 形状ポリゴン（正規化: 上=-y / 下=+y, 付け根付近が原点）-----------------
def _star_poly(points=7, rot=-math.pi / 2, squash=0.92, r_in=0.46):
    pts = []
    for i in range(points * 2):
        r = 1.0 if i % 2 == 0 else r_in
        a = rot + i * math.pi / points
        pts.append((r * math.cos(a), r * math.sin(a) * squash))
    return pts


_KAEDE_RIGHT = [
    (0.13, -0.58), (0.42, -0.74), (0.33, -0.40),
    (0.98, -0.10), (0.56, 0.02),
    (0.92, 0.46), (0.34, 0.34),
    (0.14, 0.56), (0.04, 0.74),
]
_KAEDE_TIPS = [(0, -1.0), (0.42, -0.74), (-0.42, -0.74),
               (0.98, -0.10), (-0.98, -0.10), (0.92, 0.46), (-0.92, 0.46)]
_KAEDE_PALM = (0.0, 0.46)


def _kaede_poly():
    right = _KAEDE_RIGHT
    left = [(-x, y) for (x, y) in reversed(right)]
    return [(0.0, -1.0)] + right + left


_ICHO_RIGHT = [
    (0.00, 0.92),    # 茎の付け根
    (0.55, 0.20),    # 右辺（放射）
    (1.05, -0.28),   # 右の角（広く）
    (0.98, -0.58), (0.70, -0.82), (0.36, -0.92),   # 外縁（右の山・丸み）
    (0.14, -0.70), (0.05, -0.50),                  # 浅い中央ノッチへ
]
_ICHO_NOTCH = (0.0, -0.46)
_ICHO_RIMS = [(1.05, -0.28), (0.70, -0.82), (0.36, -0.92), (0.0, -0.46),
              (-0.36, -0.92), (-0.70, -0.82), (-1.05, -0.28)]


def _icho_poly():
    right = _ICHO_RIGHT
    left = [(-x, y) for (x, y) in reversed(right)]
    return right + [_ICHO_NOTCH] + left


def _scaled(poly, cx, cy, s, k=1.0):
    return [(cx + x * s * k, cy + y * s * k) for (x, y) in poly]


def _build_master(shape: str, fill, edge) -> Image.Image:
    img = Image.new("RGBA", (M, M), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = M / 2.0
    lw = max(1, int(M * 0.012))
    if shape == "momiji":
        s, cy = M * 0.42, M / 2.0
        poly = _star_poly()
        d.polygon(_scaled(poly, cx, cy, s, 1.08), fill=edge + (255,))
        d.polygon(_scaled(poly, cx, cy, s, 1.0), fill=fill + (255,))
        for i in range(0, 14, 2):
            a = -math.pi / 2 + i * math.pi / 7
            d.line([(cx, cy), (cx + s * 0.8 * math.cos(a),
                              cy + s * 0.8 * math.sin(a) * 0.92)],
                   fill=edge + (140,), width=max(1, int(M * 0.01)))
        sy0, sy1 = 0.40, 0.86
    elif shape == "kaede":
        s, cy = M * 0.34, M / 2.0 - 0.06 * (M * 0.34)
        poly = _kaede_poly()
        d.polygon(_scaled(poly, cx, cy, s, 1.09), fill=edge + (255,))
        d.polygon(_scaled(poly, cx, cy, s, 1.0), fill=fill + (255,))
        px, py = cx + _KAEDE_PALM[0] * s, cy + _KAEDE_PALM[1] * s
        for (tx, ty) in _KAEDE_TIPS:
            d.line([(px, py), (cx + tx * s, cy + ty * s)], fill=edge + (150,), width=lw)
        sy0, sy1 = 0.55, 1.12
    else:  # icho（扇形）
        s, cy = M * 0.30, M / 2.0 - 0.175 * (M * 0.30)
        poly = _icho_poly()
        d.polygon(_scaled(poly, cx, cy, s, 1.07), fill=edge + (255,))
        d.polygon(_scaled(poly, cx, cy, s, 1.0), fill=fill + (255,))
        px, py = cx + 0.0 * s, cy + 0.86 * s          # 茎付け根（扇の中心）
        for (rx, ry) in _ICHO_RIMS:
            d.line([(px, py), (cx + rx * s, cy + ry * s)], fill=edge + (120,),
                   width=max(1, int(M * 0.008)))
        sy0, sy1 = 0.90, 1.34
    d.line([(cx, cy + sy0 * s), (cx, cy + sy1 * s)], fill=edge + (255,),
           width=max(2, int(M * 0.022)))
    return img


def _masters() -> list[list[Image.Image]]:
    """[形状][色] のマスター葉スプライト（各プロセスで一度だけ生成）."""
    if "masters" in _CACHE:
        return _CACHE["masters"]
    masters = [[_build_master(shape, fill, edge) for (fill, edge) in LEAF_PALETTE]
               for shape in SHAPES]
    _CACHE["masters"] = masters
    return masters


def _params(idx: int) -> dict:
    """葉番号から決定論的にパラメータを生成（ワーカー間で同一）."""
    rng = random.Random(9173 + idx * 131)
    shape = rng.randrange(len(SHAPES))
    if shape == SHAPES.index("icho"):
        color = _ICHO_COLORS[rng.randrange(len(_ICHO_COLORS))]
    else:
        color = rng.randrange(len(LEAF_PALETTE))
    return {
        "shape": shape,
        "x0": rng.uniform(-0.05, 1.05),
        "period": rng.uniform(2.9, 5.4),
        "phase": rng.random(),
        "swayAmp": rng.uniform(0.02, 0.06),
        "swayFreq": rng.uniform(0.25, 0.6),
        "swayPhase": rng.random(),
        "flipFreq": rng.uniform(0.6, 1.3),
        "flipPhase": rng.random(),
        "spin": rng.uniform(-0.85, 0.85),
        "spin0": rng.random(),
        "size": rng.uniform(52.0, 108.0),
        "color": color,
        "alpha": rng.uniform(0.72, 1.0),
        "depth": rng.uniform(0.85, 1.15),
    }


def _fade(t: float) -> float:
    s = config.LEAF_START
    end = config.DURATION
    if t < s or t > end:
        return 0.0
    a_in = (t - s) / max(1e-6, config.LEAF_FADE_IN)
    a_out = (end - t) / max(1e-6, config.LEAF_FADE_OUT)
    return min(1.0, max(0.0, a_in), max(0.0, a_out))


def draw(frame: Image.Image, t: float) -> None:
    """frame(RGBA, 1x) に落ち葉を描き込む（キャラの手前＝前景）."""
    g = _fade(t)
    if g <= 0.001:
        return
    masters = _masters()
    W, H = config.WIDTH, config.HEIGHT
    dt = t - config.LEAF_START
    y_top = -0.12 * H
    span = 1.24 * H
    for idx in range(config.LEAF_COUNT):
        pr = _params(idx)
        u = ((dt / pr["period"]) + pr["phase"]) % 1.0
        y = y_top + u * span
        x = pr["x0"] * W + pr["swayAmp"] * W * math.sin(
            2 * math.pi * (pr["swayFreq"] * dt + pr["swayPhase"]))
        flip = 0.30 + 0.70 * abs(math.cos(2 * math.pi * (pr["flipFreq"] * dt + pr["flipPhase"])))
        angle = 360.0 * (pr["spin"] * dt + pr["spin0"])
        size = pr["size"] * pr["depth"]
        im = masters[pr["shape"]][pr["color"]].resize(
            (max(2, round(size * flip)), max(2, round(size))), Image.BILINEAR)
        im = im.rotate(angle, Image.BILINEAR, expand=True)
        alpha = g * pr["alpha"]
        if alpha < 0.999:
            im = drawing.with_alpha(im, alpha)
        frame.paste(im, (int(round(x - im.width / 2)), int(round(y - im.height / 2))), im)
