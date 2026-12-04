"""キャラクター描画（ローカル座標: 足元が原点、上方向が -y）.

各キャラは「回転用スプライト」として生成する。
スプライト中心 = 前転のピボット（身長のおよそ 0.55H の高さ）。
"""

from __future__ import annotations

import math

from PIL import Image, ImageDraw

from . import config, drawing

PIVOT_RATIO = 0.55  # 足元からピボットまでの高さ / 身長
SPRITE_RATIO = 1.7  # スプライト一辺 / 身長（360 回転に耐える余裕）

# 右手（画面左側）の肩の位置: kind -> (x/H, y/H) ※足元原点・上は -y
SHOULDERS = {
    "owl": (-0.330, -0.480),
    "raccoon": (-0.300, -0.300),
    "penguin": (-0.340, -0.450),
}
LIMB_LEN = {"owl": 0.32, "raccoon": 0.26, "penguin": 0.32}  # 腕（翼）の長さ / 身長
ANGLE_REST = 8.0    # 下ろしている角度（真下を 0 とする）
ANGLE_UP = 152.0    # 上げきった角度


def _limb_dir(raise_t: float, mirror: bool = False) -> tuple[float, float]:
    """腕の軸方向（画面座標: x 右, y 下）。下=0°, 上げると斜め上へ.

    mirror=False は右手（画面左へ上がる）、True は左手（画面右へ上がる）。
    """
    a = math.radians(ANGLE_REST + (ANGLE_UP - ANGLE_REST) * raise_t)
    sx = 1.0 if mirror else -1.0
    return sx * math.sin(a), math.cos(a)


def hand_position(kind: str, height: float, raise_t: float,
                  sq_x: float = 1.0, sq_y: float = 1.0,
                  mirror: bool = False) -> tuple[float, float]:
    """手の位置（キャラ空間）. 描画とタイムラインで同じ式を使う."""
    sx, sy = SHOULDERS[kind] if not mirror else (-SHOULDERS[kind][0], SHOULDERS[kind][1])
    ux, uy = _limb_dir(raise_t, mirror)
    L = LIMB_LEN[kind] * height
    return sx * height * sq_x + ux * L * sq_x, sy * height * sq_y + uy * L * sq_y


def sprite_size(height: float, scale: int = config.SS) -> int:
    return int(round(height * SPRITE_RATIO * scale))


def apply_shear(img: Image.Image, shear: float, foot_y: float) -> Image.Image:
    """足元(`foot_y`)を支点に、上部を横へせん断する（ペーパーマリオ風リーン）.

    shear > 0 で上部が画面右へ倒れる。足元の行は動かさないのでキャラは地面に
    接地したまま。上下に倒れ込む分だけ左右に余白を足して拡大出力する。
    面積保存（sq_x*sq_y=1）と併用すると「縦に縮むと横に伸びる」変形になる。
    """
    if abs(shear) < 1e-3:
        return img
    w, h = img.size
    top_shift = abs(shear) * abs(foot_y)            # 最上部(y=0)の横移動量
    bot_shift = abs(shear) * abs(h - foot_y)        # 最下部の横移動量
    pad = int(math.ceil(max(top_shift, bot_shift))) + 2
    out_w = w + 2 * pad
    # 出力→入力の Affine: x_in = a*x_out + b*y_out + c（y は不変）
    #   x_new = x_orig + pad + shear*(foot_y - y)  の逆写像
    a, b, c = 1.0, shear, -pad - shear * foot_y
    d, e, f = 0.0, 1.0, 0.0
    return img.transform((out_w, h), Image.AFFINE, (a, b, c, d, e, f),
                         resample=Image.BILINEAR)



def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


# ---------------------------------------------------------------------------
# 共通パーツ
# ---------------------------------------------------------------------------
def _eye(d, cx, cy, r, openness, line, look_dx=0.0, hi_scale: float = 1.0):
    """大きな目。openness が小さいと閉じ目になる.

    hi_scale: 目のハイライト（白い部分）の大きさの倍率。
    """
    if openness < 0.18:
        d.arc(
            [cx - r, cy - r * 0.4, cx + r, cy + r * 0.6],
            start=20,
            end=160,
            fill=line,
            width=max(2, int(r * 0.35)),
        )
        return
    ry = r * (0.35 + 0.65 * openness)
    drawing.blob(d, cx, cy, r, ry, (28, 26, 28, 255))
    drawing.blob(d, cx - r * 0.3 + look_dx, cy - ry * 0.42,
                 r * 0.34 * hi_scale, ry * 0.34 * hi_scale, (252, 252, 252, 235))
    drawing.blob(d, cx + r * 0.34 + look_dx, cy + ry * 0.34,
                 r * 0.16 * hi_scale, ry * 0.16 * hi_scale, (252, 252, 252, 150))


def _blush(d, cx, cy, rx, ry):
    layer = Image.new("RGBA", (int(rx * 4), int(ry * 4)), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    ld.ellipse([0, 0, rx * 4 - 1, ry * 4 - 1], fill=(236, 138, 132, 110))
    return layer


def _foot(d, cx, cy, rx, ry, fill, line, line_w):
    drawing.blob(d, cx, cy, rx, ry, fill, line, line_w)


# ---------------------------------------------------------------------------
# 各キャラクター
# ---------------------------------------------------------------------------
def _draw_owl(d, H, p, pal):
    line = pal["line"]
    lw = H * 0.016
    body, dark, belly, beak = pal["body"], pal["body_dark"], pal["belly"], pal["beak"]
    sq_x, sq_y = p["sq_x"], p["sq_y"]

    # 尾羽
    for ang in (-26, 0, 26):
        a = math.radians(ang - 90)
        x = math.cos(a) * 0.30 * H * sq_x
        y = -0.10 * H * sq_y + abs(math.sin(a)) * 0.02 * H
        drawing.poly(
            d,
            [(x * 0.2, -0.16 * H * sq_y), (x - H * 0.05, y), (x + H * 0.05, y)],
            dark,
            line,
            lw * 0.7,
        )

    # 体（卵型）
    cx, cy = 0.02 * H * sq_x, -0.46 * H * sq_y
    rx, ry = 0.355 * H * sq_x, 0.44 * H * sq_y
    drawing.blob(d, cx, cy, rx, ry, body, line, lw)
    # 腹
    drawing.blob(d, cx, cy + 0.08 * H * sq_y, rx * 0.72, ry * 0.70, belly)

    # 顔まわり（お腹と同じ色の塗りつぶし円・フチなし）
    # 中心は 左目・右目・鼻（くちばし）の三角形の重心。
    # 茶色の体より前、目と鼻の裏のレイヤーに置く。
    e_l = (cx - 0.135 * H * sq_x + p["look"] * 0.035 * H, cy - 0.245 * H * sq_y)
    e_r = (cx + 0.135 * H * sq_x + p["look"] * 0.035 * H, cy - 0.245 * H * sq_y)
    nose = (cx + p["look"] * 0.03 * H, cy - 0.13 * H * sq_y)
    fcx = (e_l[0] + e_r[0] + nose[0]) / 3.0
    fcy = (e_l[1] + e_r[1] + nose[1]) / 3.0
    fr = 0.225 * H
    fr_y = fr * 0.85      # Y 軸を縮めて頭頂部の茶色（体）を増やす
    d.ellipse([fcx - fr * sq_x, fcy - fr_y * sq_y, fcx + fr * sq_x, fcy + fr_y * sq_y],
              fill=belly + (255,))

    # 胸のうろこ
    for row in range(3):
        yy = cy + 0.02 * H * sq_y + row * 0.075 * H * sq_y
        for col in range(-2, 3):
            xx = cx + col * 0.085 * H * sq_x + (0.042 * H * sq_x if row % 2 else 0)
            d.arc([xx - 0.045 * H, yy - 0.045 * H, xx + 0.045 * H, yy + 0.045 * H],
                  start=200, end=340, fill=(206, 182, 150, 200), width=max(2, int(lw * 0.6)))

    # 耳の房
    for sx in (-1, 1):
        bx = cx + sx * 0.26 * H * sq_x
        by = cy - 0.36 * H * sq_y
        drawing.poly(d, [(bx, by - 0.13 * H * sq_y), (bx - sx * 0.05 * H, by + 0.03 * H),
                         (bx + sx * 0.09 * H, by + 0.02 * H)], body, line, lw * 0.8)

    # 目の周りの黒線（元の顔盤の縁を復元。顔の円の上、目の裏）
    for sx in (-1, 1):
        fx = cx + sx * 0.135 * H * sq_x + p["look"] * 0.03 * H
        fy = cy - 0.24 * H * sq_y
        drawing.blob(d, fx, fy, 0.084 * H * sq_x, 0.089 * H * sq_y, belly, line, lw * 0.55)

    # 目（小さめ）
    for sx in (-1, 1):
        ex = cx + sx * 0.135 * H * sq_x + p["look"] * 0.035 * H
        ey = cy - 0.245 * H * sq_y
        _eye(d, ex, ey, 0.048 * H, p["blink"], line, look_dx=p["look"] * 0.008 * H,
             hi_scale=0.5)

    # くちばし
    bx = cx + p["look"] * 0.03 * H
    by = cy - 0.13 * H * sq_y
    drawing.poly(d, [(bx - 0.045 * H, by), (bx + 0.045 * H, by), (bx + 0.012 * H, by + 0.085 * H),
                     (bx - 0.012 * H, by + 0.085 * H)], beak, line, lw * 0.7)

    # 脚
    for sx in (-1, 1):
        fx = cx + sx * 0.115 * H * sq_x
        for k in (-1, 0, 1):
            drawing.blob(d, fx + k * 0.032 * H, -0.022 * H * sq_y, 0.030 * H, 0.036 * H, beak, line, lw * 0.5)



def _draw_raccoon(d, H, p, pal):
    line = pal["line"]
    lw = H * 0.016
    body, dark, belly, mask = pal["body"], pal["body_dark"], pal["belly"], pal["mask"]
    sq_x, sq_y = p["sq_x"], p["sq_y"]
    cx, cy = 0.0, -0.30 * H * sq_y

    # 縞模様しっぽ（背後左から斜めに地面へ垂らす）
    wag = math.sin(p["phase"] * 2.0) * 0.018 * H
    segs = 14
    pts = []
    for i in range(segs):
        t = i / (segs - 1)
        tx = -0.15 * H - t * 0.315 * H
        # 付け根は腰、先端は地面（y=0）に付くように下りる緩い曲線
        ty = -0.17 * H * sq_y + (t ** 0.85) * 0.158 * H * sq_y + wag * (t ** 1.6)
        pts.append((tx, ty))
    for i in range(segs - 1):
        t = i / (segs - 1)
        r = 0.092 * H * (1 - 0.30 * t)
        col = mask if (i // 2) % 2 else body
        drawing.capsule(d, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1],
                        r, col, line, lw * 0.55)
    # 先端が地面に接する影
    tx, ty = pts[-1]
    d.ellipse([tx - r * 1.5, -0.028 * H, tx + r * 1.5, 0.006 * H], fill=(0, 0, 0, 46))

    # 体
    drawing.rounded(d, cx, cy, 0.30 * H * sq_x, 0.30 * H * sq_y, 0.22 * H, body, line, lw)
    drawing.blob(d, cx, cy + 0.06 * H * sq_y, 0.20 * H * sq_x, 0.20 * H * sq_y, belly)

    # 頭
    hx = cx + 0.02 * H * sq_x + p["look"] * 0.02 * H
    hy = -0.70 * H * sq_y
    drawing.blob(d, hx, hy, 0.335 * H * sq_x, 0.30 * H * sq_y, body, line, lw)
    # 耳
    for sx in (-1, 1):
        ex = hx + sx * 0.245 * H * sq_x
        ey = hy - 0.22 * H * sq_y
        drawing.poly(d, [(ex + sx * 0.02 * H, ey - 0.11 * H * sq_y),
                         (ex - sx * 0.09 * H, ey + 0.06 * H),
                         (ex + sx * 0.10 * H, ey + 0.05 * H)], body, line, lw * 0.8)
        drawing.poly(d, [(ex + sx * 0.02 * H, ey - 0.055 * H * sq_y),
                         (ex - sx * 0.05 * H, ey + 0.035 * H),
                         (ex + sx * 0.06 * H, ey + 0.03 * H)], (216, 176, 176, 255))
    # 班帯（マスク）
    for sx in (-1, 1):
        drawing.blob(d, hx + sx * 0.145 * H * sq_x, hy - 0.01 * H * sq_y,
                     0.145 * H * sq_x, 0.115 * H * sq_y, mask)
    # 口元
    drawing.blob(d, hx + p["look"] * 0.02 * H, hy + 0.135 * H * sq_y, 0.115 * H * sq_x, 0.085 * H * sq_y, belly)
    # 目
    for sx in (-1, 1):
        _eye(d, hx + sx * 0.145 * H * sq_x, hy - 0.015 * H * sq_y, 0.062 * H, p["blink"], line,
             look_dx=p["look"] * 0.010 * H)
    # 鼻
    nx = hx + p["look"] * 0.025 * H
    drawing.blob(d, nx, hy + 0.10 * H * sq_y, 0.036 * H, 0.028 * H, (44, 44, 50, 255), line, lw * 0.4)
    d.arc([nx - 0.05 * H, hy + 0.115 * H * sq_y, nx + 0.05 * H, hy + 0.185 * H * sq_y],
          start=20, end=160, fill=line, width=max(2, int(lw * 0.55)))

    # 脚
    for sx in (-1, 1):
        _foot(d, cx + sx * 0.145 * H * sq_x, -0.025 * H * sq_y, 0.105 * H, 0.055 * H, dark, line, lw * 0.6)



def _draw_penguin(d, H, p, pal):
    line = pal["line"]
    lw = H * 0.016
    body, dark, belly, beak = pal["body"], pal["body_dark"], pal["belly"], pal["beak"]
    sq_x, sq_y = p["sq_x"], p["sq_y"]
    cx, cy = 0.0, -0.47 * H * sq_y

    # 体（まんまる）
    drawing.blob(d, cx, cy, 0.40 * H * sq_x, 0.47 * H * sq_y, body, line, lw)
    # 白い腹（頭頂まで白抜きの形にする）
    drawing.blob(d, cx + 0.01 * H * sq_x, cy + 0.075 * H * sq_y, 0.295 * H * sq_x, 0.365 * H * sq_y, belly)
    # 頭の黒い_cap
    d.chord([cx - 0.395 * H * sq_x, cy - 0.52 * H * sq_y, cx + 0.395 * H * sq_x, cy + 0.20 * H * sq_y],
            start=180, end=360, fill=body)
    d.arc([cx - 0.40 * H * sq_x, cy - 0.475 * H * sq_y, cx + 0.40 * H * sq_x, cy + 0.475 * H * sq_y],
          start=150, end=390, fill=line, width=max(2, int(lw)))
    # 羽（flipper）は左右とも _draw_arm が描く

    # 目
    for sx in (-1, 1):
        ex = cx + sx * 0.135 * H * sq_x + p["look"] * 0.03 * H
        _eye(d, ex, cy - 0.155 * H * sq_y, 0.066 * H, p["blink"], line, look_dx=p["look"] * 0.010 * H)
    # くちばし
    bx = cx + p["look"] * 0.035 * H
    by = cy - 0.055 * H * sq_y
    drawing.poly(d, [(bx - 0.075 * H, by), (bx + 0.075 * H, by), (bx, by + 0.085 * H)], beak, line, lw * 0.7)
    # 頬
    for sx in (-1, 1):
        drawing.blob(d, cx + sx * 0.235 * H * sq_x, cy + 0.02 * H * sq_y, 0.055 * H, 0.035 * H,
                     (244, 196, 190, 130))
    # 脚
    for sx in (-1, 1):
        fx = cx + sx * 0.155 * H * sq_x
        drawing.blob(d, fx, -0.022 * H * sq_y, 0.105 * H, 0.05 * H, beak, line, lw * 0.6)



_DRAWERS = {"owl": _draw_owl, "raccoon": _draw_raccoon, "penguin": _draw_penguin}


def _draw_arm(d, kind, H, p, pal, raise_t: float, sq_x: float, sq_y: float,
              mirror: bool = False):
    """腕を描く. mirror=False: 右手（画面左）/ True: 左手（画面右）. 鳥は翼."""
    line = pal["line"]
    lw = H * 0.016
    col = pal.get("body_dark", pal["body"])
    sh_x, sh_y = SHOULDERS[kind] if not mirror else (-SHOULDERS[kind][0], SHOULDERS[kind][1])
    sx = sh_x * H * sq_x
    sy = sh_y * H * sq_y
    ux, uy = _limb_dir(raise_t, mirror)
    L = LIMB_LEN[kind] * H
    hx, hy = hand_position(kind, H, raise_t, sq_x, sq_y, mirror)
    px, py = (uy, -ux) if not mirror else (-uy, ux)   # 軸に垂直（体側が +）

    if kind == "raccoon":
        drawing.capsule(d, sx, sy, hx, hy, 0.050 * H, col, line, lw * 0.7)
        drawing.blob(d, hx, hy, 0.064 * H, 0.064 * H, col, line, lw * 0.7)
    else:
        # 翼: 軸に沿って涙滴形。体側に少し食い込み、外側へふくらむ
        w0 = 0.072 * H

        def P(f: float, o: float) -> tuple[float, float]:
            return (sx + ux * L * f + px * o, sy + uy * L * f + py * o)

        pts = [
            P(0.05, 0.22 * w0),
            P(0.60, 0.18 * w0),
            P(1.00, 0.0),
            P(0.58, -0.62 * w0),
            P(0.02, -0.80 * w0),
        ]
        drawing.poly(d, pts, col, line, lw * 0.7)
    p["_hand"] = (hx, hy)


def build_sprite(kind: str, height: float, params: dict, palette: dict) -> Image.Image:
    """回転用スプライト（SS 倍）を返す。中心がピボット."""
    size = sprite_size(height)
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    c = size / 2.0
    H = height * config.SS
    pivot_y = height * PIVOT_RATIO * config.SS

    p = dict(params)
    p.setdefault("sq_x", 1.0)
    p.setdefault("sq_y", 1.0)
    p.setdefault("blink", 1.0)
    p.setdefault("look", 0.35)
    p.setdefault("phase", 0.0)

    # スプライト上の「足元」位置（キャラ空間の原点）
    _draw_shifted(d, kind, H, p, palette, c, c + pivot_y)

    return layer


def _draw_shifted(d, kind, H, p, pal, ox, oy):
    """キャラ空間（足元原点・上は -y）→ スプライト空間へ平行移動して描画."""
    shifted = _OffsetDraw(d, ox, oy)
    _DRAWERS[kind](shifted, H, p, pal)
    # 右手（プラカードを持つ側）→ 左手（バイバイする側）の順で描く
    _draw_arm(shifted, kind, H, p, pal, p.get("arm_raise", 0.0), p["sq_x"], p["sq_y"])
    _draw_arm(shifted, kind, H, p, pal, p.get("left_raise", 0.0), p["sq_x"], p["sq_y"],
              mirror=True)


class _OffsetDraw:
    """ImageDraw の薄いラッパ。渡された座標を (ox, oy) だけ平行移動する."""

    def __init__(self, target: ImageDraw.ImageDraw, ox: float, oy: float):
        self._t = target
        self._ox = ox
        self._oy = oy

    # --- ImageDraw 原生描画（座標を平行移動して転送）-----------------------
    # 注: drawing.blob / rounded / capsule / poly はこのオブジェクトを渡すと
    #     内部の ellipse・line・polygon 経由でここでシフトされる。
    def ellipse(self, box, **kw):
        self._t.ellipse(_box(box, self._ox, self._oy), **kw)

    def polygon(self, points, **kw):
        self._t.polygon([(x + self._ox, y + self._oy) for x, y in points], **kw)

    def arc(self, box, **kw):
        self._t.arc(_box(box, self._ox, self._oy), **kw)

    def chord(self, box, **kw):
        self._t.chord(_box(box, self._ox, self._oy), **kw)

    def line(self, xy, **kw):
        pts = list(xy)
        if len(pts) == 4 and all(isinstance(v, (int, float)) for v in pts):
            pts = [(pts[0], pts[1]), (pts[2], pts[3])]
        self._t.line([(x + self._ox, y + self._oy) for x, y in pts], **kw)

    def rounded_rectangle(self, box, **kw):
        self._t.rounded_rectangle(_box(box, self._ox, self._oy), **kw)


def _box(box, ox, oy):
    return [box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy]
