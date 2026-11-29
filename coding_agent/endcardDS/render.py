# -*- coding: utf-8 -*-
"""YouTube エンドカード用 森の動物アニメーション"""
import math, os, sys, random, time
from PIL import Image, ImageDraw, ImageFont, ImageChops
import numpy as np
import imageio.v2 as imageio

W, H = 1920, 1080
SS = 2
FPS = 30
DUR = 9.6
N = int(round(DUR * FPS))
OUT_MP4 = os.path.join("out", "endcard.mp4")

OUTLINE = (46, 41, 35, 255)
WOOD = (150, 104, 60, 255)
WOOD_DARK = (60, 45, 30, 255)

T_ROLL0, T_ROLL = 0.8, 2.2
T_ARM0, T_ARM1 = 3.0, 3.6
T_PLACARD0, T_POP = 3.6, 0.35
T_LEFT0, T_LEFT1 = 3.6, 4.0
T_WAVE0 = 4.0
WAVE_HZ = 2.0


def clamp(v, a, b):
    return max(a, min(b, v))


def lerp(a, b, p):
    return a + (b - a) * p


def lerp_pt(a, b, p):
    return (lerp(a[0], b[0], p), lerp(a[1], b[1], p))


def ease_in_out(p):
    p = clamp(p, 0.0, 1.0)
    return p * p * (3.0 - 2.0 * p)


def ease_out_back(p):
    p = clamp(p, 0.0, 1.0)
    c1 = 1.70158
    c3 = c1 + 1.0
    q = p - 1.0
    return 1.0 + c3 * q * q * q + c1 * q * q


def find_font():
    for p in (r"C:\Windows\Fonts\YuGothB.ttc",
              r"C:\Windows\Fonts\meiryob.ttc",
              r"C:\Windows\Fonts\msgothic.ttc"):
        if os.path.exists(p):
            return p
    return None


FONT_PATH = find_font()

CHARS = [
    dict(name="owl", text="歯みがけよ。", ox=370, oy=945, h=388, dx=80, dy=20,
         color=(176, 122, 80, 255), arm_w=0.075, L=0.42,
         shL=(0.27, -0.58), shR=(-0.27, -0.58),
         downL=(0.37, -0.22), downR=(-0.37, -0.22),
         upR=(-0.50, -0.96)),
    dict(name="raccoon", text="風呂入れよ。", ox=960, oy=945, h=488, dx=80, dy=20,
         color=(154, 158, 166, 255), arm_w=0.080, L=0.44,
         shL=(0.215, -0.545), shR=(-0.215, -0.545),
         downL=(0.36, -0.22), downR=(-0.36, -0.22),
         upR=(-0.55, -0.94)),
    dict(name="penguin", text="チャンネル登録", ox=1530, oy=945, h=488, dx=70, dy=20,
         color=(47, 53, 62, 255), arm_w=0.085, L=0.44,
         shL=(0.26, -0.58), shR=(-0.26, -0.58),
         downL=(0.38, -0.22), downR=(-0.38, -0.22),
         upR=(-0.55, -0.94)),
]

# ---------------- background ----------------

def build_background():
    w, h = W * SS, H * SS
    gt = int(800 * SS)
    arr = np.zeros((h, w, 3), np.uint8)

    # 晴れた日の夕景: 最上部は濃い青、地平線は赤
    stops = [0.00, 0.16, 0.34, 0.50, 0.64, 0.78, 0.90, 1.00]
    cols = [(22, 36, 78), (38, 52, 108), (78, 80, 140), (142, 108, 158),
            (206, 120, 130), (240, 110, 92), (246, 92, 74), (226, 64, 56)]
    u = np.linspace(0, 1, gt)
    for ch in range(3):
        arr[:gt, :, ch] = np.interp(u, stops, [c[ch] for c in cols]).astype(np.uint8)[:, None]

    g0 = np.array([170, 152, 94])
    g1 = np.array([76, 86, 46])
    f2 = np.linspace(0, 1, h - gt)[:, None, None]
    arr[gt:] = np.clip(g0[None, None, :] * (1 - f2) + g1[None, None, :] * f2, 0, 255).astype(np.uint8)

    img = Image.fromarray(arr).convert("RGBA")
    d = ImageDraw.Draw(img, "RGBA")
    rng = random.Random(7)

    # 西日の太陽（滑らかな光暈）
    n = 30
    for i in range(n):
        f = i / (n - 1)
        rr = 230 - 135 * f
        col = (int(lerp(242, 255, f)), int(lerp(158, 246, f)),
               int(lerp(96, 214, f)), 255)
        d.ellipse([(300 - rr) * SS, (175 - rr) * SS, (300 + rr) * SS, (175 + rr) * SS],
                  fill=col)
    d.ellipse([(300 - 78) * SS, (175 - 78) * SS, (300 + 78) * SS, (175 + 78) * SS],
              fill=(255, 250, 232, 255))

    # 夕日に染まった雲
    for cx, cy, rx, ry, col in [
        (520, 150, 180, 46, (250, 214, 196, 255)),
        (760, 185, 140, 36, (248, 202, 188, 255)),
        (1360, 130, 200, 50, (250, 218, 200, 255)),
    ]:
        d.ellipse([(cx - rx) * SS, (cy - ry) * SS, (cx + rx) * SS, (cy + ry) * SS],
                  fill=col)
        d.ellipse([(cx - rx * 0.9) * SS, (cy + ry * 0.10) * SS,
                   (cx + rx * 0.9) * SS, (cy + ry * 1.05) * SS],
                  fill=(238, 176, 168, 255))

    # 遠くの鳥
    for bx, by, bs in [(1210, 250, 16), (1275, 225, 12), (1330, 262, 14)]:
        d.line([(bx - bs) * SS, by * SS, bx * SS, (by - bs * 0.55) * SS, (bx + bs) * SS, by * SS],
               fill=(72, 58, 68, 255), width=int(2.5 * SS), joint="curve")

    for cx, cy, rx, ry, col in [
        (300, 760, 520, 120, (176, 138, 134, 255)),
        (900, 750, 620, 110, (160, 126, 126, 255)),
        (1550, 765, 560, 130, (188, 150, 140, 255)),
        (1900, 760, 420, 120, (168, 134, 132, 255)),
    ]:
        d.ellipse([(cx - rx) * SS, (cy - ry) * SS, (cx + rx) * SS, cy * SS + 40 * SS],
                  fill=col)

    for i in range(46):
        x = rng.uniform(0, W)
        r = rng.uniform(26, 64)
        y = 800 - rng.uniform(10, 75)
        col = rng.choice([(100, 104, 92, 255), (86, 92, 82, 255), (116, 116, 98, 255)])
        for k in range(3):
            ex = (x + (k - 1) * r * 0.75) * SS
            ey = (y - abs(k - 1) * r * 0.18) * SS
            rr = r * SS
            d.ellipse([ex - rr, ey - rr, ex + rr, ey + rr], fill=col)
        d.rectangle([(x - 3) * SS, y * SS, (x + 3) * SS, 820 * SS], fill=(70, 55, 50, 255))

    for i in range(520):
        x = rng.uniform(0, W) * SS
        y = rng.uniform(805, 940) * SS
        s = rng.uniform(3.5, 8.5) * SS
        col = rng.choice([(88, 104, 56, 255), (100, 116, 64, 255), (78, 94, 50, 255)])
        d.line([x, y, x - s * 0.5, y - s], fill=col, width=int(1.2 * SS))
        d.line([x, y, x + s * 0.4, y - s * 0.9], fill=col, width=int(1.2 * SS))

    return img


def make_stars():
    rng = random.Random(2026)
    clouds = [(520, 150, 180, 46), (760, 185, 140, 36), (1360, 130, 200, 50)]
    stars = []
    tries = 0
    while len(stars) < 60 and tries < 3000:
        tries += 1
        x = rng.uniform(20, W - 20)
        y = rng.uniform(18, 380)
        if (x - 300) ** 2 + (y - 175) ** 2 < 330 ** 2:
            continue
        if any(((x - cx) / (rx + 70)) ** 2 + ((y - cy) / (ry + 45)) ** 2 < 1
               for cx, cy, rx, ry in clouds):
            continue
        r = rng.uniform(0.9, 2.9)
        stars.append(dict(x=x, y=y, r=r, phase=rng.uniform(0, 2 * math.pi),
                          speed=rng.uniform(0.5, 1.3), big=(r > 2.3)))
    return stars


# ---------------- foreground bushes ----------------

def draw_bush(d, cx, cy, r, seed=0):
    ow = int(6 * SS)
    col = (98, 130, 58, 255)
    hi = (132, 162, 76, 255)
    sh = (74, 100, 42, 255)
    out = (40, 44, 28, 255)
    # 丸い草むらのシルエット（いくつかのローブを重ねる）
    parts = [(-0.52, 0.30, 0.55), (0.50, 0.28, 0.54),
             (-0.20, 0.10, 0.72), (0.18, 0.08, 0.74), (0.0, 0.30, 0.92)]

    for dx, dy, rr in parts:
        ex = cx + dx * r
        ey = cy + dy * r
        rad = rr * r + ow
        d.ellipse([ex - rad, ey - rad, ex + rad, ey + rad], fill=out)
    for dx, dy, rr in parts:
        ex = cx + dx * r
        ey = cy + dy * r
        rad = rr * r
        d.ellipse([ex - rad, ey - rad, ex + rad, ey + rad], fill=col)

    # 上面の明るいセル
    d.ellipse([cx - 0.42 * r, cy - 0.62 * r, cx + 0.10 * r, cy - 0.28 * r], fill=hi)
    d.ellipse([cx + 0.18 * r, cy - 0.50 * r, cx + 0.48 * r, cy - 0.26 * r], fill=hi)

    # 草の葉先（細い線）
    rng = random.Random(seed + 11)
    for k in range(14):
        bx = cx + (k - 6.5) * 0.12 * r + rng.uniform(-0.02, 0.02) * r
        by = cy - r * 0.90 + rng.uniform(-0.01, 0.04) * r
        hgt = r * rng.uniform(0.04, 0.10)
        d.line([bx, by, bx + rng.uniform(-0.03, 0.03) * r, by - hgt],
               fill=sh, width=int(2.2 * SS))


BUSHES = [
    (80, 1240, 340), (470, 1215, 355), (950, 1250, 330),
    (1400, 1215, 355), (1850, 1240, 330),
]


def build_bush_sprites():
    sprites = []
    for i, (cx, cy, r) in enumerate(BUSHES):
        x0 = cx - 1.35 * r
        x1 = cx + 1.35 * r
        y0 = cy - r - 45
        y1 = H + 140
        w = int((x1 - x0) * SS)
        h = int((y1 - y0) * SS)
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img, "RGBA")
        draw_bush(d, (cx - x0) * SS, (cy - y0) * SS, r * SS, seed=i)
        sprites.append(dict(img=img, x0=x0, y0=y0, w=w, h=h,
                            pivot=(w / 2, (H - y0) * SS),
                            phase=i * 1.31, amp=r * 0.034, ang=2.2))
    return sprites


# ---------------- character bodies ----------------

def draw_owl_body(d, ox, oy, h, facing=1, sy=1.0):
    def E(fx, fy, rx, ry):
        return [ox + (fx - rx) * h, oy + (fy - ry) * h * sy,
                ox + (fx + rx) * h, oy + (fy + ry) * h * sy]
    def P(fx, fy):
        return (ox + fx * h, oy + fy * h * sy)
    ow = max(3, int(0.018 * h))

    for s in (-1, 1):
        d.ellipse(E(s * 0.11, -0.025, 0.085, 0.035), fill=(224, 158, 74, 255),
                  outline=OUTLINE, width=ow)
    d.ellipse(E(0, -0.47, 0.36, 0.47), fill=(176, 122, 80, 255),
              outline=OUTLINE, width=ow)
    d.ellipse(E(0, -0.40, 0.215, 0.325), fill=(243, 229, 203, 255),
              outline=OUTLINE, width=ow)
    for s in (-1, 1):
        pts = [P(s * 0.14, -0.83), P(s * 0.22, -0.95), P(s * 0.27, -0.80)]
        d.polygon(pts, fill=(176, 122, 80, 255))
        d.line(pts + [pts[0]], fill=OUTLINE, width=ow)
    d.ellipse(E(0, -0.63, 0.225, 0.155), fill=(215, 178, 138, 255),
              outline=OUTLINE, width=ow)
    for s in (-1, 1):
        d.ellipse(E(s * 0.105, -0.655, 0.092, 0.088), fill=(255, 252, 240, 255),
                  outline=OUTLINE, width=ow)
        px = s * 0.105 + 0.030 * facing
        d.ellipse(E(px, -0.655, 0.043, 0.040), fill=(40, 34, 28, 255))
        d.ellipse(E(px - 0.012, -0.668, 0.012, 0.011), fill=(255, 255, 255, 255))
    pts = [P(0, -0.555), P(0.045, -0.525), P(0, -0.505), P(-0.045, -0.525)]
    d.polygon(pts, fill=(236, 168, 70, 255))
    d.line(pts + [pts[0]], fill=OUTLINE, width=ow)


def draw_raccoon_body(d, ox, oy, h, facing=1, sy=1.0):
    def E(fx, fy, rx, ry):
        return [ox + (fx - rx) * h, oy + (fy - ry) * h * sy,
                ox + (fx + rx) * h, oy + (fy + ry) * h * sy]
    def P(fx, fy):
        return (ox + fx * h, oy + fy * h * sy)
    ow = max(3, int(0.017 * h))

    # しっぽは腰から画面右へ出て、地面へ垂れる
    p0, p1, p2 = (0.20, -0.30), (0.64, -0.22), (0.58, 0.01)
    pts = []
    for i in range(15):
        u = i / 14.0
        x = (1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * p1[0] + u * u * p2[0]
        y = (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * p1[1] + u * u * p2[1]
        pts.append((ox + x * h, oy + y * h))
    tw = 0.17 * h
    d.line(pts, fill=OUTLINE, width=int(tw + 2 * ow), joint="curve")
    d.line(pts, fill=(139, 143, 150, 255), width=int(tw), joint="curve")
    for idx in (4, 7, 10):
        x, y = pts[idx]
        a = pts[min(idx + 1, 14)]
        b = pts[max(idx - 1, 0)]
        dx, dy = a[0] - b[0], a[1] - b[1]
        ln = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / ln, dx / ln
        L = tw * 0.55
        d.line([x - nx * L, y - ny * L, x + nx * L, y + ny * L],
               fill=(77, 80, 88, 255), width=int(tw * 0.34))

    for s in (-1, 1):
        d.ellipse(E(s * 0.11, -0.02, 0.075, 0.034), fill=(104, 104, 112, 255),
                  outline=OUTLINE, width=ow)
    # 丸々と太い胴体（腕の付け根が内側に入る）
    d.ellipse(E(0, -0.32, 0.305, 0.335), fill=(154, 158, 166, 255),
              outline=OUTLINE, width=ow)
    d.ellipse(E(0, -0.28, 0.185, 0.235), fill=(234, 226, 206, 255),
              outline=OUTLINE, width=ow)
    for s in (-1, 1):
        d.ellipse(E(s * 0.185, -0.915, 0.075, 0.075), fill=(77, 82, 92, 255),
                  outline=OUTLINE, width=ow)
        d.ellipse(E(s * 0.185, -0.915, 0.042, 0.042), fill=(126, 126, 136, 255))
    d.ellipse(E(0, -0.74, 0.235, 0.235), fill=(154, 158, 166, 255),
              outline=OUTLINE, width=ow)
    d.ellipse(E(0, -0.765, 0.200, 0.085), fill=(62, 62, 70, 255))
    d.ellipse(E(0, -0.695, 0.100, 0.062), fill=(240, 232, 214, 255),
              outline=OUTLINE, width=ow)
    d.ellipse(E(0, -0.685, 0.030, 0.020), fill=(30, 28, 26, 255))
    for s in (-1, 1):
        d.ellipse(E(s * 0.075, -0.775, 0.052, 0.050), fill=(255, 252, 240, 255),
                  outline=OUTLINE, width=ow)
        d.ellipse(E(s * 0.075 + 0.020 * facing, -0.775, 0.026, 0.026),
                  fill=(34, 30, 26, 255))
        d.ellipse(E(s * 0.075 + 0.020 * facing - 0.008, -0.782, 0.008, 0.008),
                  fill=(255, 255, 255, 255))
        d.ellipse(E(s * 0.145, -0.705, 0.032, 0.026), fill=(240, 168, 150, 255))



def draw_penguin_body(d, ox, oy, h, facing=1, sy=1.0):
    def E(fx, fy, rx, ry):
        return [ox + (fx - rx) * h, oy + (fy - ry) * h * sy,
                ox + (fx + rx) * h, oy + (fy + ry) * h * sy]
    def P(fx, fy):
        return (ox + fx * h, oy + fy * h * sy)
    ow = max(3, int(0.017 * h))

    for s in (-1, 1):
        d.ellipse(E(s * 0.10, -0.02, 0.075, 0.032), fill=(232, 154, 62, 255),
                  outline=OUTLINE, width=ow)
    d.ellipse(E(0, -0.47, 0.31, 0.47), fill=(47, 53, 62, 255),
              outline=OUTLINE, width=ow)
    d.ellipse(E(0, -0.40, 0.215, 0.34), fill=(250, 247, 236, 255),
              outline=OUTLINE, width=ow)
    d.ellipse(E(0, -0.70, 0.175, 0.145), fill=(250, 247, 236, 255),
              outline=OUTLINE, width=ow)
    for s in (-1, 1):
        d.ellipse(E(s * 0.068, -0.720, 0.030, 0.034), fill=(30, 28, 26, 255))
        d.ellipse(E(s * 0.068 - 0.010, -0.732, 0.010, 0.010),
                  fill=(255, 255, 255, 255))
        d.ellipse(E(s * 0.120, -0.665, 0.035, 0.026), fill=(240, 166, 150, 255))
    pts = [P(0, -0.665), P(0.062, -0.625), P(0, -0.598), P(-0.062, -0.625)]
    d.polygon(pts, fill=(236, 168, 70, 255))
    d.line(pts + [pts[0]], fill=OUTLINE, width=ow)


def draw_body(d, name, ox, oy, h, facing=1, sy=1.0):
    if name == "owl":
        draw_owl_body(d, ox, oy, h, facing, sy)
    elif name == "raccoon":
        draw_raccoon_body(d, ox, oy, h, facing, sy)
    else:
        draw_penguin_body(d, ox, oy, h, facing, sy)


def draw_limb(d, ox, oy, h, s_frac, hand_frac, w_frac, color, bend=0.0):
    sx = ox + s_frac[0] * h
    sy = oy + s_frac[1] * h
    hx = ox + hand_frac[0] * h
    hy = oy + hand_frac[1] * h
    w = max(4, int(w_frac * h))
    ow = max(3, int(0.017 * h))
    if abs(bend) > 0.001:
        ex = (sx + hx) * 0.5 + bend * h
        ey = (sy + hy) * 0.5
        pts = [(sx, sy), (ex, ey), (hx, hy)]
    else:
        pts = [(sx, sy), (hx, hy)]
    d.line(pts, fill=OUTLINE, width=int(w + 2 * ow), joint="curve")
    d.line(pts, fill=color, width=int(w), joint="curve")
    r = w * 0.62
    d.ellipse([hx - r, hy - r, hx + r, hy + r], fill=color,
              outline=OUTLINE, width=ow)
    return (hx, hy)


def make_roll_sprite(ch):
    h = ch["h"] * SS
    S = int(h * 2.4)
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img, "RGBA")
    ox, oy = S / 2, S / 2 + 0.5 * h
    draw_body(d, ch["name"], ox, oy, h, facing=1)
    col = ch["color"]
    draw_limb(d, ox, oy, h, ch["shL"], ch["downL"], ch["arm_w"], col)
    draw_limb(d, ox, oy, h, ch["shR"], ch["downR"], ch["arm_w"], col)
    return img


_PLACARDS = {}


def get_placard(text):
    if text in _PLACARDS:
        return _PLACARDS[text]
    fs = int(69 * SS)
    font = ImageFont.truetype(FONT_PATH, fs, index=0)
    bb = font.getbbox(text)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    padx, pady = int(42 * SS), int(36 * SS)
    bw, bh = tw + padx * 2, th + pady * 2
    stick, sw, m = int(114 * SS), int(18 * SS), int(39 * SS)
    iw, ih = bw + 2 * m, bh + stick + 2 * m
    img = Image.new("RGBA", (iw, ih), (0, 0, 0, 0))
    d = ImageDraw.Draw(img, "RGBA")
    bx, by = m, m
    sx = bx + bw // 2
    d.line([sx, by + bh - 8, sx, by + bh + stick], fill=WOOD_DARK,
           width=sw + int(6 * SS))
    d.line([sx, by + bh - 8, sx, by + bh + stick], fill=WOOD, width=sw)
    d.rounded_rectangle([bx, by, bx + bw, by + bh], radius=int(21 * SS),
                        fill=(255, 252, 239, 255), outline=(58, 50, 42, 255),
                        width=int(6 * SS))
    d.rounded_rectangle([bx + int(8 * SS), by + int(8 * SS),
                         bx + bw - int(8 * SS), by + bh - int(8 * SS)],
                        radius=int(15 * SS), outline=(214, 194, 156, 255),
                        width=int(3 * SS))
    d.text((bx + padx - bb[0], by + pady - bb[1]), text, font=font,
           fill=(48, 42, 36, 255))
    anchor = (sx, by + bh + stick)
    _PLACARDS[text] = (img, anchor)
    return _PLACARDS[text]


def wave_hand_frac(ch, t):
    th = math.radians(-55.0 + 26.0 * math.sin(2.0 * math.pi * WAVE_HZ * (t - T_WAVE0)))
    return (ch["shL"][0] + ch["L"] * math.cos(th),
            ch["shL"][1] + ch["L"] * math.sin(th))


def draw_upright(d, ch, ox, oy, h, t, facing, sy=1.0):
    draw_body(d, ch["name"], ox, oy, h, facing=facing, sy=sy)
    col = ch["color"]
    if t < T_ARM0:
        rh = ch["downR"]
    elif t < T_ARM1:
        p = ease_in_out((t - T_ARM0) / (T_ARM1 - T_ARM0))
        rh = lerp_pt(ch["downR"], ch["upR"], p)
    else:
        rh = ch["upR"]
    base = wave_hand_frac(ch, T_WAVE0)
    if t < T_LEFT0:
        lh = ch["downL"]
    elif t < T_LEFT1:
        p = ease_in_out((t - T_LEFT0) / (T_LEFT1 - T_LEFT0))
        lh = lerp_pt(ch["downL"], base, p)
    else:
        lh = wave_hand_frac(ch, t)
    draw_limb(d, ox, oy, h, ch["shL"], lh, ch["arm_w"], col, bend=0.055)
    draw_limb(d, ox, oy, h, ch["shR"], rh, ch["arm_w"], col, bend=-0.055)
    return (ox + rh[0] * h, oy + rh[1] * h)


def build_vignette():
    yy, xx = np.mgrid[0:H, 0:W]
    cx, cy = W * 0.5, H * 0.55
    dist = np.sqrt(((xx - cx) / (W * 0.62)) ** 2 + ((yy - cy) / (H * 0.62)) ** 2)
    v = np.clip(1.0 - 0.26 * np.clip(dist - 0.55, 0.0, 1.0) / 0.45, 0.0, 1.0)
    arr = (v * 255).astype(np.uint8)
    return Image.fromarray(np.dstack([arr, arr, arr]))


def render_time(t, state):
    img = state["bg"].copy()
    d = ImageDraw.Draw(img, "RGBA")
    hands = {}

    # またたく星
    for st in state["stars"]:
        tw = 0.5 + 0.5 * math.sin(2 * math.pi * st["speed"] * t + st["phase"])
        b = 0.30 + 0.70 * tw * tw
        col = (int(lerp(95, 255, b)), int(lerp(110, 252, b)),
               int(lerp(155, 238, b)), 255)
        x, y, r = st["x"] * SS, st["y"] * SS, st["r"] * SS
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)
        if st["big"]:
            wdt = max(1, int(1.2 * SS))
            d.line([x - r * 3.2, y, x + r * 3.2, y], fill=col, width=wdt)
            d.line([x, y - r * 3.2, x, y + r * 3.2], fill=col, width=wdt)

    for ci, ch in enumerate(CHARS):
        ox, oy, h = ch["ox"], ch["oy"], ch["h"]
        p_lin = (t - T_ROLL0) / T_ROLL
        p = clamp(p_lin, 0.0, 1.0)
        pe = ease_in_out(p)
        rolling = (T_ROLL0 <= t < T_ROLL0 + T_ROLL)

        if rolling:
            cx = (ox + ch["dx"] * pe) * SS
            cy = (oy + ch["dy"] * pe) * SS
            d.ellipse([cx - 0.30 * h * SS, cy - 0.06 * h * SS,
                       cx + 0.30 * h * SS, cy + 0.05 * h * SS],
                      fill=(92, 112, 58, 255))
            spr = state["roll"][ch["name"]]
            ang = -360.0 * pe
            rot = spr.rotate(ang, resample=Image.BICUBIC, expand=True)
            lift = 25.0 * SS * math.sin(math.pi * pe)
            px = cx
            py = (oy - 0.5 * h) * SS + ch["dy"] * pe * SS - lift
            img.alpha_composite(rot, (int(px - rot.width / 2),
                                      int(py - rot.height / 2)))
        else:
            if t < T_ROLL0:
                x, y, face = ox, oy, 1
            else:
                x, y, face = ox + ch["dx"], oy + ch["dy"], 0
            cx = x * SS
            cy = y * SS
            d.ellipse([cx - 0.26 * h * SS, cy - 0.05 * h * SS,
                       cx + 0.26 * h * SS, cy + 0.04 * h * SS],
                      fill=(92, 112, 58, 255))
            # 定常状態の呼吸（体のY方向を数％伸縮）
            sy = 1.0 + 0.018 * math.sin(2 * math.pi * 0.27 * t + ci * 1.1)
            handR = draw_upright(d, ch, cx, cy, h * SS, t, facing=face, sy=sy)
            hands[ch["name"]] = handR

    # 手前の草むらを左右に揺らす
    for b in state["bushes"]:
        sway = math.sin(2 * math.pi * 0.32 * t + b["phase"])
        rot = b["img"].rotate(-b["ang"] * sway, resample=Image.BILINEAR,
                              center=b["pivot"])
        img.alpha_composite(rot, (int(b["x0"] * SS + b["amp"] * sway * SS),
                                  int(b["y0"] * SS)))

    for ch in CHARS:
        if t < T_PLACARD0 or ch["name"] not in hands:
            continue
        p = (t - T_PLACARD0) / T_POP
        s = ease_out_back(clamp(p, 0.0, 1.0))
        if s <= 0.02:
            continue
        board, anchor = get_placard(ch["text"])
        ax, ay = anchor
        if abs(s - 1.0) > 0.01:
            im = board.resize((max(1, int(board.width * s)),
                               max(1, int(board.height * s))), Image.LANCZOS)
        else:
            im = board
        hx, hy = hands[ch["name"]]
        img.alpha_composite(im, (int(hx - ax * s), int(hy - ay * s)))

    im = img.convert("RGB").resize((W, H), Image.LANCZOS)
    im = Image.blend(im, Image.new("RGB", (W, H), (255, 240, 214)), 0.045)
    im = ImageChops.multiply(im, state["vig"])
    return im


def main():
    os.makedirs("out", exist_ok=True)
    if FONT_PATH is None:
        raise SystemExit("日本語フォントが見つかりません")
    print("font:", FONT_PATH)
    t0 = time.time()
    state = {
        "bg": build_background(),
        "bushes": build_bush_sprites(),
        "stars": make_stars(),
        "roll": {c["name"]: make_roll_sprite(c) for c in CHARS},
        "vig": build_vignette(),
    }
    for c in CHARS:
        get_placard(c["text"])
    print("assets ready", round(time.time() - t0, 2), "s")

    if len(sys.argv) >= 3 and sys.argv[1] == "--still":
        t = float(sys.argv[2])
        im = render_time(t, state)
        path = os.path.join("out", f"still_{t:.2f}.png")
        im.save(path)
        print("saved", path)
        return

    writer = imageio.get_writer(OUT_MP4, fps=FPS, codec="libx264", quality=8,
                                pixelformat="yuv420p", macro_block_size=2)
    try:
        for i in range(N):
            tm = i / FPS
            writer.append_data(np.asarray(render_time(tm, state)))
            if i % 30 == 0:
                print(f"frame {i}/{N}  t={tm:.2f}  {time.time()-t0:.1f}s")
    finally:
        writer.close()
    print("done:", OUT_MP4, f"{time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()