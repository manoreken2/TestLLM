"""プラカード（木製看板 + 日本語テキスト）."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from . import config, drawing


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in [config.PLACARD_FONT] + config.PLACARD_FALLBACK_FONTS:
        try:
            return ImageFont.truetype(path, size=size, index=0)
        except OSError:
            continue
    return ImageFont.load_default()


def _fit(text: str, max_w: int, max_h: int) -> ImageFont.FreeTypeFont:
    size = config.PLACARD_FONT_SIZE_MAX
    while size > 18:
        font = _load_font(size)
        box = font.getbbox(text)
        w = box[2] - box[0]
        h = box[3] - box[1]
        if w <= max_w and h <= max_h:
            return font
        size -= 3
    return _load_font(18)


def build(text: str, post_h: float | None = None) -> Image.Image:
    """SS 倍のプラカード画像を返す。持ち手（支柱下端）が下中心.

    post_h: 支柱の長さ。長いほど板が高く掲がる（キャラ間で高さをずらす）。
    """
    ss = config.SS
    w, h = config.PLACARD_W, config.PLACARD_H
    post_h = int(round(config.PLACARD_POST_H if post_h is None else post_h))
    pad = int(config.PLACARD_PAD)
    total_w = w + 2 * pad
    total_h = h + post_h + pad

    layer = Image.new("RGBA", (total_w * ss, total_h * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    lw = 7 * ss
    cx = total_w * ss / 2

    # 支柱
    pw = 20 * ss
    top = pad * ss
    bottom = total_h * ss - 4 * ss
    drawing.capsule(d, cx, top, cx, bottom, pw, config.PLACARD_BOARD_DARK,
                    config.PLACARD_EDGE, 3 * ss)

    # 板
    box = [pad * ss, top, (pad + w) * ss, top + h * ss]
    d.rounded_rectangle([b - lw for b in box[:2]] + [b + lw for b in box[2:]],
                        radius=24 * ss, fill=config.PLACARD_EDGE)
    d.rounded_rectangle(box, radius=20 * ss, fill=config.PLACARD_BOARD)

    # 木目
    for i in range(4):
        yy = top + (i + 1) * h * ss / 5
        d.line([box[0] + 18 * ss, yy, box[2] - 18 * ss, yy + (8 - i * 4) * ss],
               fill=config.PLACARD_BOARD_DARK + (120,), width=3 * ss)
    # 縁の内側ハイライト
    d.rounded_rectangle([box[0] + 8 * ss, box[1] + 8 * ss, box[2] - 8 * ss, box[3] - 8 * ss],
                        radius=14 * ss, outline=(255, 246, 224, 130), width=4 * ss)
    # 釘
    for sx in (0, 1):
        for sy in (0, 1):
            nx = box[0] + (26 + sx * (w - 52)) * ss
            ny = box[1] + (26 + sy * (h - 52)) * ss
            drawing.blob(d, nx, ny, 7 * ss, 7 * ss, (126, 108, 88, 255))

    # テキスト
    font = _fit(text, int((w - 34) * ss), int((h - 40) * ss))
    tb = d.textbbox((0, 0), text, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    tx = (total_w * ss - tw) / 2 - tb[0]
    ty = top + (h * ss - th) / 2 - tb[1]
    # 縁取り
    for dx in range(-3 * ss, 3 * ss + 1, ss):
        for dy in range(-3 * ss, 3 * ss + 1, ss):
            if dx or dy:
                d.text((tx + dx, ty + dy), text, font=font, fill=(252, 246, 228, 220))
    d.text((tx, ty), text, font=font, fill=config.PLACARD_TEXT_COLOR)

    return layer


def pivot_offset(img: Image.Image) -> tuple[float, float]:
    """画像内で「持ち手（下中心）」が画像左上から見た位置（1x ピクセル）."""
    return img.width / 2 / config.SS, (img.height - 6) / config.SS
