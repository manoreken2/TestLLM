"""Pillow 用の描画ヘルパー（輪郭付き図形・ぼかしレイヤー・アルファ合成）."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFilter

from . import config


def new_layer(scale: int = config.SS) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    """フレームサイズの透明レイヤーを作る（SS 倍解像度）."""
    img = Image.new("RGBA", (config.WIDTH * scale, config.HEIGHT * scale), (0, 0, 0, 0))
    return img, ImageDraw.Draw(img)


def downscale(img: Image.Image, scale: int = config.SS) -> Image.Image:
    """SS 倍レイヤーを通常解像度へ落とす."""
    return img.resize((config.WIDTH, config.HEIGHT), Image.LANCZOS)


def blob(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    fill,
    line=None,
    line_w: float = 0.0,
) -> None:
    """輪郭付きの楕円."""
    if line and line_w > 0:
        draw.ellipse(
            [cx - rx - line_w, cy - ry - line_w, cx + rx + line_w, cy + ry + line_w],
            fill=line,
        )
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=fill)


def rounded(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    radius: float,
    fill,
    line=None,
    line_w: float = 0.0,
) -> None:
    """輪郭付きの角丸長方形（中心基準）."""
    box = [cx - rx, cy - ry, cx + rx, cy + ry]
    if line and line_w > 0:
        draw.rounded_rectangle(
            [box[0] - line_w, box[1] - line_w, box[2] + line_w, box[3] + line_w],
            radius=radius + line_w,
            fill=line,
        )
    draw.rounded_rectangle(box, radius=radius, fill=fill)


def poly(
    draw: ImageDraw.ImageDraw,
    points,
    fill,
    line=None,
    line_w: float = 0.0,
) -> None:
    """輪郭付き多角形（線幅はラスタ側で近似）."""
    if line and line_w > 0:
        try:
            draw.polygon(points, fill=line, width=max(1, int(line_w)))
        except TypeError:  # Pillow のバージョンにより width 非対応
            draw.polygon(points, fill=line)
    draw.polygon(points, fill=fill)


def capsule(
    draw: ImageDraw.ImageDraw,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    r: float,
    fill,
    line=None,
    line_w: float = 0.0,
) -> None:
    """太い線分をカプセル状に描く（腕・脚・枝用）."""
    if line and line_w > 0:
        draw.line([x1, y1, x2, y2], fill=line, width=int(2 * (r + line_w)))
        blob(draw, x1, y1, r + line_w, r + line_w, line)
        blob(draw, x2, y2, r + line_w, r + line_w, line)
    draw.line([x1, y1, x2, y2], fill=fill, width=int(2 * r))
    blob(draw, x1, y1, r, r, fill)
    blob(draw, x2, y2, r, r, fill)


def blur(img: Image.Image, radius: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius))


def with_alpha(img: Image.Image, alpha: float) -> Image.Image:
    """レイヤー全体の不透明度を掛ける."""
    a = img.getchannel("A").point(lambda v: int(v * alpha))
    out = img.copy()
    out.putalpha(a)
    return out


def paste(base: Image.Image, layer: Image.Image) -> None:
    """アルファ合成で貼り付ける（base を書き換える）."""
    base.alpha_composite(layer)


def paste_offset(base: Image.Image, sprite: Image.Image, cx: float, cy: float) -> None:
    """sprite の中心を (cx, cy) に合成する（負オフセット・はみ出し対応）."""
    x = int(round(cx - sprite.width / 2))
    y = int(round(cy - sprite.height / 2))
    base.paste(sprite, (x, y), sprite)


class ScaleDraw:
    """設計座標（1x）で描ける ImageDraw ラッパ。SS 倍キャンバスへ拡大する."""

    def __init__(self, target: ImageDraw.ImageDraw, s: float):
        self._t = target
        self._s = s

    def _v(self, v: float) -> float:
        return v * self._s

    def _box(self, box):
        return [box[0] * self._s, box[1] * self._s, box[2] * self._s, box[3] * self._s]

    def ellipse(self, box, **kw):
        self._t.ellipse(self._box(box), **_scaled_kw(kw, self._s))

    def circle(self, xy, r, **kw):
        cx, cy = xy
        self._t.ellipse(self._box([cx - r, cy - r, cx + r, cy + r]), **_scaled_kw(kw, self._s))

    def rectangle(self, box, **kw):
        self._t.rectangle(self._box(box), **_scaled_kw(kw, self._s))

    def rounded_rectangle(self, box, radius=0, **kw):
        self._t.rounded_rectangle(self._box(box), radius=radius * self._s, **_scaled_kw(kw, self._s))

    def polygon(self, points, **kw):
        pts = [(x * self._s, y * self._s) for x, y in points]
        self._t.polygon(pts, **_scaled_kw(kw, self._s))

    def line(self, xy, **kw):
        pts = list(xy)
        if len(pts) == 4 and all(isinstance(v, (int, float)) for v in pts):
            pts = [(pts[0], pts[1]), (pts[2], pts[3])]
        out = [(x * self._s, y * self._s) for x, y in pts]
        self._t.line(out, **_scaled_kw(kw, self._s))

    def arc(self, box, **kw):
        self._t.arc(self._box(box), **_scaled_kw(kw, self._s))

    def pieslice(self, box, **kw):
        self._t.pieslice(self._box(box), **_scaled_kw(kw, self._s))


def _scaled_kw(kw: dict, s: float) -> dict:
    out = dict(kw)
    if "width" in out and out["width"]:
        out["width"] = max(1, int(round(out["width"] * s)))
    return out
