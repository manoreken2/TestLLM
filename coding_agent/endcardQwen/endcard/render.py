"""エンドカードアニメのレンダリング + 動画化.

使い方:
    python -m endcard.render --stills            # 主要コマだけ確認用に出す
    python -m endcard.render --gif               # 全フレーム + MP4 + GIF プレビュー
    python -m endcard.render --gif --alpha       # + 透過 WebM / ProRes
    python -m endcard.render --export            # Rive 等に流用する素材を書き出す
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

from PIL import Image, ImageDraw

from . import background, characters, config, drawing, leaves, placard, timeline

_G: dict = {}


# ---------------------------------------------------------------------------
# 下準備
# ---------------------------------------------------------------------------
def init_globals() -> None:
    if _G.get("ready"):
        return
    layers = background.build_layers()
    _G["layers"] = layers
    _G["bg"] = background.compose_full(layers)
    _G["phases"] = {c.name: timeline.Phase(c.delay) for c in config.CHARACTERS}
    _G["placards"] = {c.name: _to_1x(placard.build(c.placard, c.placard_post))
                      for c in config.CHARACTERS}
    _G["ready"] = True


def _to_1x(img: Image.Image) -> Image.Image:
    ss = config.SS
    return img.resize((img.width // ss, img.height // ss), Image.LANCZOS)


# ---------------------------------------------------------------------------
# 描画
# ---------------------------------------------------------------------------
def _character_sprite(spec, st) -> Image.Image:
    params = {
        "sq_x": st["sq_x"],
        "sq_y": st["sq_y"],
        "blink": st["blink"],
        "look": st["look"],
        "phase": st["phase"],
        "arm_raise": st["arm_raise"],
        "left_raise": st["left_raise"],
    }
    sprite = _to_1x(characters.build_sprite(spec.kind, spec.height, params, spec.palette))
    if abs(st["scale"] - 1.0) > 1e-3:
        w = max(1, int(sprite.width * st["scale"]))
        h = max(1, int(sprite.height * st["scale"]))
        sprite = sprite.resize((w, h), Image.LANCZOS)
    shear = st.get("shear", 0.0)
    if abs(shear) > 1e-3:
        foot_y = sprite.height / 2.0 + spec.height * characters.PIVOT_RATIO * st["scale"]
        sprite = characters.apply_shear(sprite, shear, foot_y)
    if abs(st["angle"]) > 0.05:
        sprite = sprite.rotate(st["angle"], resample=Image.BICUBIC, expand=False)
    return sprite


def _draw_shadow(frame: Image.Image, spec, st) -> None:
    lift = max(0.0, -st["hop"]) / max(1.0, spec.height)
    rx = spec.height * 0.34 * st["scale"] * (1 - 0.18 * lift)
    ry = rx * 0.26
    cx = spec.x + st["dx"]
    cy = spec.y + spec.height * 0.015
    layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    alpha = int(120 * (1 - 0.55 * lift))
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(38, 52, 34, alpha))
    drawing.paste(frame, drawing.blur(layer, 7))


def _draw_placard(frame: Image.Image, spec, st, t: float) -> None:
    p = st["placard_p"]
    if p <= 0.001:
        return
    img = _G["placards"][spec.name]
    settle_end = _G["phases"][spec.name].settle_end
    scale = max(0.05, 0.55 + 0.45 * p)
    w = max(1, int(img.width * scale))
    h = max(1, int(img.height * scale))
    spr = img.resize((w, h), Image.LANCZOS)

    # 出現直後の揺れ → 穏やかな揺れ
    dt = max(0.0, t - settle_end)
    wob = 6.0 * math.exp(-dt * 2.2) * math.sin(2 * math.pi * dt * 1.6)
    wob += 1.8 * math.sin(2 * math.pi * t / 1.9 + spec.x * 0.01)
    rot = spr.rotate(wob, resample=Image.BICUBIC, expand=True)

    if p < 1.0:
        spr = drawing.with_alpha(rot, min(1.0, p * 3.0))
    else:
        spr = rot

    # 手の位置（フレーム座標）
    hx, hy = characters.hand_position(spec.kind, spec.height, st["arm_raise"],
                                      st["sq_x"], st["sq_y"])
    px = spec.x + st["dx"] + hx * st["scale"] + spec.placard_dx
    py = spec.y + st["dy"] + hy * st["scale"] + spec.placard_dy + (1 - p) * 170

    # 支柱の下端（持ち手）を手の位置へ合わせる。回転後のピボット位置を計算する
    th = math.radians(wob)
    dx0, dy0 = w / 2 - w / 2, (h - 4 * scale) - h / 2   # 回転前のピボット相対位置
    rx = dx0 * math.cos(th) + dy0 * math.sin(th)
    ry = -dx0 * math.sin(th) + dy0 * math.cos(th)
    pivot_x = spr.width / 2 + rx
    pivot_y = spr.height / 2 + ry

    frame.paste(spr, (int(round(px - pivot_x)), int(round(py - pivot_y))), spr)


def _actors(t: float) -> Image.Image:
    """影＋キャラ＋プラカードの透過 RGBA（キャラ手前の要素は含まない）."""
    init_globals()
    frame = Image.new("RGBA", (config.WIDTH, config.HEIGHT), (0, 0, 0, 0))
    for spec in config.CHARACTERS:
        st = timeline.state(spec, _G["phases"][spec.name], t)
        _draw_shadow(frame, spec, st)
    for spec in config.CHARACTERS:
        st = timeline.state(spec, _G["phases"][spec.name], t)
        spr = _character_sprite(spec, st)
        pivot_y = spec.height * characters.PIVOT_RATIO * st["scale"]
        drawing.paste_offset(frame, spr, spec.x + st["dx"], spec.y + st["dy"] - pivot_y)
        _draw_placard(frame, spec, st, t)
    return frame


def render_rgb(t: float) -> Image.Image:
    """動画用の合成: 後景 → 落ち葉 → 前景草 → キャラ/プラカード → ヴィネット.

    落ち葉は動物・前景の草・プラカードの**後ろ**に回る。
    """
    init_globals()
    L = _G["layers"]
    img = L["base"].convert("RGBA")
    leaves.draw(img, t)
    img.alpha_composite(L["fg"])
    img.alpha_composite(_actors(t))
    img.alpha_composite(L["vig"])
    return img.convert("RGB")


def render_frame(t: float, with_alpha: bool = True) -> Image.Image:
    """既定は透過 RGBA（影/キャラ/プラカード）。`with_alpha=False` は合成済み RGB."""
    if not with_alpha:
        return render_rgb(t)
    return _actors(t)


def over_bg(img: Image.Image) -> Image.Image:
    """透過フレームを背景の上に合成して RGB にする."""
    init_globals()
    out = _G["bg"].convert("RGBA")
    out.paste(img, (0, 0), img)
    return out.convert("RGB")


# ---------------------------------------------------------------------------
# 書き出し
# ---------------------------------------------------------------------------
def _worker_init() -> None:
    init_globals()


def _worker_frame(args) -> str:
    i, frames_dir, fps = args
    t = i / fps
    img = render_frame(t, with_alpha=True)
    path = Path(frames_dir) / f"frame_{i:04d}.png"
    img.save(path)
    return str(path)


def render_frames(frames_dir: Path, fps: int, duration: float, jobs: int,
                  alpha: bool = False) -> list[Path]:
    """連番 PNG（透過 RGBA）を書き出す. MP4 化時に背景を合成する."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    n = int(round(duration * fps))
    jobs = max(1, min(jobs, os.cpu_count() or 1))
    if jobs == 1:
        init_globals()
        for i in range(n):
            _worker_frame((i, frames_dir, fps))
            if (i + 1) % 15 == 0 or i + 1 == n:
                print(f"  frames {i + 1}/{n}")
    else:
        from concurrent.futures import ProcessPoolExecutor

        tasks = [(i, frames_dir, fps) for i in range(n)]
        with ProcessPoolExecutor(max_workers=jobs, initializer=_worker_init) as ex:
            for done, _ in enumerate(ex.map(_worker_frame, tasks, chunksize=4), start=1):
                if done % 15 == 0 or done == n:
                    print(f"  frames {done}/{n}")
    return sorted(frames_dir.glob("frame_*.png"))


def encode_mp4(frames: list[Path], out: Path, fps: int) -> None:
    """背景を合成して H.264 MP4 にする."""
    import imageio_ffmpeg

    init_globals()
    size = Image.open(frames[0]).size
    writer = imageio_ffmpeg.write_frames(
        str(out),
        size=size,
        fps=fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=2,
        output_params=["-crf", "17", "-preset", "slow", "-movflags", "+faststart"],
    )
    writer.send(None)
    for p in frames:
        writer.send(over_bg(Image.open(p)).tobytes())
    writer.close()
    print(f"  -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


def encode_hq(frames: list[Path], out: Path, fps: int, loops: int = 2,
              codec: str = "libx265", crf: int = 30, preset: str = "slow") -> None:
    """ループ再生した高圧縮 MP4（H.265 / AV1）.

    codec: libx265（H.265/HEVC）または libsvtav1（AV1）。
    crf: 大きいほど高圧縮・低画質。H.265 は 28〜32、AV1 は 32〜36 が目安。
    preset: x265 は veryslow〜fast の語、SVT-AV1 は 0（高画質・低速）〜13。
    """
    import imageio_ffmpeg

    init_globals()
    size = Image.open(frames[0]).size
    params = ["-crf", str(crf), "-preset", preset, "-movflags", "+faststart"]
    if codec == "libx265":
        params += ["-tag:v", "hvc1"]      # QuickTime / Safari でも再生できるように
    writer = imageio_ffmpeg.write_frames(
        str(out),
        size=size,
        fps=fps,
        codec=codec,
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=2,
        output_params=params,
    )
    writer.send(None)
    n = 0
    for _ in range(max(1, loops)):
        for p in frames:
            writer.send(over_bg(Image.open(p)).tobytes())
            n += 1
    writer.close()
    print(f"  -> {out}  {n} フレーム / {n / fps:.1f}s / {codec} crf={crf}"
          f"  ({out.stat().st_size / 1e6:.2f} MB)")


def _worker_frame_rgb(args):
    """1 フレームを合成（正しい重ね順）して RGB バイト列で返す（PNG にしない）."""
    i, fps = args
    t = i / fps
    return render_rgb(t).tobytes()


def _gif_thumb(data: bytes, width: int = 640) -> Image.Image:
    img = Image.frombytes("RGB", (config.WIDTH, config.HEIGHT), data)
    return img.resize((width, int(width * config.HEIGHT / config.WIDTH)), Image.LANCZOS)


def encode_direct(out: Path, fps: int, duration: float, jobs: int,
                  codec: str = "libsvtav1", crf: int = 34, preset: str = "6",
                  loops: int = 1, gif_out: Path | None = None) -> None:
    """PNG を経由せず、フレームをメモリ上で合成してエンコーダへ直接送出する（高速）.

    描画は ProcessPoolExecutor で並列化しつつ、フレーム番号順にストリームする。
    エンコード（FFmpeg）と並列描画がパイプラインで重なるため、連番 PNG を
    書き戻して再エンコードする従来法より速い。GIF も同じ描画結果から作る。
    """
    import imageio_ffmpeg
    from concurrent.futures import ProcessPoolExecutor

    size = (config.WIDTH, config.HEIGHT)
    params = ["-crf", str(crf), "-preset", str(preset), "-movflags", "+faststart"]
    if codec == "libx265":
        params += ["-tag:v", "hvc1"]
    writer = imageio_ffmpeg.write_frames(
        str(out), size=size, fps=fps, codec=codec,
        pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
        macro_block_size=2, output_params=params)
    writer.send(None)

    n = int(round(duration * fps))
    loops = max(1, loops)
    jobs = max(1, min(jobs, os.cpu_count() or 1))
    batch = max(jobs * 4, 16)
    gif_frames: list[Image.Image] = []
    gstep = max(1, round(fps / 15)) if gif_out else None

    def _gif(i: int, data: bytes) -> None:
        if gif_out is not None and i % gstep == 0:
            gif_frames.append(_gif_thumb(data))

    if jobs == 1:
        init_globals()
        for lp in range(loops):
            for i in range(n):
                data = _worker_frame_rgb((i, fps))
                writer.send(data)
                if lp == 0:
                    _gif(i, data)
    else:
        tasks = [(i, fps) for i in range(n)]
        with ProcessPoolExecutor(max_workers=jobs, initializer=_worker_init) as ex:
            for lp in range(loops):
                for s in range(0, n, batch):
                    chunk = tasks[s:s + batch]
                    idxs = [c[0] for c in chunk]
                    for i, data in zip(idxs, ex.map(_worker_frame_rgb, chunk, chunksize=2)):
                        writer.send(data)
                        if lp == 0:
                            _gif(i, data)
    writer.close()
    total = n * loops
    print(f"  -> {out}  {total} フレーム / {total / fps:.1f}s / {codec}"
          f" crf={crf} preset={preset}  ({out.stat().st_size / 1e6:.2f} MB)")
    if gif_frames:
        gif_frames[0].save(gif_out, save_all=True, append_images=gif_frames[1:],
                           duration=int(1000 / (fps / gstep)), loop=0, optimize=True)
        print(f"  -> {gif_out} ({gif_out.stat().st_size / 1e6:.1f} MB)")


def _run_ffmpeg(cmd: list[str]) -> None:
    import subprocess

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError((res.stderr or "")[-600:])


def encode_alpha(frames: list[Path], out_dir: Path, fps: int) -> None:
    """編集ソフトで重ねられる透過動画（ProRes 4444）を出す.

    同梱 FFmpeg ビルドに libvpx が無い為、WebM ではなく ProRes 4444 を使う。
    """
    import imageio_ffmpeg

    exe = imageio_ffmpeg.get_ffmpeg_exe()
    seq = str(Path(frames[0]).parent / "frame_%04d.png")
    out = out_dir / "endcard_alpha.mov"
    cmd = [exe, "-y", "-start_number", "0", "-framerate", str(fps), "-i", seq,
           "-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le", str(out)]
    try:
        _run_ffmpeg(cmd)
        print(f"  -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    except Exception as exc:  # noqa: BLE001
        print(f"  !! {out.name} を生成できませんでした: {exc}")


def make_gif(frames: list[Path], out: Path, fps: int, width: int = 640) -> None:
    step = max(1, round(fps / 15))
    picked = [over_bg(Image.open(p)).resize(
        (width, int(width * config.HEIGHT / config.WIDTH)), Image.LANCZOS)
        for p in frames[::step]]
    picked[0].save(out, save_all=True, append_images=picked[1:],
                   duration=int(1000 / (fps / step)), loop=0, optimize=True)
    print(f"  -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


def make_webp_alpha(frames: list[Path], out: Path, fps: int, width: int = 640) -> None:
    """ブラウザで透過プレビューできるアニメーション WebP."""
    step = max(1, round(fps / 20))
    h = int(width * config.HEIGHT / config.WIDTH)
    picked = [Image.open(p).convert("RGBA").resize((width, h), Image.LANCZOS)
              for p in frames[::step]]
    picked[0].save(out, save_all=True, append_images=picked[1:],
                   duration=int(1000 / (fps / step)), loop=0, quality=72, method=4)
    print(f"  -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


def export_assets(out_dir: Path) -> None:
    """Rive / After Effects 等に流用できるレイヤー素材を書き出す."""
    init_globals()
    out_dir.mkdir(parents=True, exist_ok=True)
    _G["bg"].save(out_dir / "bg_forest.png")
    for spec in config.CHARACTERS:
        st = {
            "sq_x": 1.0, "sq_y": 1.0, "blink": 1.0, "look": 0.12,
            "phase": 0.0, "arm_raise": 0.0,
        }
        spr = _to_1x(characters.build_sprite(spec.kind, spec.height, st, spec.palette))
        bbox = spr.getbbox()
        if bbox:
            spr = spr.crop(bbox)
        spr.save(out_dir / f"{spec.name}_idle.png")

        st_up = dict(st, arm_raise=1.0)
        spr2 = _to_1x(characters.build_sprite(spec.kind, spec.height, st_up, spec.palette))
        b2 = spr2.getbbox()
        if b2:
            spr2 = spr2.crop(b2)
        spr2.save(out_dir / f"{spec.name}_arm_up.png")

        pl = _G["placards"][spec.name]
        pl.save(out_dir / f"placard_{spec.name}.png")
    print(f"  -> {out_dir}/")


def dump_stills(out_dir: Path, times: list[float]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in times:
        img = render_rgb(t)
        path = out_dir / f"t{t:04.2f}.png"
        img.save(path)
        print(f"  -> {path}")


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="森の動物エンドカード生成")
    ap.add_argument("--fps", type=int, default=config.FPS)
    ap.add_argument("--duration", type=float, default=config.DURATION)
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--out", default="out")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--stills", action="store_true", help="主要コマのみ出力")
    ap.add_argument("--gif", action="store_true", help="GIF プレビューも生成")
    ap.add_argument("--alpha", action="store_true", help="透過動画 (ProRes 4444) も生成")
    ap.add_argument("--hq", action="store_true",
                    help="ループ再生した高圧縮 MP4 (H.265 / AV1) を生成")
    ap.add_argument("--loops", type=int, default=2, help="--hq のループ回数")
    ap.add_argument("--codec", default="libx265",
                    help="--hq のエンコーダ (libx265 / libsvtav1)")
    ap.add_argument("--crf", type=int, default=30, help="--hq の圧縮率（大きいほど高圧縮）")
    ap.add_argument("--preset", default="slow",
                    help="--hq の preset（x265: slow 等 / SVT-AV1: 0〜13）")
    ap.add_argument("--export", action="store_true", help="レイヤー素材を書き出し")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--direct", action="store_true",
                    help="PNG 経由でなくメモリから動画へ直接エンコード（高速）")
    ap.add_argument("--skip-frames", action="store_true", help="既存の連番 PNG を再エンコードのみ")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.export:
        print("素材書き出し:")
        export_assets(Path("assets_export"))

    if args.stills:
        print("キーフレーム出力:")
        intro = [round(0.08 + i * config.BEAT, 2) for i in range(len(config.BANG_PATTERN))]
        body = [config.INTRO_DUR + 0.12, config.INTRO_DUR + 0.45,
                config.INTRO_DUR + 1.15, config.INTRO_DUR + 2.80, config.INTRO_DUR + 5.00]
        dump_stills(out_dir / "stills", intro + body)
        return

    if args.direct:
        codec = args.codec or "libsvtav1"
        tag = ("av1" if "av1" in codec else "h265" if "265" in codec
               else "h264" if "264" in codec else codec)
        suffix = f"_x{args.loops}" if args.loops > 1 else ""
        gif = out_dir / "preview.gif" if args.gif else None
        print(f"直接レンダリング ({args.duration}s @{args.fps}fps / {codec} / jobs={args.jobs}):")
        encode_direct(out_dir / f"endcard_1080p{suffix}_{tag}.mp4",
                      args.fps, args.duration, args.jobs, codec,
                      args.crf, args.preset, args.loops, gif)
        return

    if args.skip_frames:
        frames = sorted(Path(args.frames).glob("frame_*.png"))
        print(f"既存フレーム再利用: {len(frames)} 枚")
    else:
        print(f"レンダリング ({args.duration}s @{args.fps}fps, jobs={args.jobs}):")
        frames = render_frames(Path(args.frames), args.fps, args.duration, args.jobs,
                               alpha=args.alpha)

    if not args.no_video:
        print("動画化:")
        encode_mp4(frames, out_dir / "endcard_1080p.mp4", args.fps)
        if args.alpha:
            encode_alpha(frames, out_dir, args.fps)
    if args.hq:
        tag = ("h265" if "265" in args.codec
               else "av1" if "av1" in args.codec else args.codec)
        print(f"高圧縮 MP4 ({args.codec} / {args.loops} ループ):")
        encode_hq(frames, out_dir / f"endcard_1080p_x{args.loops}_{tag}.mp4",
                  args.fps, args.loops, args.codec, args.crf, args.preset)
    if args.gif:
        make_gif(frames, out_dir / "preview.gif", args.fps)
        make_webp_alpha(frames, out_dir / "preview_alpha.webp", args.fps)


if __name__ == "__main__":
    main()
