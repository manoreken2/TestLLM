"""キャラとプラカードが画面外に切れていないか、アルファの境界箱で確認する."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from endcard import config, render  # noqa: E402

render.init_globals()
for t in (config.INTRO_DUR + 3.6, config.INTRO_DUR + 5.0):
    img = render.render_frame(t)
    bbox = img.getbbox()
    print(f"t={t}: 全体 bbox={bbox}  (frame {config.WIDTH}x{config.HEIGHT})")
    # 右端・上端に接しているか
    a = img.getchannel("A")
    right = a.crop((config.WIDTH - 3, 0, config.WIDTH, config.HEIGHT)).getbbox()
    top = a.crop((0, 0, config.WIDTH, 3)).getbbox()
    print(f"    右端 3px に描画: {bool(right)}   上端 3px に描画: {bool(top)}")
    for spec in config.CHARACTERS:
        x0 = max(0, int(spec.x - spec.height))
        x1 = min(config.WIDTH, int(spec.x + spec.height))
        sub = a.crop((x0, 0, x1, config.HEIGHT)).getbbox()
        if sub:
            print(f"    {spec.name:<8} x{x0} 内 bbox=({x0 + sub[0]}, {sub[1]}, "
                  f"{x0 + sub[2]}, {sub[3]})")
