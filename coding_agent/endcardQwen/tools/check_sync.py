"""3 匹のバイバイが同期しているか、left_raise を時刻ごとに比較する."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from endcard import config, timeline  # noqa: E402

phases = {c.name: timeline.Phase(c.delay) for c in config.CHARACTERS}
print("  t    " + "  ".join(f"{c.name:>8}" for c in config.CHARACTERS))
t = config.INTRO_DUR + 3.20
while t <= config.INTRO_DUR + 4.40:
    vals = [timeline.state(c, phases[c.name], t)["left_raise"] for c in config.CHARACTERS]
    spread = max(vals) - min(vals)
    print(f"{t:5.2f}  " + "  ".join(f"{v:8.3f}" for v in vals) + f"   差={spread:.3f}")
    t += 0.10
