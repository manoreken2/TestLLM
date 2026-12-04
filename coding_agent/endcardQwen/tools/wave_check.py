"""バイバイの揺れを確認するため、指定時刻のフレームを並べて出力する.

使い方: python tools/wave_check.py 4.00 4.33 4.67
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # プロジェクトルートを追加

from endcard import config, render  # noqa: E402

times = [float(a) for a in sys.argv[1:]] or [config.INTRO_DUR + t
                                             for t in (4.00, 4.33, 4.67)]
render.dump_stills(Path("out/wave"), times)
