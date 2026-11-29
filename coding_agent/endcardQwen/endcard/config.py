"""エンドカードアニメの設定（解像度・タイムライン・キャラクター配置）."""

from dataclasses import dataclass, field

# --- 出力設定 ---------------------------------------------------------------
WIDTH = 1920
HEIGHT = 1080
FPS = 30
DURATION = 6.0  # 秒
SS = 2          # スーパーサンプリング倍率（アンチエイリアス用）

# --- 地面 -------------------------------------------------------------------
GROUND_Y = 762  # 地面の奥行き開始位置（px）

# --- タイミング（秒）--------------------------------------------------------
T_IDLE_END = 0.60   # ここまで待機（呼吸・まばたき）
ROLL_TIME = 1.60    # 前転の長さ
SETTLE_TIME = 0.35  # 着地の跳ね返り
RAISE_TIME = 0.55   # 腕を上げてプラカードを出す長さ
WAVE_HZ = 2.0       # プラカード提示中の左手バイバイの周波数（3 匹で位相は共通）

# --- キャラクター定義 -------------------------------------------------------
# x, y: 足元のフレーム座標 / height: 身長(px) / delay: 動作のずれ(秒)
# placard: プラカードの文字 / placard_dx, placard_dy: 足元からの相対位置
@dataclass
class CharacterSpec:
    name: str
    kind: str
    x: float
    y: float
    height: float
    delay: float
    placard: str
    placard_dx: float
    placard_dy: float
    roll_dx: float = 110.0
    roll_dy: float = 46.0
    placard_post: float = 150.0   # 支柱の長さ（板の高さをキャラ間でずらす調整に使う）
    palette: dict = field(default_factory=dict)


CHARACTERS = [
    CharacterSpec(
        name="owl",
        kind="owl",
        x=413,
        y=736,
        height=402,
        delay=0.00,
        placard="歯みがけよ。",
        placard_dx=0,
        placard_dy=0,
        roll_dx=120.0,
        roll_dy=40.0,
        placard_post=150.0,
        palette={
            "body": (150, 116, 84),
            "body_dark": (112, 84, 58),
            "belly": (238, 222, 194),
            "beak": (232, 168, 74),
            "line": (74, 52, 36),
        },
    ),
    CharacterSpec(
        name="raccoon",
        kind="raccoon",
        x=900,
        y=800,
        height=450,
        delay=0.12,
        placard="風呂入れよ。",
        placard_dx=0,
        placard_dy=0,
        roll_dx=120.0,
        roll_dy=40.0,
        placard_post=230.0,
        palette={
            "body": (150, 156, 164),
            "body_dark": (108, 114, 124),
            "belly": (236, 238, 240),
            "mask": (74, 80, 90),
            "line": (58, 62, 70),
        },
    ),
    CharacterSpec(
        name="penguin",
        kind="penguin",
        x=1390,
        y=780,
        height=429,
        delay=0.24,
        placard="チャンネル登録",
        placard_dx=0,
        placard_dy=0,
        roll_dx=120.0,
        roll_dy=40.0,
        placard_post=150.0,
        palette={
            "body": (58, 74, 96),
            "body_dark": (38, 50, 68),
            "belly": (246, 246, 240),
            "beak": (238, 156, 62),
            "line": (28, 36, 48),
        },
    ),
]

# --- プラカード -------------------------------------------------------------
PLACARD_FONT = "C:/Windows/Fonts/BIZ-UDGothicB.ttc"
PLACARD_FALLBACK_FONTS = [
    "C:/Windows/Fonts/meiryob.ttc",
    "C:/Windows/Fonts/msgothic.ttc",
    "C:/Windows/Fonts/NotoSansJP-VF.ttf",
]
PLACARD_TEXT_COLOR = (72, 52, 34)
PLACARD_BOARD = (226, 198, 152)
PLACARD_BOARD_DARK = (190, 158, 112)
PLACARD_EDGE = (122, 90, 58)
PLACARD_W = 400           # 板の幅（3 枚が横に重ならない上限まで）
PLACARD_H = 200           # 板の高さ
PLACARD_PAD = 30          # 板の余白（画像全体の余白も兼ねる）
PLACARD_POST_H = 150      # 支柱の長さ（手の位置から板下端まで）
PLACARD_FONT_SIZE_MAX = 118

# --- 背景パレット -----------------------------------------------------------
BG_TOP = (58, 92, 62)
BG_MID = (126, 164, 96)
BG_HORIZON = (176, 202, 122)
GRASS_NEAR = (122, 162, 78)
GRASS_FAR = (156, 190, 104)
GRASS_LIGHT = (198, 218, 128)
TRUNK = (78, 66, 52)
