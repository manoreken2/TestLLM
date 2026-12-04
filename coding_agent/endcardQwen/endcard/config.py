"""エンドカードアニメの設定（解像度・タイムライン・キャラクター配置）."""

from dataclasses import dataclass, field

# --- 出力設定 ---------------------------------------------------------------
WIDTH = 1920
HEIGHT = 1080
FPS = 30
SS = 2          # スーパーサンプリング倍率（アンチエイリアス用）

# --- 地面 -------------------------------------------------------------------
GROUND_Y = 762  # 地面の奥行き開始位置（px）

# --- タイミング（秒）--------------------------------------------------------
T_IDLE_END = 0.0    # (廃止: 回転はイントロ直後から開始)
ROLL_TIME = 1.00    # 回転の長さ（1 小節内で急激に開始 → 着地）
SETTLE_TIME = 0.30  # 着地の跳ね返り
RAISE_TIME = 0.50   # 腕を上げてプラカードを出す長さ
WAVE_HZ = 2.0       # プラカード提示中の左手バイバイの周波数（3 匹で位相は共通）

# --- イントロ：ヘッドバンギング（音楽シンク）--------------------------------
# 120 BPM・4 拍子・2 小節にあわせて 3 匹が「左・左・右・右」×2 を同期で首を振る。
BPM = 120                 # テンポ
BEATS_PER_MEASURE = 4     # 4 拍子
BANG_MEASURES = 2         # 2 小節
BEAT = 60.0 / BPM                       # 1 拍 = 0.5 s
INTRO_DUR = BANG_MEASURES * BEATS_PER_MEASURE * BEAT   # ヘッドバンギング区間 = 4.0 s
MEASURE = BEATS_PER_MEASURE * BEAT      # 1 小節 = 2.0 s
# 拍ごとの首の向き（画面基準）: -1=左 / +1=右。2 小節 = 8 拍。
BANG_PATTERN = [-1, -1, 1, 1, -1, -1, 1, 1]
# 小節内の拍位置（1〜4 拍目）に対するアクセント＝強弱。頭が最も強い定番グルーヴ。
BANG_ACCENT = [1.00, 0.50, 0.82, 0.46]
# 動作の強さに関する係数（アクセントでスケールされる）
BANG_SHEAR = 0.21         # 最大せん断量（足元支点で上部が横へズレる係数）※元の 70%
BANG_SQUASH = 0.20        # インパクト時の縦縮み（面積保存で横へ膨らむ）
BANG_LOOK = 0.55          # 首振りに合わせて顔が向く量（look に加算）
BANG_BLINK = 0.62         # インパクトで目を細める強さ（強拍ほど）
BANG_BOUNCE = 0.06        # リリース後の微バウンド（跳ね感）

# --- 5 小節の構成（ヘッドバンギング2 → 回転1 → バイバイ2）------------------
ROT_START = INTRO_DUR                  # 3 小節目から回転（4.0s）
WAVE_START = INTRO_DUR + MEASURE       # 4 小節目からバイバイ（6.0s）
DURATION = INTRO_DUR + 3 * MEASURE     # 全体 5 小節 = 10.0 s

# --- 紅葉の落ち葉（バイバイ区間にひらひら）--------------------------------
LEAF_START = 5.8      # 回転の終り頃から落ち始める（バイバイに重なる）
LEAF_COUNT = 60       # 葉数（2 倍）
LEAF_FADE_IN = 0.7    # 出現フェード
LEAF_FADE_OUT = 0.6   # 消滅フェード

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
    bang_gain: float = 1.0        # ヘッドバンギングの強さの個性係数（1 基準）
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
        bang_gain=0.95,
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
        delay=0.07,
        placard="風呂入れよ。",
        placard_dx=0,
        placard_dy=0,
        roll_dx=120.0,
        roll_dy=40.0,
        placard_post=230.0,
        bang_gain=0.86,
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
        delay=0.14,
        placard="チャンネル登録",
        placard_dx=0,
        placard_dy=0,
        roll_dx=120.0,
        roll_dy=40.0,
        placard_post=150.0,
        bang_gain=1.12,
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
