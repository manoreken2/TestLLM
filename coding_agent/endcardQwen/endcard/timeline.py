"""イージングとタイムライン（各キャラの姿勢パラメータを時刻から求める）."""

from __future__ import annotations

import math

from . import config


# --- イージング -------------------------------------------------------------
def clamp01(v: float) -> float:
    return 0.0 if v < 0 else 1.0 if v > 1 else v


def seg(t: float, start: float, dur: float) -> float:
    """区間 [start, start+dur] を 0..1 に正規化."""
    if dur <= 0:
        return 1.0 if t >= start else 0.0
    return clamp01((t - start) / dur)


def ease_in_out_cubic(p: float) -> float:
    return 4 * p * p * p if p < 0.5 else 1 - ((-2 * p + 2) ** 3) / 2


def ease_out_cubic(p: float) -> float:
    return 1 - (1 - p) ** 3


def ease_out_quart(p: float) -> float:
    return 1 - (1 - p) ** 4


def ease_in_out_quad(p: float) -> float:
    return 2 * p * p if p < 0.5 else 1 - ((-2 * p + 2) ** 2) / 2


def ease_out_back(p: float, s: float = 1.70158) -> float:
    c3 = s + 1
    return 1 + c3 * (p - 1) ** 3 + s * (p - 1) ** 2


def ease_out_elastic(p: float) -> float:
    if p <= 0:
        return 0.0
    if p >= 1:
        return 1.0
    c4 = (2 * math.pi) / 3
    return math.pow(2, -10 * p) * math.sin((p * 10 - 0.75) * c4) + 1


# --- 位相スケジュール -------------------------------------------------------
class Phase:
    """1 キャラの動作タイミング（秒）."""

    def __init__(self, delay: float):
        self.delay = delay
        # イントロ（ヘッドバンギング）直後から回転が始まる（余白なし）
        self.intro_end = config.INTRO_DUR
        self.roll_start = config.INTRO_DUR + delay
        self.roll_end = self.roll_start + config.ROLL_TIME
        self.settle_end = self.roll_end + config.SETTLE_TIME
        self.raise_end = self.settle_end + config.RAISE_TIME


def _blink_amount(t: float, seed: int) -> float:
    """まばたき（0=閉, 1=開）. 前転中は開いたまま."""
    period = 3.1 + (seed % 3) * 0.7
    off = 0.6 + (seed % 5) * 0.45
    k = (t - off) / period
    if k < 0:
        return 1.0
    frac = k - math.floor(k)
    win = 0.11
    if frac < win:
        return abs(math.cos(math.pi * frac / win))
    return 1.0


def _bang_pulse(u: float) -> float:
    """1 拍（u=0..1）の首振りの強弱カーブ。

    拍頭で素速く振り抜き（速いアタック）、残り ゆっくり戻す（減衰リリース）。
    リリース後に微バウンドを添えて跳ねるようなグルーヴ感を出す。
    """
    attack = 0.14
    if u < attack:
        return ease_out_cubic(u / attack)
    r = (u - attack) / (1.0 - attack)
    rel = 1.0 - ease_in_out_cubic(r)
    rel += config.BANG_BOUNCE * math.sin(2 * math.pi * r) * (1.0 - r)
    return max(0.0, rel)


def _headbang_state(spec, phase, t: float, H: float) -> dict:
    """イントロ（t < intro_end）: 音楽に同期したヘッドバンギングを返す."""
    beat = config.BEAT
    n = len(config.BANG_PATTERN)
    idx = int(t / beat)
    if idx >= n:                       # 区間末尾の数フレームは最後の拍で保持
        idx = n - 1
    local = clamp01((t - idx * beat) / beat)
    direction = config.BANG_PATTERN[idx]
    accent = config.BANG_ACCENT[idx % config.BEATS_PER_MEASURE]
    gain = getattr(spec, "bang_gain", 1.0)

    q = _bang_pulse(local) * accent * gain          # この瞬間の振り込み量 0..~1

    # 面積保存のスクワッシュ＆ストレッチ: 縦に縮んだ分だけ横へ膨らむ（sq_x*sq_y=1）
    sq_y = 1.0 - config.BANG_SQUASH * q
    sq_y = max(0.4, sq_y)
    sq_x = 1.0 / sq_y

    # ペーパーマリオ風のせん断（足元支点で上部を拍方向へ倒す）
    shear = direction * config.BANG_SHEAR * q

    # 顔も拍方向へ軽く向き、強拍のインパクトで目を細める
    look = 0.35 + direction * config.BANG_LOOK * q
    blink = clamp01(1.0 - config.BANG_BLINK * q)

    return {
        "angle": 0.0,
        "dx": 0.0,
        "dy": 0.0,
        "hop": 0.0,
        "scale": 1.0,
        "sq_x": sq_x,
        "sq_y": sq_y,
        "shear": shear,
        "arm_raise": 0.0,
        "left_raise": 0.0,
        "placard_p": 0.0,
        "blink": blink,
        "look": look,
        "phase": 2 * math.pi * t / 2.3,
        "roll_p": 0.0,
        "settled": False,
    }


def _roll_curve(p: float) -> tuple[float, float]:
    """回転の進み (travel, angle_progress) を返す。

    序盤に逆向きの予備動作（テンポ）を少し入れてから急激にスピンさせる。
    travel: 平行移動・跳ね・拡縮用の正味の前進量 (0..1、予備動作中は 0)
    angle_progress: 回転角度の進み（序盤は負 → 360° 回転へ収束）
    """
    wu, antic = 0.14, 0.09
    if p < wu:
        return 0.0, -antic * ease_out_cubic(p / wu)
    q = (p - wu) / (1.0 - wu)
    travel = ease_out_quart(q)
    angle_progress = travel - antic * (1.0 - ease_in_out_quad(q))
    return travel, angle_progress


def state(spec, phase: Phase, t: float) -> dict:
    """フレーム描画に必要なパラメータを返す."""
    if t < phase.intro_end:
        return _headbang_state(spec, phase, t, spec.height)

    H = spec.height
    p = seg(t, phase.roll_start, config.ROLL_TIME)
    travel, angle_progress = _roll_curve(p)     # 予備動作で急激に始まる回転
    settle_p = seg(t, phase.roll_end, config.SETTLE_TIME)

    # 呼吸（ホールド中）
    breathe = math.sin(2 * math.pi * t / 2.3 + spec.x * 0.01)
    sq_x = 1.0 - 0.010 * breathe
    sq_y = 1.0 + 0.013 * breathe

    # 回転（時計回り・画面右へ）。予備動作 → 急加速でスピン
    angle = -360.0 * angle_progress
    dx = spec.roll_dx * travel
    dy = spec.roll_dy * travel
    hop = -0.22 * H * math.sin(math.pi * travel)  # 放物線に跳ねる
    scale = 1.0 + 0.055 * travel
    roll_p = travel

    # 着地の跳ね返り
    if 0 < settle_p < 1:
        k = math.sin(math.pi * settle_p) * (1 - settle_p)
        sq_y *= 1 - 0.13 * k
        sq_x *= 1 + 0.11 * k

    # 腕を上げる（プラカードは腕の後に続く）
    arm_raise = ease_out_back(seg(t, phase.settle_end, config.RAISE_TIME * 0.8))
    placard_p = ease_out_elastic(seg(t, phase.settle_end + 0.10, config.RAISE_TIME * 0.9))

    # 左手でバイバイ（プラカードを掲げている間＝後半 2 小節）
    # 位相は全キャラで共通の時刻基準にし、3 匹の動きを同期させる
    wave_start = config.WAVE_START
    wave_on = ease_out_cubic(seg(t, wave_start, 0.30))
    wave_osc = math.sin(2 * math.pi * config.WAVE_HZ * t)
    left_raise = clamp01(wave_on * (0.84 + 0.115 * wave_osc))

    # 前転中は正面を向かせない（回転そのものが見せ場）
    look = 0.35 if t < phase.roll_end else 0.12

    blink = _blink_amount(t, int(spec.x) % 7)
    if phase.roll_start < t < phase.settle_end:
        blink = 1.0

    return {
        "angle": angle,
        "dx": dx,
        "dy": dy + hop,
        "hop": hop,
        "scale": scale,
        "sq_x": sq_x,
        "sq_y": sq_y,
        "shear": 0.0,
        "arm_raise": clamp01(arm_raise),
        "left_raise": left_raise,
        "placard_p": placard_p,
        "blink": blink,
        "look": look,
        "phase": 2 * math.pi * t / 2.3,
        "roll_p": roll_p,
        "settled": t >= phase.settle_end,
    }
