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
        self.roll_start = config.T_IDLE_END + delay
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


def state(spec, phase: Phase, t: float) -> dict:
    """フレーム描画に必要なパラメータを返す."""
    H = spec.height
    roll_p = ease_in_out_cubic(seg(t, phase.roll_start, config.ROLL_TIME))
    settle_p = seg(t, phase.roll_end, config.SETTLE_TIME)
    raise_p = seg(t, phase.settle_end, config.RAISE_TIME)

    # 呼吸（待機・ホールド中）
    breathe = math.sin(2 * math.pi * t / 2.3 + spec.x * 0.01)
    sq_x = 1.0 - 0.010 * breathe
    sq_y = 1.0 + 0.013 * breathe

    # 前転
    angle = -360.0 * roll_p                      # 時計回り（画面右へ前転）
    dx = spec.roll_dx * roll_p
    dy = spec.roll_dy * roll_p
    hop = -0.22 * H * math.sin(math.pi * roll_p)  # 放物線に跳ねる
    scale = 1.0 + 0.055 * roll_p

    # 着地の跳ね返り
    if 0 < settle_p < 1:
        k = math.sin(math.pi * settle_p) * (1 - settle_p)
        sq_y *= 1 - 0.13 * k
        sq_x *= 1 + 0.11 * k

    # 腕を上げる（プラカードは腕の後に続く）
    arm_raise = ease_out_back(seg(t, phase.settle_end, config.RAISE_TIME * 0.8))
    placard_p = ease_out_elastic(seg(t, phase.settle_end + 0.10, config.RAISE_TIME * 0.9))

    # 左手でバイバイ（プラカードを掲げている間）
    # 位相は全キャラで共通の時刻基準にし、3 匹の動きを同期させる
    wave_start = phase.settle_end + 0.30
    wave_on = ease_out_cubic(seg(t, wave_start, 0.45))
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
        "arm_raise": clamp01(arm_raise),
        "left_raise": left_raise,
        "placard_p": placard_p,
        "blink": blink,
        "look": look,
        "phase": 2 * math.pi * t / 2.3,
        "roll_p": roll_p,
        "settled": t >= phase.settle_end,
    }
