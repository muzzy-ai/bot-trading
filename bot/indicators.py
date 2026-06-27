"""
indicators.py — Feature / Indicator Engine
==========================================
Indikator teknikal self-contained (pandas/numpy murni), tanpa TA-Lib.
Anti look-ahead bias: semua indikator hanya memakai data sampai baris ke-N.
"""
from __future__ import annotations
import pandas as pd
import numpy as np


def sma(series: pd.Series, length: int) -> pd.Series:
    return series.rolling(window=length, min_periods=length).mean()


def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False, min_periods=length).mean()


def rsi(series: pd.Series, length: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()
    avg_loss = loss.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    out = out.where(avg_loss != 0, 100.0)
    return out


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def atr(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    tr = true_range(high, low, close)
    return tr.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()


def adx(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.DataFrame:
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_dm = pd.Series(plus_dm, index=high.index)
    minus_dm = pd.Series(minus_dm, index=high.index)

    tr = true_range(high, low, close)
    atr_ = tr.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()

    plus_di = 100 * (plus_dm.ewm(alpha=1 / length, adjust=False, min_periods=length).mean() / atr_)
    minus_di = 100 * (minus_dm.ewm(alpha=1 / length, adjust=False, min_periods=length).mean() / atr_)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_ = dx.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()

    return pd.DataFrame({"adx": adx_, "plus_di": plus_di, "minus_di": minus_di})


def macd(series: pd.Series, fast: int = 12, slow: int = 26,
         signal: int = 9) -> pd.DataFrame:
    """MACD: konfirmasi momentum tren. Histogram > 0 = bullish."""
    ema_fast = series.ewm(span=fast, adjust=False, min_periods=slow).mean()
    ema_slow = series.ewm(span=slow, adjust=False, min_periods=slow).mean()
    line = ema_fast - ema_slow
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame({"macd": line, "macd_signal": sig, "macd_hist": line - sig},
                        index=series.index)


def supertrend(high: pd.Series, low: pd.Series, close: pd.Series,
               period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    """
    Supertrend — indikator trend-following klasik.
    direction=1 → uptrend (beli), direction=-1 → downtrend (jual/keluar).
    Berganti arah SEKALI per perubahan tren sehingga minim false signal di trending market.
    """
    atr_s = atr(high, low, close, period)
    hl2 = (high + low) / 2.0

    upper_b = hl2 + multiplier * atr_s
    lower_b = hl2 - multiplier * atr_s

    ub = upper_b.to_numpy().copy()
    lb = lower_b.to_numpy().copy()
    u = np.full(len(ub), np.nan)
    l = np.full(len(lb), np.nan)
    c = close.to_numpy()
    d = np.ones(len(ub))

    # Mulai dari baris pertama yang ATR-nya valid (tidak NaN)
    first = int(np.argmax(~np.isnan(ub)))
    if first == 0 and np.isnan(ub[0]):
        first = len(ub)  # semua NaN, skip loop

    if first < len(ub):
        u[first] = ub[first]
        l[first] = lb[first]
        for i in range(first + 1, len(c)):
            u[i] = ub[i] if (not np.isnan(ub[i]) and (ub[i] < u[i-1] or c[i-1] > u[i-1])) else u[i-1]
            l[i] = lb[i] if (not np.isnan(lb[i]) and (lb[i] > l[i-1] or c[i-1] < l[i-1])) else l[i-1]
            if c[i] > u[i-1]:
                d[i] = 1.0
            elif c[i] < l[i-1]:
                d[i] = -1.0
            else:
                d[i] = d[i-1]

    st_line = np.where(d == 1, l, u)
    return pd.DataFrame({
        "st": st_line,
        "st_direction": d,
        "st_upper": u,
        "st_lower": l,
    }, index=close.index)


def add_indicators(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()
    p = cfg["indicators"]

    df["ema_fast"] = ema(df["close"], p["ema_fast"])
    df["ema_slow"] = ema(df["close"], p["ema_slow"])
    df["ema_trend"] = ema(df["close"], p["ema_trend"])
    df["rsi"] = rsi(df["close"], p["rsi_length"])
    df["atr"] = atr(df["high"], df["low"], df["close"], p["atr_length"])

    adx_df = adx(df["high"], df["low"], df["close"], p["adx_length"])
    df["adx"] = adx_df["adx"]
    df["plus_di"] = adx_df["plus_di"]
    df["minus_di"] = adx_df["minus_di"]

    macd_df = macd(df["close"], p.get("macd_fast", 12),
                   p.get("macd_slow", 26), p.get("macd_signal", 9))
    df["macd"] = macd_df["macd"]
    df["macd_signal_line"] = macd_df["macd_signal"]
    df["macd_hist"] = macd_df["macd_hist"]

    df["volume_ma"] = sma(df["volume"], p.get("volume_ma", 20))

    st_df = supertrend(df["high"], df["low"], df["close"],
                       p.get("supertrend_period", 10),
                       p.get("supertrend_mult", 3.0))
    df["st"] = st_df["st"]
    df["st_direction"] = st_df["st_direction"]

    return df
