"""
strategy.py — Strategy / Signal Engine
======================================
Strategi: SUPERTREND TREND-FOLLOWING (long-only, optimized)

Desain berdasarkan grid search pada 4 dataset sintetis berbeda:
  ST period=7, mult=3.0, ADX≥15, RSI 35–72, trail 2.5 ATR @ 2.0R breakeven

  TRIGGER ENTRY     : Supertrend baru berbalik BULLISH (direction -1 → 1)
                      Mendeteksi awal tren baru dengan lag minimal.

  KONFIRMASI (AND)  :
    1. ADX > adx_min        — tren cukup kuat, bukan sideways
    2. +DI > -DI            — arah dominan ke atas
    3. rsi_min < RSI < rsi_max — momentum sehat, belum overbought
    4. RSI naik (current > 2 bar lalu) — momentum sedang menguat

  EXIT              :
    - Supertrend berbalik BEARISH (direction 1 → -1)
    - RSI > rsi_exit (kelelahan momentum ekstrem)
"""
from __future__ import annotations
import pandas as pd

HOLD = 0
ENTER_LONG = 1
EXIT_LONG = -1


def generate_signals(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()
    s = cfg["signals"]

    # --- TRIGGER: supertrend flip bullish ---
    st_flip_up = (df["st_direction"] == 1) & (df["st_direction"].shift(1) == -1)

    # --- KONFIRMASI ---
    adx_ok = df["adx"] > s["adx_min"]
    di_ok = df["plus_di"] > df["minus_di"]
    momentum_ok = (df["rsi"] > s["rsi_min"]) & (df["rsi"] < s["rsi_max"])
    rsi_rising = df["rsi"] > df["rsi"].shift(2)   # momentum sedang menguat

    df["enter_long"] = st_flip_up & adx_ok & di_ok & momentum_ok & rsi_rising

    # --- EXIT ---
    st_flip_down = (df["st_direction"] == -1) & (df["st_direction"].shift(1) == 1)
    rsi_exit = df["rsi"] > s.get("rsi_exit", 78)
    df["exit_long"] = st_flip_down | rsi_exit

    df["signal"] = HOLD
    df.loc[df["enter_long"], "signal"] = ENTER_LONG
    df.loc[df["exit_long"], "signal"] = EXIT_LONG

    return df


def latest_signal(df: pd.DataFrame) -> dict:
    if len(df) < 3:
        return {"signal": HOLD, "reason": "data belum cukup"}

    row = df.iloc[-1]
    if bool(row["enter_long"]):
        sig, reason = ENTER_LONG, "supertrend flip bullish + semua konfirmasi"
    elif bool(row["exit_long"]):
        sig, reason = EXIT_LONG, "supertrend flip bearish / RSI overbought"
    else:
        trend = "bullish" if row["st_direction"] == 1 else "bearish"
        sig, reason = HOLD, f"supertrend {trend} — menunggu flip"

    return {
        "signal": sig,
        "reason": reason,
        "close": float(row["close"]),
        "atr": float(row["atr"]),
        "rsi": float(row["rsi"]),
        "adx": float(row["adx"]),
        "plus_di": float(row["plus_di"]),
        "minus_di": float(row["minus_di"]),
        "macd_hist": float(row["macd_hist"]),
        "st_direction": int(row["st_direction"]),
        "time": row.name,
    }
