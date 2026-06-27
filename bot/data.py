"""
data.py — Data Layer
====================
Menarik data OHLCV dari exchange via CCXT, dengan penanganan paginasi.
Juga menyediakan generator data sintetis untuk uji coba offline (tanpa
koneksi exchange).
"""
from __future__ import annotations
import time
import pandas as pd
import numpy as np


def _to_df(ohlcv: list) -> pd.DataFrame:
    df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("timestamp")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.astype(float)


def fetch_ohlcv(exchange, symbol: str, timeframe: str, limit: int = 500) -> pd.DataFrame:
    """
    Ambil candle terbaru (untuk mode live/paper).
    `exchange` adalah instance ccxt yang sudah dibuat.
    """
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    return _to_df(ohlcv)


def fetch_ohlcv_history(exchange, symbol: str, timeframe: str,
                        since_ms: int, limit_per_call: int = 1000) -> pd.DataFrame:
    """
    Ambil data historis panjang dengan paginasi (untuk backtest).
    `since_ms` = timestamp mulai dalam milidetik.
    """
    all_rows: list = []
    tf_ms = exchange.parse_timeframe(timeframe) * 1000
    cursor = since_ms
    while True:
        batch = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=cursor,
                                     limit=limit_per_call)
        if not batch:
            break
        all_rows += batch
        cursor = batch[-1][0] + tf_ms
        if len(batch) < limit_per_call:
            break
        time.sleep(getattr(exchange, "rateLimit", 200) / 1000)  # hormati rate limit
    if not all_rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    return _to_df(all_rows)


def generate_synthetic_ohlcv(n: int = 3000, seed: int = 42,
                             start_price: float = 30000.0,
                             timeframe_minutes: int = 60,
                             drift: float | None = None,
                             volatility: float | None = None) -> pd.DataFrame:
    """
    Buat data OHLCV sintetis yang realistis (random walk + tren + volatilitas
    berubah) untuk menguji bot tanpa koneksi exchange.
    BUKAN data nyata — hanya untuk verifikasi alur kerja.

    drift / volatility: jika diisi, override pola 4-rezim default dengan
    satu rezim tunggal — berguna untuk training ML dengan variasi market.
    """
    rng = np.random.default_rng(seed)
    if drift is not None and volatility is not None:
        # Single-regime mode untuk variasi training
        drifts = np.full(n, drift)
        vol = volatility
    else:
        # Gabungan beberapa rezim: tren naik, sideways, tren turun, naik lagi
        drifts = np.concatenate([
            np.full(n // 4, 0.0008),    # uptrend
            np.full(n // 4, 0.0000),    # sideways
            np.full(n // 4, -0.0006),   # downtrend
            np.full(n - 3 * (n // 4), 0.0010),  # uptrend kuat
        ])
        vol = 0.012
    returns = drifts + rng.normal(0, vol, n)
    close = start_price * np.exp(np.cumsum(returns))

    # Bangun OHLC dari close
    high = close * (1 + np.abs(rng.normal(0, vol / 2, n)))
    low = close * (1 - np.abs(rng.normal(0, vol / 2, n)))
    open_ = np.concatenate([[start_price], close[:-1]])
    high = np.maximum.reduce([high, open_, close])
    low = np.minimum.reduce([low, open_, close])
    volume = rng.uniform(50, 500, n)

    idx = pd.date_range("2024-01-01", periods=n, freq=f"{timeframe_minutes}min", tz="UTC")
    df = pd.DataFrame({"open": open_, "high": high, "low": low,
                       "close": close, "volume": volume}, index=idx)
    df.index.name = "timestamp"
    return df
