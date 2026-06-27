"""
backtest.py — Backtesting Engine
================================
Simulasi JUJUR dengan fee, slippage, dan trailing stop:
  - Eksekusi di open candle BERIKUTNYA (anti look-ahead bias)
  - SL/TP dicek intrabar (high/low)
  - Trailing stop: setelah profit >= breakeven_r * risk, SL naik mengikuti high
  - Jika SL dan TP kena di bar yang sama, SL diutamakan (konservatif)
"""
from __future__ import annotations
from dataclasses import dataclass, field
import pandas as pd
import numpy as np

from .risk import RiskManager
from . import strategy as strat
from .ml_scorer import load_scorer, score_entry


@dataclass
class Trade:
    entry_time: object
    entry: float
    stop_loss: float
    take_profit: float
    size: float
    stop_distance: float = 0.0
    running_high: float = 0.0
    exit_time: object = None
    exit: float = None
    pnl: float = None
    exit_reason: str = None


@dataclass
class BacktestResult:
    trades: list = field(default_factory=list)
    equity_curve: pd.Series = None
    metrics: dict = field(default_factory=dict)


def run_backtest(df: pd.DataFrame, cfg: dict, use_ml: bool = False) -> BacktestResult:
    risk = RiskManager(cfg)
    fee = cfg["backtest"]["fee_rate"]
    slippage = cfg["backtest"]["slippage_rate"]
    capital = cfg["backtest"]["initial_capital"]

    equity = capital
    peak_equity = capital
    position: Trade | None = None
    trades: list[Trade] = []
    equity_points = []
    ml_rejected = 0

    # Load ML scorer sekali di awal (None jika belum dilatih)
    scorer = load_scorer() if use_ml else None

    cols = df[["open", "high", "low", "close", "atr", "enter_long", "exit_long"]].to_numpy()
    idx = df.index
    # kolom: 0 open, 1 high, 2 low, 3 close, 4 atr, 5 enter_long, 6 exit_long

    for i in range(len(df) - 1):
        equity_points.append((idx[i], equity))
        peak_equity = max(peak_equity, equity)

        nxt_open = cols[i + 1, 0]
        hi, lo = cols[i, 1], cols[i, 2]
        cur_atr = cols[i, 4]

        # --- Kelola posisi terbuka ---
        if position is not None:
            # Update trailing stop setelah profit mencapai breakeven_r * stop_distance
            if risk.trailing_stop_atr > 0 and position.stop_distance > 0:
                if hi > position.running_high:
                    position.running_high = hi
                profit_dist = position.running_high - position.entry
                if profit_dist >= risk.breakeven_r * position.stop_distance:
                    trail_sl = position.running_high - risk.trailing_stop_atr * cur_atr
                    # SL hanya boleh naik, minimal di breakeven
                    new_sl = max(position.entry, trail_sl)
                    position.stop_loss = max(position.stop_loss, new_sl)

            exit_price = None
            reason = None
            if lo <= position.stop_loss:
                exit_price = position.stop_loss * (1 - slippage)
                reason = "stop_loss"
            elif hi >= position.take_profit:
                exit_price = position.take_profit * (1 - slippage)
                reason = "take_profit"
            elif bool(cols[i, 6]):
                exit_price = nxt_open * (1 - slippage)
                reason = "signal_exit"

            if exit_price is not None:
                gross = (exit_price - position.entry) * position.size
                fees = (position.entry + exit_price) * position.size * fee
                pnl = gross - fees
                equity += pnl
                position.exit_time = idx[i] if reason != "signal_exit" else idx[i + 1]
                position.exit = exit_price
                position.pnl = pnl
                position.exit_reason = reason
                trades.append(position)
                position = None

        # --- Buka posisi baru ---
        if position is None and bool(cols[i, 5]):
            # ML filter: skip sinyal berkualitas rendah
            if scorer is not None:
                ml_prob = score_entry(df, i, scorer)
                if ml_prob < scorer['threshold']:
                    ml_rejected += 1
                    continue

            can, _ = risk.can_open(open_positions=0, equity=equity,
                                   peak_equity=peak_equity, day_start_equity=equity)
            if can:
                entry_price = nxt_open * (1 + slippage)
                atr_val = cur_atr
                plan = risk.build_plan(entry_price, atr_val, equity)
                if plan is not None and plan.position_size > 0:
                    position = Trade(
                        entry_time=idx[i + 1],
                        entry=entry_price,
                        stop_loss=plan.stop_loss,
                        take_profit=plan.take_profit,
                        size=plan.position_size,
                        stop_distance=plan.stop_distance,
                        running_high=entry_price,
                    )

    # Tutup posisi tersisa di harga close terakhir
    if position is not None:
        last_close = cols[-1, 3] * (1 - slippage)
        gross = (last_close - position.entry) * position.size
        fees = (position.entry + last_close) * position.size * fee
        position.pnl = gross - fees
        equity += position.pnl
        position.exit = last_close
        position.exit_time = idx[-1]
        position.exit_reason = "end_of_data"
        trades.append(position)

    equity_points.append((idx[-1], equity))
    eq = pd.Series(dict(equity_points))
    metrics = _compute_metrics(trades, eq, capital)
    metrics['ml_active'] = scorer is not None
    metrics['ml_rejected'] = ml_rejected
    return BacktestResult(trades=trades, equity_curve=eq, metrics=metrics)


def _compute_metrics(trades: list[Trade], equity: pd.Series, capital: float) -> dict:
    n = len(trades)
    if n == 0:
        return {"jumlah_trade": 0, "catatan": "tidak ada trade — longgarkan filter atau tambah data"}

    pnls = np.array([t.pnl for t in trades])
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    winrate = len(wins) / n

    avg_win = wins.mean() if len(wins) else 0.0
    avg_loss = losses.mean() if len(losses) else 0.0
    expectancy = pnls.mean()
    gross_profit = wins.sum()
    gross_loss = -losses.sum()
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    max_dd = drawdown.min()

    total_return = (equity.iloc[-1] - capital) / capital

    return {
        "jumlah_trade": n,
        "winrate": round(winrate, 4),
        "expectancy_per_trade": round(expectancy, 2),
        "profit_factor": round(profit_factor, 3),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "rata2_rr_realisasi": round(abs(avg_win / avg_loss), 2) if avg_loss != 0 else None,
        "total_return_pct": round(total_return * 100, 2),
        "modal_akhir": round(equity.iloc[-1], 2),
        "max_drawdown_pct": round(max_dd * 100, 2),
    }
