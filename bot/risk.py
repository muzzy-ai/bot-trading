"""
risk.py — Risk Manager
======================
Position sizing, SL/TP adaptif, trailing stop, circuit breaker.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class TradePlan:
    entry: float
    stop_loss: float
    take_profit: float
    position_size: float
    risk_amount: float
    rr_ratio: float
    stop_distance: float       # jarak risiko (entry - SL), dipakai trailing stop


class RiskManager:
    def __init__(self, cfg: dict):
        r = cfg["risk"]
        self.risk_per_trade = r["risk_per_trade"]
        self.atr_sl_mult = r["atr_stop_multiplier"]
        self.rr_ratio = r["risk_reward_ratio"]
        self.max_daily_drawdown = r["max_daily_drawdown"]
        self.max_total_drawdown = r["max_total_drawdown"]
        self.max_open_positions = r["max_open_positions"]
        self.trailing_stop_atr = r.get("trailing_stop_atr", 0.0)
        self.breakeven_r = r.get("breakeven_r", 1.0)

    def build_plan(self, entry: float, atr: float, capital: float) -> TradePlan | None:
        if atr <= 0 or entry <= 0 or capital <= 0:
            return None

        stop_distance = self.atr_sl_mult * atr
        stop_loss = entry - stop_distance
        if stop_loss <= 0:
            return None

        take_profit = entry + stop_distance * self.rr_ratio
        risk_amount = capital * self.risk_per_trade
        position_size = risk_amount / stop_distance

        return TradePlan(
            entry=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size=position_size,
            risk_amount=risk_amount,
            rr_ratio=self.rr_ratio,
            stop_distance=stop_distance,
        )

    def can_open(self, open_positions: int, equity: float, peak_equity: float,
                 day_start_equity: float) -> tuple[bool, str]:
        if open_positions >= self.max_open_positions:
            return False, "max_open_positions tercapai"

        total_dd = 1 - (equity / peak_equity) if peak_equity > 0 else 0
        if total_dd >= self.max_total_drawdown:
            return False, f"CIRCUIT BREAKER total drawdown {total_dd:.1%}"

        daily_dd = 1 - (equity / day_start_equity) if day_start_equity > 0 else 0
        if daily_dd >= self.max_daily_drawdown:
            return False, f"CIRCUIT BREAKER daily drawdown {daily_dd:.1%}"

        return True, "ok"
