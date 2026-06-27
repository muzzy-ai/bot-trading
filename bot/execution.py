"""
execution.py — Execution / Order Management
===========================================
Menerjemahkan keputusan strategi+risk menjadi order.

DUA MODE:
  - dry_run = True  (DEFAULT): paper trading. TIDAK ada uang riil. Order hanya
    dicatat/disimulasikan. Selalu mulai dari sini.
  - dry_run = False : live. Mengirim order sungguhan ke exchange.

PRINSIP KEAMANAN (lihat blueprint):
  - Default fail-safe: jika ragu/error -> JANGAN trade.
  - API key WAJIB tanpa izin withdrawal (atur di sisi exchange).
  - Modul ini paling rawan bug; dibuat defensif & banyak logging.
"""
from __future__ import annotations
import logging

log = logging.getLogger("bot.execution")


class Executor:
    def __init__(self, exchange, symbol: str, dry_run: bool = True):
        self.exchange = exchange       # instance ccxt (boleh None saat murni paper)
        self.symbol = symbol
        self.dry_run = dry_run

    def market_buy(self, size: float, price_hint: float) -> dict:
        if self.dry_run:
            log.info(f"[DRY-RUN] BUY {size:.6f} {self.symbol} @~{price_hint:.2f}")
            return {"status": "simulated", "side": "buy", "size": size, "price": price_hint}
        # --- LIVE ---
        try:
            order = self.exchange.create_market_buy_order(self.symbol, size)
            log.info(f"[LIVE] BUY order terkirim: {order.get('id')}")
            return {"status": "live", "order": order}
        except Exception as e:
            log.error(f"[LIVE] gagal BUY: {e}")
            return {"status": "error", "error": str(e)}

    def market_sell(self, size: float, price_hint: float) -> dict:
        if self.dry_run:
            log.info(f"[DRY-RUN] SELL {size:.6f} {self.symbol} @~{price_hint:.2f}")
            return {"status": "simulated", "side": "sell", "size": size, "price": price_hint}
        try:
            order = self.exchange.create_market_sell_order(self.symbol, size)
            log.info(f"[LIVE] SELL order terkirim: {order.get('id')}")
            return {"status": "live", "order": order}
        except Exception as e:
            log.error(f"[LIVE] gagal SELL: {e}")
            return {"status": "error", "error": str(e)}

    def place_protective_orders(self, size: float, stop_loss: float, take_profit: float) -> dict:
        """
        CATATAN: Implementasi SL/TP di exchange bervariasi (OCO, stop-limit, dll).
        Di mode dry-run kita hanya catat; di live Anda perlu menyesuaikan ke
        endpoint exchange Anda. Sengaja dibiarkan eksplisit agar Anda sadar
        menyetelnya sebelum live.
        """
        if self.dry_run:
            log.info(f"[DRY-RUN] Pasang SL={stop_loss:.2f} TP={take_profit:.2f} size={size:.6f}")
            return {"status": "simulated", "stop_loss": stop_loss, "take_profit": take_profit}
        log.warning("[LIVE] place_protective_orders BELUM diimplementasikan untuk exchange Anda. "
                    "Sesuaikan sebelum live trading.")
        return {"status": "not_implemented"}
