#!/usr/bin/env python3
"""
main.py — Entry point bot trading
=================================
Perintah:
  python main.py backtest              # backtest pakai data exchange (butuh koneksi)
  python main.py backtest --synthetic  # backtest pakai data sintetis (offline, untuk uji)
  python main.py run                    # jalankan loop trading (dry-run/live sesuai config)

ALUR AMAN: backtest --synthetic  ->  backtest (data nyata)  ->  run (dry_run=true)
           ->  baru pertimbangkan live (dry_run=false) dengan modal kecil.
"""
from __future__ import annotations
import argparse
import logging
import time
from datetime import datetime, timezone, timedelta

from bot.config import load_config, setup_logging, get_env
from bot import data as data_mod
from bot import indicators as ind
from bot import strategy as strat
from bot.risk import RiskManager
from bot.backtest import run_backtest
from bot.state import StateStore
from bot.execution import Executor

log = logging.getLogger("bot.main")


def _make_exchange(cfg):
    import ccxt
    klass = getattr(ccxt, cfg["exchange"]["name"])
    params = {"enableRateLimit": True}
    api_key, api_secret = get_env("API_KEY"), get_env("API_SECRET")
    if api_key and api_secret:
        params["apiKey"] = api_key
        params["secret"] = api_secret
    return klass(params)


def _prepare_df(df, cfg):
    df = ind.add_indicators(df, cfg["strategy"])
    df = strat.generate_signals(df, cfg["strategy"])
    return df.dropna()


def cmd_backtest(cfg, synthetic: bool):
    if synthetic:
        log.info("Mengambil data SINTETIS (offline) untuk uji alur...")
        df = data_mod.generate_synthetic_ohlcv(n=3000)
    else:
        ex = _make_exchange(cfg)
        since = int((datetime.now(timezone.utc)
                     - timedelta(days=cfg["backtest"]["history_days"])).timestamp() * 1000)
        log.info(f"Mengunduh data historis {cfg['exchange']['symbol']} "
                 f"{cfg['exchange']['timeframe']} ({cfg['backtest']['history_days']} hari)...")
        df = data_mod.fetch_ohlcv_history(ex, cfg["exchange"]["symbol"],
                                          cfg["exchange"]["timeframe"], since)
    log.info(f"Total {len(df)} candle.")
    df = _prepare_df(df, cfg)
    result = run_backtest(df, cfg)
    _print_report(result, cfg)
    return result


def _print_report(result, cfg):
    m = result.metrics
    print("\n" + "=" * 56)
    print(" HASIL BACKTEST")
    print("=" * 56)
    if m.get("jumlah_trade", 0) == 0:
        print("  Tidak ada trade.", m.get("catatan", ""))
        return
    rows = [
        ("Jumlah trade", m["jumlah_trade"]),
        ("Winrate", f"{m['winrate']*100:.1f}%"),
        ("Expectancy / trade", f"{m['expectancy_per_trade']:.2f}"),
        ("Profit factor", m["profit_factor"]),
        ("Rata2 menang", m["avg_win"]),
        ("Rata2 kalah", m["avg_loss"]),
        ("R:R realisasi", m["rata2_rr_realisasi"]),
        ("Total return", f"{m['total_return_pct']:.2f}%"),
        ("Modal akhir", m["modal_akhir"]),
        ("Max drawdown", f"{m['max_drawdown_pct']:.2f}%"),
    ]
    for k, v in rows:
        print(f"  {k:<22}: {v}")
    print("=" * 56)
    # Interpretasi otomatis (mendidik, bukan jaminan)
    print(" CATATAN PENILAIAN:")
    if m["jumlah_trade"] < 30:
        print("  ! Jumlah trade <30: terlalu sedikit untuk signifikan secara statistik.")
    if m["profit_factor"] != float("inf") and m["profit_factor"] < 1.2:
        print("  ! Profit factor rendah: edge lemah / tidak ada.")
    if m["expectancy_per_trade"] <= 0:
        print("  ! Expectancy <= 0: strategi RUGI rata-rata. Jangan dilive-kan.")
    else:
        print("  - Expectancy positif pada data ini. Lanjut walk-forward & paper trading.")
    print("  > Ingat: hasil bagus di backtest BUKAN jaminan masa depan (overfitting).")
    print()


def cmd_run(cfg):
    dry = cfg["mode"]["dry_run"]
    if not dry:
        log.warning("=" * 50)
        log.warning("MODE LIVE AKTIF — UANG SUNGGUHAN DIPERTARUHKAN.")
        log.warning("Pastikan API key tanpa izin withdrawal & modal kecil.")
        log.warning("=" * 50)
    ex = _make_exchange(cfg)
    store = StateStore(cfg["logging"]["state_db"])
    risk = RiskManager(cfg)
    execu = Executor(ex, cfg["exchange"]["symbol"], dry_run=dry)

    # Inisialisasi equity meta
    capital = cfg["backtest"]["initial_capital"]
    if store.get_meta("peak_equity") is None:
        store.set_meta("peak_equity", capital)
        store.set_meta("equity", capital)

    symbol = cfg["exchange"]["symbol"]
    tf = cfg["exchange"]["timeframe"]
    log.info(f"Bot mulai. dry_run={dry} | {symbol} {tf}")

    try:
        while True:
            try:
                df = data_mod.fetch_ohlcv(ex, symbol, tf, limit=400)
                df = _prepare_df(df, cfg)
                sig = strat.latest_signal(df)
                equity = store.get_meta("equity", capital)
                peak = store.get_meta("peak_equity", capital)
                open_pos = store.get_open_positions(symbol)

                log.info(f"Sinyal={sig['signal']} ({sig['reason']}) | "
                         f"close={sig.get('close')} rsi={sig.get('rsi',0):.1f} "
                         f"adx={sig.get('adx',0):.1f} | posisi_terbuka={len(open_pos)}")

                # Exit dulu bila ada sinyal exit & posisi terbuka
                if sig["signal"] == strat.EXIT_LONG and open_pos:
                    for p in open_pos:
                        execu.market_sell(p["size"], sig["close"])
                        pnl = (sig["close"] - p["entry"]) * p["size"]
                        store.close_position(p["id"], sig["close"], pnl, "signal_exit")
                        store.set_meta("equity", equity + pnl)
                        store.set_meta("peak_equity", max(peak, equity + pnl))

                # Entry bila ada sinyal & belum ada posisi
                elif sig["signal"] == strat.ENTER_LONG and not open_pos:
                    can, why = risk.can_open(len(open_pos), equity, peak, peak)
                    if can:
                        plan = risk.build_plan(sig["close"], sig["atr"], equity)
                        if plan and plan.position_size > 0:
                            execu.market_buy(plan.position_size, sig["close"])
                            execu.place_protective_orders(plan.position_size,
                                                          plan.stop_loss, plan.take_profit)
                            store.open_position(symbol, "long", plan.position_size,
                                                sig["close"], plan.stop_loss, plan.take_profit)
                            log.info(f"BUKA LONG size={plan.position_size:.6f} "
                                     f"SL={plan.stop_loss:.2f} TP={plan.take_profit:.2f}")
                    else:
                        log.warning(f"Entry ditolak risk manager: {why}")

            except Exception as e:
                log.error(f"Error siklus (fail-safe: tidak trade): {e}")

            time.sleep(cfg["mode"]["loop_seconds"])
    except KeyboardInterrupt:
        log.info("Dihentikan oleh pengguna.")
    finally:
        store.close()


def main():
    parser = argparse.ArgumentParser(description="Bot trading (blueprint-based)")
    sub = parser.add_subparsers(dest="command", required=True)
    bt = sub.add_parser("backtest", help="jalankan backtest")
    bt.add_argument("--synthetic", action="store_true", help="pakai data sintetis offline")
    sub.add_parser("run", help="jalankan loop trading (dry-run/live sesuai config)")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg["logging"]["level"])

    if args.command == "backtest":
        cmd_backtest(cfg, synthetic=args.synthetic)
    elif args.command == "run":
        cmd_run(cfg)


if __name__ == "__main__":
    main()
