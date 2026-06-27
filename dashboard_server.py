#!/usr/bin/env python3
"""
dashboard_server.py — Backend dashboard
=======================================
Menyajikan dashboard.html dan API JSON berisi data bot SUNGGUHAN:
  - status (pair, timeframe, mode dry-run/live)
  - KPI (ekuitas, return, winrate, profit factor, max drawdown)
  - kurva ekuitas
  - sinyal terkini (Filter/Trigger/Confirm) + indikator
  - posisi terbuka & riwayat trade (dari SQLite state)

Cara pakai:
  pip install flask
  python dashboard_server.py
  buka http://localhost:8000

Jika bot belum pernah jalan, backend otomatis menjalankan backtest singkat
(data sintetis bila offline, atau data exchange bila tersedia) supaya dashboard
tetap berisi. Begitu bot live/paper menulis ke state DB, angkanya jadi nyata.
"""
from __future__ import annotations
import os
import yaml
from flask import Flask, jsonify, send_from_directory, request

from bot.config import load_config
from bot import data as data_mod
from bot import indicators as ind
from bot import strategy as strat
from bot.backtest import run_backtest
from bot.state import StateStore
from bot.ml_scorer import build_training_data, train_model, model_info

app = Flask(__name__)
HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "config.yaml")
CFG = load_config(CONFIG_PATH)

ADMIN_WALLET = "0x17627159a1de8cf148f7c6f7744bbd4697c0bf7b"


def _prep(df):
    df = ind.add_indicators(df, CFG["strategy"])
    df = strat.generate_signals(df, CFG["strategy"])
    return df.dropna()


def _load_market(online: bool):
    """Ambil data: exchange bila online & dikonfigurasi, jika gagal -> sintetis."""
    if online:
        try:
            import ccxt
            from datetime import datetime, timezone, timedelta
            ex = getattr(ccxt, CFG["exchange"]["name"])({"enableRateLimit": True})
            since = int((datetime.now(timezone.utc)
                         - timedelta(days=CFG["backtest"]["history_days"])).timestamp() * 1000)
            df = data_mod.fetch_ohlcv_history(ex, CFG["exchange"]["symbol"],
                                              CFG["exchange"]["timeframe"], since)
            if len(df) > 250:
                return _prep(df)
        except Exception as e:
            app.logger.warning(f"Gagal ambil data exchange ({e}); pakai data sintetis.")
    return _prep(data_mod.generate_synthetic_ohlcv(n=2500, seed=42,
                 start_price=30000, timeframe_minutes=60))


def build_state():
    online = bool(os.environ.get("USE_LIVE_DATA"))
    df = _load_market(online)
    bt = run_backtest(df, CFG, use_ml=False)
    m = bt.metrics
    last = df.iloc[-1]

    # --- equity curve (resample agar ringkas) ---
    eq = bt.equity_curve
    step = max(1, len(eq) // 120)
    equity = [round(float(v), 2) for v in eq.values[::step]]

    # --- signal pipeline dari kondisi candle terakhir ---
    s = CFG["strategy"]["signals"]
    st_bull = bool(last.get("st_direction", 1) == 1)
    adx_ok = bool(last["adx"] > s["adx_min"])
    di_ok = bool(last["plus_di"] > last["minus_di"])
    mom = bool(s["rsi_min"] < last["rsi"] < s["rsi_max"])
    macd_bull = bool(last.get("macd_hist", 0) > 0)
    stages = [
        {"code": "ST", "name": "Supertrend · Arah", "pass": st_bull,
         "detail": f"Supertrend {'BULLISH ↑' if st_bull else 'BEARISH ↓'} · "
                   f"ADX {last['adx']:.1f} {'✓' if adx_ok else '✗'}"},
        {"code": "DI", "name": "DI · Direksional", "pass": di_ok,
         "detail": f"+DI {last['plus_di']:.1f} {'>' if di_ok else '<'} -DI {last['minus_di']:.1f}"},
        {"code": "M", "name": "Momentum · RSI+MACD", "pass": mom and macd_bull,
         "detail": f"RSI {last['rsi']:.1f} · MACD hist {last.get('macd_hist',0):.1f} "
                   f"({'pos' if macd_bull else 'neg'})"},
    ]
    all_pass = st_bull and adx_ok and di_ok and mom

    # --- posisi & trade dari state DB ---
    positions, trades = [], []
    try:
        store = StateStore(os.path.join(HERE, CFG["logging"]["state_db"]))
        for p in store.get_open_positions():
            cur = float(last["close"])
            pnl = (cur - p["entry"]) * p["size"]
            positions.append({"sym": p["symbol"], "side": p["side"], "entry": p["entry"],
                              "sl": p["stop_loss"], "tp": p["take_profit"], "price": cur,
                              "pnl": round(pnl, 2),
                              "pnl_pct": round((cur / p["entry"] - 1) * 100, 2)})
        rows = store.conn.execute(
            "SELECT * FROM trades ORDER BY id DESC LIMIT 8").fetchall()
        for t in rows:
            risk = abs(t["entry"] - 0) or 1
            trades.append({"time": (t["closed_at"] or "")[11:16],
                           "side": t["side"], "r": f"{t['pnl']/max(abs(t['pnl']),1):+.1f}",
                           "reason": t["reason"] or "-", "pnl": round(t["pnl"], 2)})
        store.close()
    except Exception as e:
        app.logger.warning(f"State DB belum ada / kosong: {e}")

    # fallback: kalau belum ada trade tersimpan, tampilkan dari backtest
    if not trades:
        for tr in bt.trades[-8:][::-1]:
            r = (tr.exit - tr.entry) / (tr.entry - tr.stop_loss) if tr.stop_loss else 0
            trades.append({"time": str(tr.exit_time)[11:16], "side": "long",
                           "r": f"{r:+.1f}", "reason": tr.exit_reason or "-",
                           "pnl": round(tr.pnl, 2)})

    ml_inf = model_info()

    return {
        "ml": ml_inf,
        "status": {
            "running": True, "dry_run": CFG["mode"]["dry_run"],
            "pair": CFG["exchange"]["symbol"], "tf": CFG["exchange"]["timeframe"].upper(),
            "price": round(float(last["close"]), 2),
            "change_pct": round(float((last["close"]/df.iloc[-2]["close"]-1)*100), 2),
        },
        "kpis": {
            "equity": m["modal_akhir"], "initial": CFG["backtest"]["initial_capital"],
            "total_return": m["total_return_pct"], "win_rate": m["winrate"]*100,
            "profit_factor": m["profit_factor"] if m["profit_factor"] != float("inf") else 99,
            "open_pnl": sum(p["pnl"] for p in positions),
            "max_dd": m["max_drawdown_pct"], "trades": m["jumlah_trade"],
            "ml_active": m.get("ml_active", False),
            "ml_rejected": m.get("ml_rejected", 0),
        },
        "equity": equity,
        "signal": {
            "rsi": round(float(last["rsi"]), 1), "adx": round(float(last["adx"]), 1),
            "ema_fast": round(float(last["ema_fast"]), 1),
            "ema_slow": round(float(last["ema_slow"]), 1),
            "ema_trend": round(float(last["ema_trend"]), 1),
            "close": round(float(last["close"]), 1),
            "macd_hist": round(float(last.get("macd_hist", 0)), 2),
            "plus_di": round(float(last["plus_di"]), 1),
            "minus_di": round(float(last["minus_di"]), 1),
            "st_direction": int(last.get("st_direction", 1)),
            "stages": stages,
            "verdict": "ENTER LONG" if all_pass else ("MENUNGGU" if not positions else "HOLD POSISI"),
            "position": f"{len(positions)} OPEN",
        },
        "positions": positions,
        "trades": trades,
    }


def _clean(obj):
    """Konversi tipe numpy -> Python native agar aman di-JSON-kan."""
    import numpy as np
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


@app.route("/api/state")
def api_state():
    return jsonify(_clean(build_state()))


@app.route("/api/ml/status")
def ml_status():
    return jsonify(_clean(model_info()))


@app.route("/api/ml/train", methods=["POST"])
def ml_train():
    global CFG
    wallet = request.headers.get("X-Wallet-Address", "").lower().strip()
    if wallet != ADMIN_WALLET.lower():
        return jsonify({"error": "Akses ditolak"}), 403

    body = request.get_json(force=True) or {}
    threshold = float(body.get("threshold", 0.55))
    n_seeds = int(body.get("n_seeds", 12))

    SEEDS = [42, 7, 13, 99, 21, 55, 101, 8, 33, 77, 4, 66][:n_seeds]
    MKTS  = [
        dict(drift=0.0003, vol=0.012), dict(drift=0.0005, vol=0.018),
        dict(drift=0.0001, vol=0.010), dict(drift=-0.0001, vol=0.015),
        dict(drift=0.0002, vol=0.020), dict(drift=0.0004, vol=0.013),
        dict(drift=0.0000, vol=0.014), dict(drift=0.0003, vol=0.016),
        dict(drift=-0.0002, vol=0.012), dict(drift=0.0006, vol=0.022),
        dict(drift=0.0001, vol=0.009), dict(drift=0.0002, vol=0.017),
    ][:n_seeds]

    import numpy as np
    all_X, all_y = [], []
    dataset_stats = []

    for seed, mkt in zip(SEEDS, MKTS):
        try:
            df_raw = data_mod.generate_synthetic_ohlcv(
                n=3000, seed=seed, start_price=30000, timeframe_minutes=60,
                drift=mkt['drift'], volatility=mkt['vol']
            )
            df = ind.add_indicators(df_raw, CFG['strategy'])
            df = strat.generate_signals(df, CFG['strategy'])
            df = df.dropna()
            if len(df) < 100:
                continue
            bt = run_backtest(df, CFG, use_ml=False)  # Training tanpa ML filter
            if not bt.trades:
                continue
            X, y, _ = build_training_data(df, bt.trades)
            if len(X) == 0:
                continue
            all_X.append(X)
            all_y.append(y)
            dataset_stats.append({'seed': seed, 'trades': len(bt.trades), 'samples': len(X)})
        except Exception as e:
            app.logger.warning(f"Training dataset seed={seed} error: {e}")
            continue

    if not all_X:
        return jsonify({"error": "Tidak ada data training yang berhasil dikumpulkan"}), 500

    X_combined = np.vstack(all_X)
    y_combined = np.hstack(all_y)

    result = train_model(X_combined, y_combined, threshold=threshold)
    if 'error' in result:
        return jsonify(result), 500

    result['dataset_stats'] = dataset_stats
    return jsonify(_clean(result))


@app.route("/api/config", methods=["GET"])
def get_config():
    ind_ = CFG["strategy"]["indicators"]
    sig  = CFG["strategy"]["signals"]
    rsk  = CFG["risk"]
    return jsonify({
        "strategy": {
            "supertrend_period": ind_.get("supertrend_period", 7),
            "supertrend_mult":   ind_.get("supertrend_mult", 3.0),
            "adx_min":  sig.get("adx_min", 15),
            "rsi_min":  sig.get("rsi_min", 35),
            "rsi_max":  sig.get("rsi_max", 72),
            "rsi_exit": sig.get("rsi_exit", 78),
        },
        "risk": {
            "risk_per_trade":       rsk.get("risk_per_trade", 0.02),
            "atr_stop_multiplier":  rsk.get("atr_stop_multiplier", 2.0),
            "risk_reward_ratio":    rsk.get("risk_reward_ratio", 3.0),
            "trailing_stop_atr":    rsk.get("trailing_stop_atr", 2.5),
            "breakeven_r":          rsk.get("breakeven_r", 2.0),
            "max_daily_drawdown":   rsk.get("max_daily_drawdown", 0.06),
            "max_total_drawdown":   rsk.get("max_total_drawdown", 0.25),
            "max_open_positions":   rsk.get("max_open_positions", 1),
        },
    })


@app.route("/api/config", methods=["POST"])
def update_config():
    global CFG
    wallet = request.headers.get("X-Wallet-Address", "").lower().strip()
    if wallet != ADMIN_WALLET.lower():
        return jsonify({"error": "Akses ditolak: wallet bukan admin"}), 403

    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "Body JSON kosong"}), 400

    # Validasi & terapkan
    ind_ = CFG["strategy"]["indicators"]
    sig  = CFG["strategy"]["signals"]
    rsk  = CFG["risk"]

    def clamp(v, lo, hi): return max(lo, min(hi, v))

    s = data.get("strategy", {})
    if "supertrend_period" in s: ind_["supertrend_period"] = int(clamp(s["supertrend_period"], 3, 30))
    if "supertrend_mult"   in s: ind_["supertrend_mult"]   = round(float(clamp(s["supertrend_mult"], 1.0, 6.0)), 1)
    if "adx_min"  in s: sig["adx_min"]  = int(clamp(s["adx_min"], 5, 40))
    if "rsi_min"  in s: sig["rsi_min"]  = int(clamp(s["rsi_min"], 20, 55))
    if "rsi_max"  in s: sig["rsi_max"]  = int(clamp(s["rsi_max"], 55, 85))
    if "rsi_exit" in s: sig["rsi_exit"] = int(clamp(s["rsi_exit"], 65, 95))

    r = data.get("risk", {})
    if "risk_per_trade"      in r: rsk["risk_per_trade"]      = round(float(clamp(r["risk_per_trade"], 0.005, 0.05)), 4)
    if "atr_stop_multiplier" in r: rsk["atr_stop_multiplier"] = round(float(clamp(r["atr_stop_multiplier"], 0.5, 5.0)), 1)
    if "risk_reward_ratio"   in r: rsk["risk_reward_ratio"]   = round(float(clamp(r["risk_reward_ratio"], 1.0, 6.0)), 1)
    if "trailing_stop_atr"   in r: rsk["trailing_stop_atr"]   = round(float(clamp(r["trailing_stop_atr"], 0.5, 5.0)), 1)
    if "breakeven_r"         in r: rsk["breakeven_r"]         = round(float(clamp(r["breakeven_r"], 0.5, 4.0)), 1)
    if "max_daily_drawdown"  in r: rsk["max_daily_drawdown"]  = round(float(clamp(r["max_daily_drawdown"], 0.01, 0.20)), 3)
    if "max_total_drawdown"  in r: rsk["max_total_drawdown"]  = round(float(clamp(r["max_total_drawdown"], 0.05, 0.50)), 3)
    if "max_open_positions"  in r: rsk["max_open_positions"]  = int(clamp(r["max_open_positions"], 1, 5))

    # Tulis ke file
    with open(CONFIG_PATH, "w") as f:
        yaml.dump(CFG, f, default_flow_style=False, allow_unicode=True)

    return jsonify({"ok": True, "config": get_config().get_json()})


@app.route("/")
def index():
    return send_from_directory(HERE, "dashboard.html")


if __name__ == "__main__":
    print("Dashboard: http://localhost:8000  (Ctrl+C untuk berhenti)")
    app.run(host="0.0.0.0", port=8000, debug=False)
