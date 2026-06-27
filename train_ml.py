"""
train_ml.py — Training Script XGBoost Entry Scorer
====================================================
Jalankan: python train_ml.py

Flow:
  1. Generate 12 dataset sintetis (seed berbeda) → variasi pasar
  2. Jalankan backtest di setiap dataset (tanpa ML filter)
  3. Kumpulkan semua entry + outcome (profit/loss)
  4. Gabungkan semua data
  5. Latih XGBoost dengan TimeSeriesSplit CV
  6. Simpan model ke ml_model.pkl
  7. Tampilkan laporan performa

Estimasi waktu: 20–60 detik
"""
from __future__ import annotations
import os
import sys
import time
import numpy as np

# Pastikan bisa import dari folder bot/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bot.config import load_config
from bot import data as data_mod
from bot import indicators as ind
from bot import strategy as strat
from bot.backtest import run_backtest
from bot.ml_scorer import build_training_data, train_model, model_info

HERE = os.path.dirname(os.path.abspath(__file__))
CFG  = load_config(os.path.join(HERE, 'config.yaml'))

# ──────────────────────────────────────────────
#  Konfigurasi Training
# ──────────────────────────────────────────────
SEEDS  = [42, 7, 13, 99, 21, 55, 101, 8, 33, 77, 4, 66]  # 12 dataset
N_BARS = 3000    # Candle per dataset (~125 hari di timeframe 1H)
THRESHOLD = 0.55  # Masuk jika prob >= threshold

# Variasi pasar: kombinasi trend/volatility berbeda
MARKET_CONFIGS = [
    dict(drift=0.0003, vol=0.012),   # Uptrend moderat
    dict(drift=0.0005, vol=0.018),   # Uptrend kuat + volatile
    dict(drift=0.0001, vol=0.010),   # Sideways lemah
    dict(drift=-0.0001, vol=0.015),  # Downtrend ringan
    dict(drift=0.0002, vol=0.020),   # Uptrend + sangat volatile
    dict(drift=0.0004, vol=0.013),   # Uptrend steady
    dict(drift=0.0000, vol=0.014),   # Sideways
    dict(drift=0.0003, vol=0.016),   # Uptrend moderate
    dict(drift=-0.0002, vol=0.012),  # Downtrend
    dict(drift=0.0006, vol=0.022),   # Bull run volatile
    dict(drift=0.0001, vol=0.009),   # Calm uptrend
    dict(drift=0.0002, vol=0.017),   # Mixed
]


def prep(df):
    df = ind.add_indicators(df, CFG['strategy'])
    df = strat.generate_signals(df, CFG['strategy'])
    return df.dropna()


def run_one(seed: int, mkt: dict) -> tuple:
    """Generate data → backtest → return (df, trades)."""
    df_raw = data_mod.generate_synthetic_ohlcv(
        n=N_BARS, seed=seed,
        start_price=30000,
        timeframe_minutes=60,
        drift=mkt.get('drift', 0.0003),
        volatility=mkt.get('vol', 0.014),
    )
    df = prep(df_raw)
    if len(df) < 100:
        return None, []
    bt = run_backtest(df, CFG)
    return df, bt.trades


def main():
    t0 = time.time()
    print('='*55)
    print(' XGBoost Entry Scorer — Training Pipeline')
    print('='*55)
    print(f'Dataset    : {len(SEEDS)} varian sintetis × {N_BARS} bar')
    print(f'Threshold  : {THRESHOLD}')
    print()

    all_X, all_y = [], []
    total_trades = 0
    total_signals = 0

    for i, (seed, mkt) in enumerate(zip(SEEDS, MARKET_CONFIGS)):
        df, trades = run_one(seed, mkt)
        if df is None or len(trades) == 0:
            print(f'  [{i+1:2d}/{len(SEEDS)}] seed={seed:3d}  → tidak ada trade, skip')
            continue

        X, y, _ = build_training_data(df, trades)
        if len(X) == 0:
            print(f'  [{i+1:2d}/{len(SEEDS)}] seed={seed:3d}  → fitur kosong, skip')
            continue

        wins = int(y.sum())
        print(f'  [{i+1:2d}/{len(SEEDS)}] seed={seed:3d}  trades={len(trades):3d}  '
              f'sampel={len(X):3d}  WR={wins/len(y)*100:.0f}%  '
              f'drift={mkt["drift"]:+.4f}  vol={mkt["vol"]:.3f}')

        all_X.append(X)
        all_y.append(y)
        total_trades += len(trades)
        total_signals += len(X)

    if not all_X:
        print('\n✗ Tidak ada data yang bisa digunakan untuk training.')
        sys.exit(1)

    X_combined = np.vstack(all_X)
    y_combined = np.hstack(all_y)

    print()
    print(f'Total sampel   : {len(X_combined)}')
    print(f'Total trades   : {total_trades}')
    print(f'Win rate raw   : {y_combined.mean()*100:.1f}%')
    print(f'Class balance  : {int(y_combined.sum())} menang / {int(len(y_combined)-y_combined.sum())} kalah')
    print()
    print('Melatih model XGBoost ...')

    result = train_model(X_combined, y_combined, threshold=THRESHOLD)

    if 'error' in result:
        print(f'\n✗ ERROR: {result["error"]}')
        sys.exit(1)

    elapsed = time.time() - t0
    print()
    print('='*55)
    print(' HASIL TRAINING')
    print('='*55)
    print(f'Sampel training     : {result["samples_total"]}')
    print(f'Win rate sebelum ML : {result["raw_win_rate_pct"]}%')
    print(f'Win rate setelah ML : {result["filtered_win_rate_pct"]}%  '
          f'(+{result["filtered_win_rate_pct"]-result["raw_win_rate_pct"]:.1f}%)')
    print(f'Sinyal dibuang      : {result["signals_rejected_pct"]}%  '
          f'(lebih sedikit trade, tapi lebih berkualitas)')
    print(f'Trade yang lolos    : {result["filtered_trade_count"]} / {result["samples_total"]}')
    print()
    print(f'CV AUC (time-series): {result["cv_auc"]:.3f}  '
          f'(>0.55 = model berguna, >0.65 = model baik)')
    print(f'CV Accuracy         : {result["cv_accuracy"]*100:.1f}%')
    print()
    print('Fitur terpenting:')
    for fname, imp in result['top_features'].items():
        bar = '#' * int(imp * 50)
        print(f'  {fname:<22} {bar}  {imp:.4f}')
    print()
    print(f'✓ Model disimpan di : {result["model_path"]}')
    print(f'✓ Selesai dalam     : {elapsed:.1f} detik')
    print()
    print('Langkah selanjutnya:')
    print('  1. Restart dashboard_server.py')
    print('  2. ML filter akan otomatis aktif di backtest')
    print('  3. Lihat perubahan metrik di dashboard')


if __name__ == '__main__':
    main()
