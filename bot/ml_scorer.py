"""
ml_scorer.py — XGBoost Entry Quality Scorer
============================================
Layer ML di atas strategi Supertrend yang sudah ada.
Tidak mengganti sinyal — hanya menyaring mana yang berkualitas tinggi.

Flow:
  Sinyal masuk (Supertrend flip + ADX + RSI)
       ↓
  Ekstrak 16 fitur teknikal
       ↓
  XGBoost prediksi prob(trade_menang)
       ↓
  Jika prob >= threshold → MASUK
  Jika prob <  threshold → SKIP (sinyal lemah)
"""
from __future__ import annotations
import os
import pickle
import numpy as np
import pandas as pd

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'ml_model.pkl')
FEATURE_NAMES = [
    'rsi', 'adx', 'di_spread', 'macd_hist',
    'atr_ratio', 'vol_ratio',
    'ema200_dist_pct', 'ema50_dist_pct',
    'st_streak', 'rsi_momentum_5', 'price_momentum_5',
    'rsi_vs_mid', 'adx_momentum_3',
    'volatility_regime', 'session', 'close_vs_open_pct',
]


# ─────────────────────────────────────────────
#  Feature Extraction
# ─────────────────────────────────────────────

def extract_features(df: pd.DataFrame, idx: int) -> np.ndarray | None:
    """
    Ekstrak vektor fitur untuk bar ke-idx.
    Hanya menggunakan data s.d. idx (no look-ahead).
    Return None jika ada NaN kritis.
    """
    if idx < 30:
        return None

    row = df.iloc[idx]
    window = df.iloc[max(0, idx - 20): idx + 1]

    try:
        rsi      = float(row['rsi'])
        adx      = float(row['adx'])
        plus_di  = float(row['plus_di'])
        minus_di = float(row['minus_di'])
        macd_h   = float(row.get('macd_hist', 0))
        close    = float(row['close'])
        open_    = float(row['open'])
        atr      = float(row['atr'])
        ema200   = float(row['ema_trend'])
        ema50    = float(row['ema_slow'])
        st_dir   = float(row['st_direction'])
        volume   = float(row['volume'])

        # ATR ratio: apakah volatilitas saat ini di atas/bawah rata-rata?
        atr_mean = float(window['atr'].mean())
        atr_ratio = atr / atr_mean if atr_mean > 0 else 1.0

        # Volume ratio
        vol_mean = float(window['volume'].mean())
        vol_ratio = volume / vol_mean if vol_mean > 0 else 1.0

        # Jarak harga ke EMA (%)
        ema200_dist = (close - ema200) / ema200 * 100 if ema200 > 0 else 0.0
        ema50_dist  = (close - ema50)  / ema50  * 100 if ema50  > 0 else 0.0

        # Berapa lama supertrend di arah saat ini
        st_streak = 0
        for d in reversed(window['st_direction'].values):
            if d == st_dir:
                st_streak += 1
            else:
                break

        # RSI momentum (perubahan RSI 5 bar)
        rsi_5ago = float(df['rsi'].iloc[max(0, idx - 5)])
        rsi_momentum = rsi - rsi_5ago

        # Price momentum 5 bar
        close_5ago = float(df['close'].iloc[max(0, idx - 5)])
        price_momentum = (close - close_5ago) / close_5ago * 100 if close_5ago > 0 else 0.0

        # RSI vs midpoint (50)
        rsi_vs_mid = rsi - 50.0

        # ADX momentum (perubahan 3 bar)
        adx_3ago = float(df['adx'].iloc[max(0, idx - 3)])
        adx_momentum = adx - adx_3ago

        # Volatility regime: 0=low, 1=normal, 2=high (berdasarkan ATR ratio)
        if atr_ratio < 0.8:
            vol_regime = 0.0
        elif atr_ratio < 1.3:
            vol_regime = 1.0
        else:
            vol_regime = 2.0

        # Sesi trading (jam UTC)
        try:
            hour = df.index[idx].hour
        except Exception:
            hour = 12
        if 0 <= hour < 8:
            session = 0.0   # Asia
        elif 8 <= hour < 14:
            session = 1.0   # London
        else:
            session = 2.0   # NY/overlap

        # Candle body direction
        close_vs_open = (close - open_) / open_ * 100 if open_ > 0 else 0.0

        feats = np.array([
            rsi, adx, plus_di - minus_di, macd_h,
            atr_ratio, vol_ratio,
            ema200_dist, ema50_dist,
            float(st_streak), rsi_momentum, price_momentum,
            rsi_vs_mid, adx_momentum,
            vol_regime, float(session), close_vs_open,
        ], dtype=np.float64)

        if np.any(np.isnan(feats)) or np.any(np.isinf(feats)):
            return None

        return feats

    except Exception:
        return None


# ─────────────────────────────────────────────
#  Build Training Dataset
# ─────────────────────────────────────────────

def build_training_data(df: pd.DataFrame, trades: list) -> tuple[np.ndarray, np.ndarray, list]:
    """
    Dari df (indikator sudah ada) dan daftar Trade hasil backtest,
    buat matrix fitur X dan label y (1=profit, 0=loss).
    """
    # Map: index integer → Trade outcome
    entry_outcomes: dict[int, int] = {}
    for trade in trades:
        try:
            loc = df.index.get_loc(trade.entry_time)
            if isinstance(loc, slice):
                loc = loc.start
            elif hasattr(loc, '__len__'):
                loc = int(np.where(loc)[0][0])
            entry_outcomes[int(loc)] = 1 if trade.pnl > 0 else 0
        except Exception:
            pass

    X, y, bar_indices = [], [], []
    for idx, label in entry_outcomes.items():
        feat = extract_features(df, idx)
        if feat is not None:
            X.append(feat)
            y.append(label)
            bar_indices.append(idx)

    if not X:
        return np.array([]), np.array([]), []

    return np.array(X, dtype=np.float64), np.array(y, dtype=np.int32), bar_indices


# ─────────────────────────────────────────────
#  Training
# ─────────────────────────────────────────────

def train_model(
    all_X: np.ndarray,
    all_y: np.ndarray,
    threshold: float = 0.55,
    save_path: str | None = None,
) -> dict:
    """
    Train XGBoost classifier dari dataset gabungan beberapa backtest run.
    Gunakan TimeSeriesSplit untuk evaluasi yang jujur.
    """
    try:
        import xgboost as xgb
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score
    except ImportError as e:
        return {'error': f'Dependensi belum terinstall: {e}. Jalankan: pip install xgboost scikit-learn'}

    if len(all_X) < 15:
        return {'error': f'Sampel terlalu sedikit ({len(all_X)}). Butuh minimal 15 trade.'}

    n_pos = int(all_y.sum())
    n_neg = int(len(all_y) - n_pos)
    scale_pos_weight = n_neg / max(n_pos, 1)

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=3,          # Dangkal = tahan overfit
        learning_rate=0.04,
        subsample=0.75,
        colsample_bytree=0.75,
        min_child_weight=3,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        eval_metric='logloss',
        random_state=42,
        verbosity=0,
    )

    # TimeSeriesSplit CV untuk estimasi performa
    tscv = TimeSeriesSplit(n_splits=min(4, len(all_X) // 5))
    cv_aucs, cv_accs = [], []
    for train_idx, test_idx in tscv.split(all_X):
        if len(test_idx) < 3:
            continue
        X_tr, X_te = all_X[train_idx], all_X[test_idx]
        y_tr, y_te = all_y[train_idx], all_y[test_idx]
        m = xgb.XGBClassifier(**model.get_params())
        m.fit(X_tr, y_tr)
        prob = m.predict_proba(X_te)[:, 1]
        pred = (prob >= threshold).astype(int)
        try:
            cv_aucs.append(float(roc_auc_score(y_te, prob)))
        except Exception:
            pass
        cv_accs.append(float(accuracy_score(y_te, pred)))

    # Final model dilatih di semua data
    model.fit(all_X, all_y)

    # Metrik pada seluruh data (optimistik, tapi berguna untuk cek)
    full_prob = model.predict_proba(all_X)[:, 1]
    full_pred = (full_prob >= threshold).astype(int)

    importance = {
        name: round(float(imp), 4)
        for name, imp in zip(FEATURE_NAMES, model.feature_importances_)
    }
    # Sort by importance
    importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))

    # Simulasi efek filter: berapa trade yang diambil dan win rate-nya
    filtered_mask = full_prob >= threshold
    filtered_win_rate = float(all_y[filtered_mask].mean()) if filtered_mask.sum() > 0 else 0.0
    raw_win_rate = float(all_y.mean())

    save_path = save_path or MODEL_PATH
    with open(save_path, 'wb') as f:
        pickle.dump({
            'model': model,
            'threshold': threshold,
            'feature_names': FEATURE_NAMES,
            'train_samples': len(all_X),
        }, f)

    return {
        'ok': True,
        'samples_total': int(len(all_X)),
        'raw_win_rate_pct': round(raw_win_rate * 100, 1),
        'filtered_win_rate_pct': round(filtered_win_rate * 100, 1),
        'filtered_trade_count': int(filtered_mask.sum()),
        'signals_rejected_pct': round((1 - filtered_mask.sum() / max(len(all_X), 1)) * 100, 1),
        'cv_auc': round(float(np.mean(cv_aucs)) if cv_aucs else 0.5, 3),
        'cv_accuracy': round(float(np.mean(cv_accs)) if cv_accs else 0.5, 3),
        'threshold': threshold,
        'top_features': dict(list(importance.items())[:6]),
        'model_path': save_path,
    }


# ─────────────────────────────────────────────
#  Inference
# ─────────────────────────────────────────────

def load_scorer(path: str | None = None) -> dict | None:
    """Load model dari file. Return None jika belum ada."""
    path = path or MODEL_PATH
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'rb') as f:
            obj = pickle.load(f)
        # Validasi struktur
        if 'model' in obj and 'threshold' in obj:
            return obj
        return None
    except Exception:
        return None


def score_entry(df: pd.DataFrame, idx: int, scorer: dict | None) -> float:
    """
    Return probabilitas trade menang (0.0–1.0).
    Jika model belum ada, return 1.0 (semua sinyal lolos).
    """
    if scorer is None:
        return 1.0
    try:
        feat = extract_features(df, idx)
        if feat is None:
            return 1.0
        prob = float(scorer['model'].predict_proba(feat.reshape(1, -1))[0][1])
        return prob
    except Exception:
        return 1.0


def model_info(path: str | None = None) -> dict:
    """Return info model untuk ditampilkan di dashboard."""
    scorer = load_scorer(path)
    if scorer is None:
        return {'loaded': False, 'message': 'Model belum dilatih. Klik "Latih Model" di Admin Panel.'}
    m = scorer.get('model')
    fi = dict(zip(
        scorer.get('feature_names', FEATURE_NAMES),
        m.feature_importances_.tolist() if hasattr(m, 'feature_importances_') else []
    ))
    top = dict(sorted(fi.items(), key=lambda x: x[1], reverse=True)[:5])
    return {
        'loaded': True,
        'threshold': scorer.get('threshold', 0.55),
        'train_samples': scorer.get('train_samples', '?'),
        'top_features': top,
    }
