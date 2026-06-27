# Bot Trading — Trend-Following + Momentum

Bot trading modular berbasis blueprint, ditulis dengan Python. Mengimplementasikan
pola **Filter → Trigger → Konfirmasi → Risk Management**, lengkap dengan backtester
jujur (memperhitungkan fee & slippage), mode **dry-run (paper) sebagai default**, dan
state persistence agar aman saat restart.

> ⚠️ **Disclaimer:** Edukasi/teknis, BUKAN nasihat keuangan. Tidak ada jaminan profit.
> Trading bisa menghabiskan seluruh modal. Mulai dari paper trading. Gunakan uang yang
> Anda siap kehilangan sepenuhnya.

---

## Strategi yang Diambil

**Tipe:** Trend-following + momentum, **long-only** (default), timeframe 1 jam.

| Tahap | Aturan | Tujuan |
|-------|--------|--------|
| **Filter (regime)** | `close > EMA(200)` **dan** `ADX > 25` | Hanya trading saat ada **uptrend yang kuat**. Menyaring mayoritas trade buruk di pasar sideways. |
| **Struktur** | `EMA(20) > EMA(50)` | Konfirmasi arah bullish (hasil golden cross). |
| **Konfirmasi** | `50 < RSI < 70` | Momentum naik tapi **belum overbought**. |
| **Trigger** | Masuk saat semua kondisi di atas baru saja **selaras** (transisi) | Menghindari masuk berulang tiap candle. |
| **Exit** | `EMA(20) < EMA(50)` (death cross) **atau** kena SL/TP | Keluar saat tren berbalik atau target/stop tercapai. |

**Risk management (inti yang menentukan profitabilitas):**
- Risiko **1% modal per trade**.
- Stop loss **adaptif** = `entry − 1.5 × ATR` (menyesuaikan volatilitas).
- Take profit dengan **Risk:Reward 2:1**.
- **Circuit breaker:** berhenti otomatis bila drawdown harian >5% atau total >20%.
- Maksimal 1 posisi terbuka.

**Kenapa desain ini?** Sesuai blueprint, ini mengejar **expectancy positif**, bukan
sekadar winrate. Dengan R:R 2:1, strategi tetap untung meski winrate hanya ~40%.

### Catatan hasil backtest awal (penting & jujur)
Pada uji internal:
- **Pasar trending kuat:** profit factor ~1.5, expectancy positif, return +12% — strategi bekerja.
- **Pasar acak/sideways:** roughly break-even hingga sedikit rugi — **ini wajar**: semua
  trend-follower kesulitan di pasar choppy.

Artinya bot ini **bukan mesin uang ajaib**. Ia punya karakter jelas (jago di tren, lemah
di sideways). Tugas Anda: validasi apakah ia punya *edge* di pasar & periode yang Anda
incar, lewat backtest data nyata + walk-forward + paper trading.

---

## Struktur Proyek

```
trading_bot/
├── config.yaml          ← SEMUA parameter yang bisa disesuaikan (mulai dari sini)
├── main.py              ← entry point: backtest / run
├── requirements.txt
├── .env.example         ← template API key (salin ke .env)
└── bot/
    ├── data.py          ← Data Layer (ambil OHLCV via ccxt + generator sintetis)
    ├── indicators.py    ← Indicator Engine (EMA/RSI/ADX/ATR, self-contained)
    ├── strategy.py      ← Signal Engine (Filter→Trigger→Konfirmasi)
    ├── risk.py          ← Risk Manager (sizing, SL/TP, circuit breaker)
    ├── backtest.py      ← Backtesting Engine (fee, slippage, anti look-ahead)
    ├── execution.py     ← Order Management (dry-run default + skeleton live)
    ├── state.py         ← State/Portfolio persistence (SQLite)
    └── config.py        ← loader config + logging
```

---

## Cara Pakai

### 1. Install
```bash
pip install -r requirements.txt
```

### 2. Uji alur tanpa koneksi (data sintetis)
```bash
python main.py backtest --synthetic
```
Membuktikan seluruh pipeline jalan tanpa perlu API/exchange.

### 3. Backtest dengan data nyata
Atur `exchange`, `symbol`, `timeframe`, `history_days` di `config.yaml`, lalu:
```bash
python main.py backtest
```
(Backtest publik OHLCV umumnya tidak perlu API key.)

### 4. Paper trading (dry-run) — WAJIB sebelum live
Pastikan `mode.dry_run: true` di config, lalu:
```bash
python main.py run
```
Bot berjalan loop, menghitung sinyal, dan **mensimulasikan** order (tanpa uang riil).

### 5. Live (hanya setelah paper trading konsisten)
1. Salin `.env.example` → `.env`, isi `API_KEY` & `API_SECRET`.
2. Di exchange: buat key **trade-only**, **MATIKAN withdrawal**, batasi IP.
3. Set `mode.dry_run: false`.
4. Mulai modal **sangat kecil**.
```bash
python main.py run
```

---

## ⚙️ Yang HARUS Anda Sesuaikan

### Wajib disesuaikan
1. **`config.yaml` → `exchange`**: nama exchange, `symbol`, dan `timeframe` sesuai target Anda.
2. **`backtest.fee_rate` & `slippage_rate`**: samakan dengan fee riil exchange Anda.
   Salah di sini bikin backtest bohong. (Binance spot ~0.1%, tiap exchange beda.)
3. **`.env`**: API key Anda (hanya untuk live). Jangan pernah commit ke git.
4. **`execution.place_protective_orders()`**: implementasi SL/TP di exchange berbeda-beda
   (OCO/stop-limit). Saat ini hanya disimulasikan di dry-run. **Anda harus melengkapi
   kode ini sesuai endpoint exchange Anda sebelum live.**

### Sangat dianjurkan disesuaikan (lewat backtest, bukan tebakan)
5. **Parameter strategi** (`strategy.indicators` & `strategy.signals`): panjang EMA, ambang
   ADX, batas RSI. **Jangan asal ubah sampai backtest "cantik"** — itu overfitting. Ubah
   sedikit, uji di data out-of-sample.
6. **`risk.risk_per_trade`**: 1% itu sudah cukup agresif untuk pemula. Bisa turunkan ke 0.5%.
7. **`risk.risk_reward_ratio` & `atr_stop_multiplier`**: trade-off antara winrate dan R:R.
8. **`risk.max_daily_drawdown` / `max_total_drawdown`**: sesuaikan toleransi risiko Anda.

### Perlu Anda tambahkan sendiri (peningkatan masa depan)
- **Walk-forward testing** otomatis (uji di banyak periode out-of-sample).
- **Notifikasi Telegram** untuk alert order/error.
- **Rekonsiliasi posisi** dengan saldo exchange saat restart (skeleton sudah ada di `state.py`).
- **Multi-symbol / multi-timeframe** bila ingin diversifikasi.
- **Short-selling** (kode saat ini long-only; tambah logika sisi jual bila pakai futures).

---

## Checklist Sebelum Pakai Uang Riil

- [ ] Backtest data nyata menunjukkan **expectancy positif** SETELAH fee & slippage.
- [ ] Jumlah trade **>100** (signifikan secara statistik), bukan cuma beberapa trade hoki.
- [ ] Diuji di **beberapa periode berbeda** (tren naik, turun, sideways).
- [ ] **Walk-forward / out-of-sample** lulus (bukan cuma data yang dipakai optimasi).
- [ ] **Paper trading** real-time minimal beberapa minggu, hasil mirip backtest.
- [ ] API key **tanpa izin withdrawal**.
- [ ] `place_protective_orders()` sudah diimplementasi & diuji untuk exchange Anda.
- [ ] Mulai dengan modal yang **siap hilang sepenuhnya**.

> Ingat pesan inti blueprint: yang menentukan hidup-mati bukan strategi entry, tapi
> **manajemen risiko + validasi jujur + disiplin**. Bot ini memberi Anda kerangka itu —
> sisanya soal pengujian sabar dan ekspektasi realistis.

---

## Dashboard Web (AETHER Command Deck)

UI monitoring futuristik untuk memantau bot secara real-time.

Isi dashboard: status bot (RUNNING / DRY-RUN / LIVE), KPI (ekuitas, return,
win rate, profit factor, max drawdown), kurva ekuitas, Signal Pipeline yang
memvisualkan logika Filter -> Trigger -> Konfirmasi secara live, gauge RSI & ADX,
nilai EMA, tabel posisi terbuka, dan riwayat trade.

### Menjalankan
```bash
pip install flask          # sudah ada di requirements.txt
python dashboard_server.py
# buka http://localhost:8000
```

- Tanpa backend, dashboard.html tetap bisa dibuka langsung di browser dan
  menampilkan DATA CONTOH (mode demo).
- Dengan dashboard_server.py, dashboard membaca DATA BOT SUNGGUHAN dari state DB
  + backtest, dan auto-refresh tiap 15 detik.
- Untuk data exchange nyata di backend: USE_LIVE_DATA=1 python dashboard_server.py

File: dashboard.html (UI satu file) + dashboard_server.py (backend Flask, API /api/state).
