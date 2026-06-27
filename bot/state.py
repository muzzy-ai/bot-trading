"""
state.py — State / Portfolio Persistence
========================================
Bot bisa mati kapan saja (crash, restart server). State HARUS persisten agar
saat restart bot tahu posisi terbuka & saldo terakhir, lalu rekonsiliasi
dengan exchange. Pakai SQLite (cukup untuk satu bot).
"""
from __future__ import annotations
import sqlite3
import json
from datetime import datetime, timezone


class StateStore:
    def __init__(self, path: str = "bot_state.db"):
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS positions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT, side TEXT, size REAL,
            entry REAL, stop_loss REAL, take_profit REAL,
            opened_at TEXT, status TEXT DEFAULT 'open'
        );
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT, side TEXT, size REAL,
            entry REAL, exit REAL, pnl REAL, reason TEXT,
            opened_at TEXT, closed_at TEXT
        );
        CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
        """)
        self.conn.commit()

    # --- posisi terbuka ---
    def open_position(self, symbol, side, size, entry, sl, tp):
        cur = self.conn.execute(
            "INSERT INTO positions(symbol,side,size,entry,stop_loss,take_profit,opened_at) "
            "VALUES(?,?,?,?,?,?,?)",
            (symbol, side, size, entry, sl, tp, datetime.now(timezone.utc).isoformat()),
        )
        self.conn.commit()
        return cur.lastrowid

    def get_open_positions(self, symbol=None):
        q = "SELECT * FROM positions WHERE status='open'"
        args = ()
        if symbol:
            q += " AND symbol=?"
            args = (symbol,)
        return [dict(r) for r in self.conn.execute(q, args).fetchall()]

    def close_position(self, pos_id, exit_price, pnl, reason):
        pos = self.conn.execute("SELECT * FROM positions WHERE id=?", (pos_id,)).fetchone()
        if pos:
            self.conn.execute(
                "INSERT INTO trades(symbol,side,size,entry,exit,pnl,reason,opened_at,closed_at) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (pos["symbol"], pos["side"], pos["size"], pos["entry"], exit_price,
                 pnl, reason, pos["opened_at"], datetime.now(timezone.utc).isoformat()),
            )
            self.conn.execute("UPDATE positions SET status='closed' WHERE id=?", (pos_id,))
            self.conn.commit()

    # --- meta (mis. peak_equity, day_start_equity) ---
    def set_meta(self, key, value):
        self.conn.execute(
            "INSERT INTO meta(key,value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, json.dumps(value)),
        )
        self.conn.commit()

    def get_meta(self, key, default=None):
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def close(self):
        self.conn.close()
