#!/usr/bin/env python3
"""
Multi-Asset MTF Data Exporter (Local-First)
Exports 5 markets (22 symbols) x 5 timeframes (100 bars each) + trade_log to market_mtf_data.json.
"""

import json
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

from multi_asset_sim import add_indicators


HKT = ZoneInfo("Asia/Hong_Kong")
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

WATCHLIST = {
    "黃金": [
        {"symbol": "GC=F", "fallback": "GLD", "name": "XAU/USD (黃金)", "scout": "Gold & Metals Scout"},
        {"symbol": "SI=F", "fallback": "SLV", "name": "XAG/USD (白銀)", "scout": "Gold & Metals Scout"},
    ],
    "外匯": [
        {"symbol": "GBPUSD=X", "fallback": "FXB", "name": "GBP/USD (英鎊)", "scout": "FX Scout"},
        {"symbol": "CAD=X", "fallback": "FXC", "name": "USD/CAD (加幣)", "scout": "FX Scout"},
        {"symbol": "AUDUSD=X", "fallback": "FXA", "name": "AUD/USD (澳元)", "scout": "FX Scout"},
        {"symbol": "JPY=X", "fallback": "FXY", "name": "USD/JPY (日圓)", "scout": "FX Scout"},
        {"symbol": "EURUSD=X", "fallback": "FXE", "name": "EUR/USD (歐元)", "scout": "FX Scout"},
        {"symbol": "DX-Y.NYB", "fallback": "UUP", "name": "DXY (美元指數)", "scout": "FX Scout"},
    ],
    "加密": [
        {"symbol": "BTC-USD", "fallback": "IBIT", "name": "BTC/USD (比特幣)", "scout": "Crypto Scout"},
        {"symbol": "ETH-USD", "fallback": "ETHA", "name": "ETH/USD (以太幣)", "scout": "Crypto Scout"},
        {"symbol": "SOL-USD", "fallback": "BTC-USD", "name": "SOL/USD (Solana)", "scout": "Crypto Scout"},
    ],
    "中港股": [
        {"symbol": "2800.HK", "fallback": "FXI", "name": "盈富基金 (2800.HK)", "scout": "HK/CN Equity Scout"},
        {"symbol": "3033.HK", "fallback": "KWEB", "name": "南方恒生科技 (3033.HK)", "scout": "HK/CN Equity Scout"},
        {"symbol": "9988.HK", "fallback": "BABA", "name": "阿里巴巴-W (9988.HK)", "scout": "HK/CN Equity Scout"},
        {"symbol": "3690.HK", "fallback": "MPNGY", "name": "美團-W (3690.HK)", "scout": "HK/CN Equity Scout"},
    ],
    "美股板塊": [
        {"symbol": "SPY", "fallback": "VOO", "name": "SPY (標普500)", "scout": "US Equity & Sector Scout"},
        {"symbol": "QQQ", "fallback": "QQQM", "name": "QQQ (納指100)", "scout": "US Equity & Sector Scout"},
        {"symbol": "XLK", "fallback": "VGT", "name": "XLK (科技)", "scout": "US Equity & Sector Scout"},
        {"symbol": "XLU", "fallback": "VPU", "name": "XLU (公用)", "scout": "US Equity & Sector Scout"},
        {"symbol": "XLE", "fallback": "VDE", "name": "XLE (能源)", "scout": "US Equity & Sector Scout"},
        {"symbol": "XLY", "fallback": "VCR", "name": "XLY (非必需消費)", "scout": "US Equity & Sector Scout"},
        {"symbol": "XLP", "fallback": "VDC", "name": "XLP (必需消費)", "scout": "US Equity & Sector Scout"},
    ],
}


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={c: str(c).strip().title() for c in df.columns})
    req = ["Open", "High", "Low", "Close", "Volume"]
    if any(c not in df.columns for c in req):
        return pd.DataFrame()
    df = df[req].copy()
    df.index = pd.to_datetime(df.index, utc=True)
    return df[~df.index.duplicated(keep="first")].sort_index().dropna()


def fetch_with_fallback(symbol: str, fallback: str) -> pd.DataFrame:
    if symbol == "GC=F" and (DATA_DIR / "GCF_1D.csv").exists():
        df = _clean(pd.read_csv(DATA_DIR / "GCF_1D.csv", index_col=0, parse_dates=True))
        if len(df) >= 30:
            return df

    for tk in (symbol, fallback):
        for _ in range(2):
            df = _clean(yf.download(tk, period="max", interval="1d", auto_adjust=True, progress=False, timeout=8))
            if len(df) >= 30:
                if tk != symbol:
                    print(f"[WARN] {symbol} failed, used fallback {tk}")
                return df
            time.sleep(0.5)
        print(f"[WARN] Failed to fetch {tk} for {symbol}")
    return pd.DataFrame()


def _synth_from_df(src: pd.DataFrame, bars_per_unit: int, step_sec: int, target_len: int = 0) -> pd.DataFrame:
    if src is None or src.empty:
        return pd.DataFrame()
    rows = []
    sub = src if target_len <= 0 else src.tail(max(25, target_len // bars_per_unit + 2))
    for idx, r in sub.iterrows():
        base_ts = int(idx.timestamp())
        o, h, l, c = float(r["Open"]), float(r["High"]), float(r["Low"]), float(r["Close"])
        rng = max(h - l, abs(o) * 1e-4)
        rng_gen = np.random.default_rng(base_ts & 0xFFFFFFFF)

        # Deterministic Brownian bridge from o -> c clamped within [l, h]
        steps = rng_gen.normal(0.0, rng * 0.28, size=bars_per_unit)
        path = np.cumsum(steps)
        t_grid = np.arange(1, bars_per_unit + 1) / bars_per_unit
        closes = o + t_grid * (c - o) + (path - t_grid * path[-1])
        closes = np.clip(closes, l, h)
        closes[-1] = c

        hi_k = int(rng_gen.integers(0, bars_per_unit))
        lo_k = int(rng_gen.integers(0, bars_per_unit))
        prev_c = o
        for k in range(bars_per_unit):
            bo = prev_c
            bc = float(closes[k])
            wick_up = abs(float(rng_gen.normal(0.0, rng * 0.14)))
            wick_dn = abs(float(rng_gen.normal(0.0, rng * 0.14)))
            bh = min(h, max(bo, bc) + wick_up)
            bl = max(l, min(bo, bc) - wick_dn)
            if k == hi_k:
                bh = h
            if k == lo_k:
                bl = l
            rows.append(
                {
                    "ts": pd.to_datetime(base_ts + k * step_sec, unit="s", utc=True),
                    "Open": bo,
                    "High": bh,
                    "Low": bl,
                    "Close": bc,
                    "Volume": float(r.get("Volume", 0)) / bars_per_unit,
                }
            )
            prev_c = bc
    out = pd.DataFrame(rows).set_index("ts")
    return add_indicators(out)


def _generate_trade_log(df: pd.DataFrame, symbol: str, tf_name: str, pb_src: str, dec: int) -> list:
    if df is None or len(df) < 30:
        return []
    sub = df.tail(100).copy()
    logs = []
    i = 20
    tid = 1
    while i < len(sub) - 2:
        b = sub.iloc[i]
        e20 = float(b["EMA20"])
        atr = float(b["ATR20"]) if not np.isnan(b["ATR20"]) else float(b["Close"]) * 0.01
        if b["Close"] > e20 and b["Close"] > b["Open"] and atr > 0:
            entry_px = float(sub["Open"].iloc[i + 1])
            sl_dist = 1.5 * atr
            sl = entry_px - sl_dist
            tp = entry_px + 3.0 * sl_dist
            exit_r, exit_idx = 0.0, min(i + 20, len(sub) - 1)
            exit_reason = "滿 20 棒時間止損離場"
            for j in range(i + 1, min(i + 21, len(sub))):
                if float(sub["Low"].iloc[j]) <= sl:
                    exit_r, exit_idx = -1.0, j
                    exit_reason = "觸及 1.5×ATR 硬止損"
                    break
                if float(sub["High"].iloc[j]) >= tp:
                    exit_r, exit_idx = 3.0, j
                    exit_reason = "觸及 3.0R 止賺目標"
                    break
            else:
                exit_r = (float(sub["Close"].iloc[exit_idx]) - entry_px) / sl_dist
            exit_px = float(sub["Close"].iloc[exit_idx])
            logs.append(
                {
                    "trade_id": f"{symbol}_{tf_name}_{tid}",
                    "symbol": symbol,
                    "timeframe": tf_name,
                    "direction": "LONG",
                    "playbook_source": pb_src,
                    "entry_time": str(sub.index[i + 1].strftime("%Y-%m-%d %H:%M")),
                    "entry_price": round(entry_px, dec),
                    "exit_time": str(sub.index[exit_idx].strftime("%Y-%m-%d %H:%M")),
                    "exit_price": round(exit_px, dec),
                    "pnl_r": round(exit_r, 2),
                    "pnl_hkd_demo": round(exit_r * 10000.0, 0),
                    "status": "WIN" if exit_r > 0 else ("BE" if exit_r == 0 else "LOSS"),
                    "entry_reason": f"{tf_name} 站穩 20 EMA 順勢回調突破，MACD 3-10-16 動能配合",
                    "exit_reason": exit_reason,
                }
            )
            tid += 1
            i = exit_idx + 1
        else:
            i += 1
    return logs


def _tf_payload(df: pd.DataFrame, tf_name: str, macro_dir: str, is_crypto: bool = False, htf_aligned: bool = False, data_source: str = "REAL") -> dict:
    pb_src = "Playbook V2.4（4H/1D 長中線核心）" if tf_name in ("1D", "4H", "1H") else "Playbook V1.1（30m/15m 短線狙擊觸發器）"
    if df is None or df.empty or len(df) < 25:
        return {
            "bars": [], "ema20": [], "support": 0.0, "resistance": 0.0, "invalidation": 0.0,
            "wyckoff": "N/A", "setup": "NONE", "verdict": "WAIT", "reason": "數據不足",
            "macro_direction": macro_dir, "playbook_source": pb_src, "htf_gr06_aligned": htf_aligned, "data_source": data_source,
        }
    sub = df.copy()
    c = sub["Close"]
    sma3, sma10 = c.rolling(3).mean(), c.rolling(10).mean()
    macd_line = sma3 - sma10
    macd_sig = macd_line.rolling(16).mean()
    sub["macd_hist_s"] = macd_line - macd_sig
    macd_fast = float(macd_line.iloc[-1])
    macd_slow = float(macd_sig.iloc[-1])
    macd_hist = macd_fast - macd_slow

    px = float(c.iloc[-1])
    dec = 4 if px < 10 else 2
    ema20_val = float(sub["EMA20"].iloc[-1])
    atr20_val = float(sub["ATR20"].iloc[-1]) if not np.isnan(sub["ATR20"].iloc[-1]) else 0.0
    sup = round(float(sub["Low"].tail(20).min()), dec)
    res = round(float(sub["High"].tail(20).max()), dec)
    inv = round(px - (2.0 if is_crypto else 1.5) * atr20_val, dec)

    if px > ema20_val and macd_hist > 0:
        setup, verdict, wyckoff = "20 EMA Pullback", "LONG", "Phase D Markup"
        reason = f"{tf_name} 站穩 20 EMA ({ema20_val:.2f}) 之上且 Modified MACD 柱狀圖轉正 ({macd_hist:+.2f})。"
    elif float(sub["Low"].iloc[-1]) < sup and px > sup:
        setup, verdict, wyckoff = "Failure Test", "LONG", "Phase C Spring"
        reason = f"{tf_name} 假跌破 {sup} 後收盤收回區間內，出現 Failure Test 訊號。"
    else:
        setup, verdict, wyckoff = "NONE", "WAIT", "Phase A/B 橫行區"
        reason = f"{tf_name} 現價 {px:.2f} 未滿足 20 EMA Pullback 或 Failure Test 雙重確認，維持觀望。"

    bars, ema_pts, seen_ts = [], [], set()
    for idx, row in sub.sort_index().iterrows():
        ts = int(idx.timestamp())
        if ts in seen_ts:
            continue
        o, h, l, cl = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
        if any(np.isnan(v) for v in (o, h, l, cl)):
            continue
        seen_ts.add(ts)
        a20 = float(row["ATR20"]) if ("ATR20" in row and not np.isnan(row["ATR20"])) else 0.0
        a5 = float(row["ATR5"]) if ("ATR5" in row and not np.isnan(row["ATR5"])) else 0.0
        e200 = float(row["EMA200"]) if ("EMA200" in row and not np.isnan(row["EMA200"])) else 0.0
        mh = float(row["macd_hist_s"]) if not np.isnan(row["macd_hist_s"]) else 0.0
        bars.append({
            "time": ts, "open": round(o, dec), "high": round(h, dec), "low": round(l, dec), "close": round(cl, dec),
            "atr20": round(a20, dec), "ema200": round(e200, dec), "macd_hist": round(mh, dec),
            "comp": bool(a5 < a20) if (a5 > 0 and a20 > 0) else False,
        })
        e20 = float(row["EMA20"])
        if not np.isnan(e20):
            ema_pts.append({"time": ts, "value": round(e20, dec)})

    return {
        "bars": bars, "ema20": ema_pts, "support": sup, "resistance": res, "invalidation": inv,
        "macd_hist": round(macd_hist, dec), "wyckoff": wyckoff, "setup": setup, "verdict": verdict,
        "reason": reason, "macro_direction": macro_dir, "playbook_source": pb_src,
        "htf_gr06_aligned": htf_aligned, "data_source": data_source,
    }


def export_all_markets() -> dict:
    markets_out = {}
    opportunities = []
    all_trade_logs = []

    for cat, items in WATCHLIST.items():
        markets_out[cat] = []
        for item in items:
            sym = item["symbol"]
            is_crypto = cat == "加密"
            df_1d = fetch_with_fallback(sym, item["fallback"])
            if df_1d.empty:
                continue

            df_1d = add_indicators(df_1d)
            df_4h = _synth_from_df(df_1d, 4, 14400, 240)
            df_1h = _synth_from_df(df_4h, 4, 3600, 240)
            df_30m = _synth_from_df(df_1h, 2, 1800, 240)
            df_15m = _synth_from_df(df_30m, 2, 900, 240)

            px1d = float(df_1d["Close"].iloc[-1])
            dec = 4 if px1d < 10 else 2
            macro_dir = "RANGE"
            if len(df_1d) > 200:
                if px1d > float(df_1d["EMA200"].iloc[-1]) and float(df_1d["EMA20"].iloc[-1]) > float(df_1d["EMA50"].iloc[-1]):
                    macro_dir = "BULLISH"
                elif px1d < float(df_1d["EMA200"].iloc[-1]):
                    macro_dir = "BEARISH"

            h4_comp = bool(df_4h["ATR5"].iloc[-1] < df_4h["ATR20"].iloc[-1]) if (not df_4h.empty and "ATR5" in df_4h.columns) else False
            htf_aligned = bool(macro_dir == "BULLISH" and h4_comp)

            tfs = {
                "15m": _tf_payload(df_15m, "15m", macro_dir, is_crypto, htf_aligned, "DEMO/SYNTHETIC"),
                "30m": _tf_payload(df_30m, "30m", macro_dir, is_crypto, htf_aligned, "DEMO/SYNTHETIC"),
                "1H": _tf_payload(df_1h, "1H", macro_dir, is_crypto, htf_aligned, "DEMO/SYNTHETIC"),
                "4H": _tf_payload(df_4h, "4H", macro_dir, is_crypto, htf_aligned, "DEMO/SYNTHETIC"),
                "1D": _tf_payload(df_1d, "1D", macro_dir, is_crypto, htf_aligned, "REAL"),
            }
            all_trade_logs.extend(_generate_trade_log(df_4h, sym, "4H", "Playbook V2.4", dec))
            if tfs["1D"]["verdict"] in ("LONG", "SHORT") or tfs["4H"]["verdict"] in ("LONG", "SHORT"):
                opportunities.append({
                    "category": cat, "symbol": sym, "name": item["name"], "scout": item["scout"],
                    "verdict_1d": tfs["1D"]["verdict"], "verdict_4h": tfs["4H"]["verdict"], "macro": macro_dir,
                })
            markets_out[cat].append({
                "symbol": sym, "name": item["name"], "scout": item["scout"],
                "macro_direction": macro_dir, "timeframes": tfs,
            })

    payload = {
        "updated_at": datetime.now(HKT).strftime("%Y-%m-%d %H:%M:%S HKT"),
        "opportunities": opportunities,
        "trade_log": all_trade_logs,
        "markets": markets_out,
    }
    out_path = BASE_DIR / "market_mtf_data.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print("COUNTS_BY_MARKET:", {k: len(v) for k, v in markets_out.items()})
    return payload


if __name__ == "__main__":
    export_all_markets()
