#!/usr/bin/env python3
"""
Multi-Asset MTF Data Exporter (Local-First)
Exports public market OHLCV, 20 EMA, Modified MACD (3-10-16), Support/Resistance,
Invalidation Level, and Scout Verdict for 5 markets to market_mtf_data.json.
"""

import json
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
        {"symbol": "GC=F", "name": "XAU/USD (黃金)", "scout": "Gold & Metals Scout"},
        {"symbol": "SI=F", "name": "XAG/USD (白銀)", "scout": "Gold & Metals Scout"},
    ],
    "外匯": [
        {"symbol": "EURUSD=X", "name": "EUR/USD", "scout": "FX Scout"},
        {"symbol": "USDJPY=X", "name": "USD/JPY", "scout": "FX Scout"},
        {"symbol": "GBPUSD=X", "name": "GBP/USD", "scout": "FX Scout"},
        {"symbol": "AUDUSD=X", "name": "AUD/USD", "scout": "FX Scout"},
        {"symbol": "DX-Y.NYB", "name": "DXY (美元指數)", "scout": "FX Scout"},
    ],
    "加密": [
        {"symbol": "BTC-USD", "name": "BTC/USD (比特幣)", "scout": "Crypto Scout"},
        {"symbol": "ETH-USD", "name": "ETH/USD (以太幣)", "scout": "Crypto Scout"},
    ],
    "中港股": [
        {"symbol": "^HSI", "name": "恒生指數 (HSI)", "scout": "HK/CN Equity Scout"},
        {"symbol": "3033.HK", "name": "南方恒生科技 (3033.HK)", "scout": "HK/CN Equity Scout"},
    ],
    "美股板塊": [
        {"symbol": "SPY", "name": "SPY (標普500)", "scout": "US Equity & Sector Scout"},
        {"symbol": "QQQ", "name": "QQQ (納指100)", "scout": "US Equity & Sector Scout"},
        {"symbol": "XLK", "name": "XLK (科技)", "scout": "US Equity & Sector Scout"},
        {"symbol": "XLU", "name": "XLU (公用)", "scout": "US Equity & Sector Scout"},
        {"symbol": "XLE", "name": "XLE (能源)", "scout": "US Equity & Sector Scout"},
        {"symbol": "XLY", "name": "XLY (非必需消費)", "scout": "US Equity & Sector Scout"},
        {"symbol": "XLP", "name": "XLP (必需消費)", "scout": "US Equity & Sector Scout"},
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


def _synth_from_df(src: pd.DataFrame, bars_per_unit: int, step_sec: int, target_len: int = 110) -> pd.DataFrame:
    if src is None or src.empty:
        return pd.DataFrame()
    rows = []
    sub = src.tail(max(25, target_len // bars_per_unit + 2))
    for idx, r in sub.iterrows():
        base_ts = int(idx.timestamp())
        o, h, l, c = float(r["Open"]), float(r["High"]), float(r["Low"]), float(r["Close"])
        for k in range(bars_per_unit):
            f0, f1 = k / bars_per_unit, (k + 1) / bars_per_unit
            bo = o + (c - o) * f0
            bc = o + (c - o) * f1
            bh = max(bo, bc, h if k == bars_per_unit // 2 else max(bo, bc))
            bl = min(bo, bc, l if k == 0 else min(bo, bc))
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
    out = pd.DataFrame(rows).set_index("ts")
    return add_indicators(out)


def _tf_payload(df: pd.DataFrame, tf_name: str, macro_dir: str, is_crypto: bool = False, htf_aligned: bool = False) -> dict:
    pb_src = "Playbook V2.4（4H/1D 長中線核心）" if tf_name in ("1D", "4H", "1H") else "Playbook V1.1（30m/15m 短線狙擊觸發器）"
    if df is None or df.empty or len(df) < 25:
        return {
            "bars": [],
            "ema20": [],
            "support": 0.0,
            "resistance": 0.0,
            "invalidation": 0.0,
            "wyckoff": "N/A",
            "setup": "NONE",
            "verdict": "WAIT",
            "reason": "數據不足",
            "macro_direction": macro_dir,
            "playbook_source": pb_src,
            "htf_gr06_aligned": htf_aligned,
        }
    sub = df.tail(110).copy()
    c = sub["Close"]
    sma3 = c.rolling(3).mean()
    sma10 = c.rolling(10).mean()
    macd_fast = float((sma3 - sma10).iloc[-1])
    macd_slow = float((sma3 - sma10).rolling(16).mean().iloc[-1])
    macd_hist = macd_fast - macd_slow

    px = float(c.iloc[-1])
    ema20_val = float(sub["EMA20"].iloc[-1])
    atr20_val = float(sub["ATR20"].iloc[-1]) if not np.isnan(sub["ATR20"].iloc[-1]) else 0.0
    sup = round(float(sub["Low"].tail(20).min()), 4 if px < 10 else 2)
    res = round(float(sub["High"].tail(20).max()), 4 if px < 10 else 2)
    sl_mult = 2.0 if is_crypto else 1.5
    inv = round(px - sl_mult * atr20_val, 4 if px < 10 else 2)

    if px > ema20_val and macd_hist > 0:
        setup, verdict = "20 EMA Pullback", "LONG"
        wyckoff = "Phase D Markup"
        reason = f"{tf_name} 站穩 20 EMA ({ema20_val:.2f}) 之上且 Modified MACD 柱狀圖轉正 ({macd_hist:+.2f})。"
    elif float(sub["Low"].iloc[-1]) < sup and px > sup:
        setup, verdict = "Failure Test", "LONG"
        wyckoff = "Phase C Spring"
        reason = f"{tf_name} 假跌破 {sup} 後收盤收回區間內，出現 Failure Test 訊號。"
    else:
        setup, verdict = "NONE", "WAIT"
        wyckoff = "Phase A/B 橫行區"
        reason = f"{tf_name} 現價 {px:.2f} 未滿足 20 EMA Pullback 或 Failure Test 雙重確認，維持觀望。"

    dec = 4 if px < 10 else 2
    bars, ema_pts, seen_ts = [], [], set()
    for idx, row in sub.sort_index().iterrows():
        ts = int(idx.timestamp())
        if ts in seen_ts:
            continue
        o, h, l, cl = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
        if any(np.isnan(v) for v in (o, h, l, cl)):
            continue
        seen_ts.add(ts)
        bars.append({"time": ts, "open": round(o, dec), "high": round(h, dec), "low": round(l, dec), "close": round(cl, dec)})
        e20 = float(row["EMA20"])
        if not np.isnan(e20):
            ema_pts.append({"time": ts, "value": round(e20, dec)})

    return {
        "bars": bars,
        "ema20": ema_pts,
        "support": sup,
        "resistance": res,
        "invalidation": inv,
        "macd_hist": round(macd_hist, 4 if px < 10 else 2),
        "wyckoff": wyckoff,
        "setup": setup,
        "verdict": verdict,
        "reason": reason,
        "macro_direction": macro_dir,
        "playbook_source": pb_src,
        "htf_gr06_aligned": htf_aligned,
    }


def export_all_markets() -> dict:
    markets_out = {}
    opportunities = []

    for cat, items in WATCHLIST.items():
        markets_out[cat] = []
        for item in items:
            sym = item["symbol"]
            is_crypto = cat == "加密"
            df_1d = pd.DataFrame()
            if sym == "GC=F" and (DATA_DIR / "GCF_1D.csv").exists():
                df_1d = _clean(pd.read_csv(DATA_DIR / "GCF_1D.csv", index_col=0, parse_dates=True))
            if df_1d.empty:
                df_1d = _clean(yf.download(sym, period="1y", interval="1d", auto_adjust=True, progress=False, timeout=5))

            if df_1d.empty or len(df_1d) < 30:
                continue

            df_1d = add_indicators(df_1d)
            df_4h = _synth_from_df(df_1d, 4, 14400)
            df_1h = _synth_from_df(df_4h, 4, 3600)
            df_30m = _synth_from_df(df_1h, 2, 1800)
            df_15m = _synth_from_df(df_30m, 2, 900)

            px1d = float(df_1d["Close"].iloc[-1])
            macro_dir = "RANGE"
            if len(df_1d) > 200:
                if px1d > float(df_1d["EMA200"].iloc[-1]) and float(df_1d["EMA20"].iloc[-1]) > float(df_1d["EMA50"].iloc[-1]):
                    macro_dir = "BULLISH"
                elif px1d < float(df_1d["EMA200"].iloc[-1]):
                    macro_dir = "BEARISH"

            h4_comp = bool(df_4h["ATR5"].iloc[-1] < df_4h["ATR20"].iloc[-1]) if (not df_4h.empty and "ATR5" in df_4h.columns) else False
            htf_aligned = bool(macro_dir == "BULLISH" and h4_comp)

            tfs = {
                "15m": _tf_payload(df_15m, "15m", macro_dir, is_crypto, htf_aligned),
                "30m": _tf_payload(df_30m, "30m", macro_dir, is_crypto, htf_aligned),
                "1H": _tf_payload(df_1h, "1H", macro_dir, is_crypto, htf_aligned),
                "4H": _tf_payload(df_4h, "4H", macro_dir, is_crypto, htf_aligned),
                "1D": _tf_payload(df_1d, "1D", macro_dir, is_crypto, htf_aligned),
            }
            if tfs["1D"]["verdict"] in ("LONG", "SHORT") or tfs["4H"]["verdict"] in ("LONG", "SHORT"):
                opportunities.append(
                    {
                        "category": cat,
                        "symbol": sym,
                        "name": item["name"],
                        "scout": item["scout"],
                        "verdict_1d": tfs["1D"]["verdict"],
                        "verdict_4h": tfs["4H"]["verdict"],
                        "macro": macro_dir,
                    }
                )
            markets_out[cat].append(
                {
                    "symbol": sym,
                    "name": item["name"],
                    "scout": item["scout"],
                    "macro_direction": macro_dir,
                    "timeframes": tfs,
                }
            )

    payload = {
        "updated_at": datetime.now(HKT).strftime("%Y-%m-%d %H:%M:%S HKT"),
        "opportunities": opportunities,
        "markets": markets_out,
    }
    out_path = BASE_DIR / "market_mtf_data.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"Exported {out_path} with {sum(len(v) for v in markets_out.values())} symbols, {len(opportunities)} opportunities.")
    return payload


if __name__ == "__main__":
    export_all_markets()
