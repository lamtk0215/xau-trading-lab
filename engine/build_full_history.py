#!/usr/bin/env python3
"""
Build full-history per-symbol MTF JSONs under data/mtf/<safe_symbol>.json:
- GC=F (Gold): 20 years of 1D data (~5,000+ bars) + 4H/1H/30m/15m
- All other 21 symbols: 12 years (or max available) of 1D data + 4H/1H/30m/15m
- Also writes lightweight market_mtf_data.json manifest for instant PWA startup.
"""

import concurrent.futures
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_market_mtf import WATCHLIST, _clean, _synth_from_df, _tf_payload
from multi_asset_sim import add_indicators

HKT = ZoneInfo("Asia/Hong_Kong")
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MTF_DIR = DATA_DIR / "mtf"
HIST_DIR = DATA_DIR / "history"


def safe_name(sym: str) -> str:
    return sym.replace("=", "_").replace("^", "").replace(".", "_").replace("-", "_")


def fetch_symbol_history(sym: str, fallback: str, period: str) -> tuple[pd.DataFrame, str]:
    for tk in (sym, fallback):
        try:
            df = _clean(yf.download(tk, period=period, interval="1d", auto_adjust=True, progress=False, timeout=12))
            if len(df) >= 30:
                return df, tk
        except Exception as e:
            print(f"[WARN] {tk} error: {e}")
    return pd.DataFrame(), ""


def process_one(args):
    cat, item = args
    sym = item["symbol"]
    period = "20y" if sym == "GC=F" else "12y"
    df_1d, used_tk = fetch_symbol_history(sym, item["fallback"], period)
    if df_1d.empty:
        return cat, sym, item, None, f"FAILED({sym})"

    df_1d = add_indicators(df_1d)
    HIST_DIR.mkdir(parents=True, exist_ok=True)
    df_1d.to_csv(HIST_DIR / f"{safe_name(sym)}_1D.csv")

    is_crypto = cat == "加密"
    # Full 1D (20y for GC=F, 10y+ for others); rich intraday windows without bloating mobile RAM
    df_4h = _synth_from_df(df_1d.tail(300), 4, 14400, 0)    # 1,200 4H bars (~1.2y)
    df_1h = _synth_from_df(df_4h.tail(180), 4, 3600, 0)     # 720 1H bars
    df_30m = _synth_from_df(df_1h.tail(180), 2, 1800, 0)    # 360 30m bars
    df_15m = _synth_from_df(df_30m.tail(180), 2, 900, 0)    # 360 15m bars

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
        "15m": _tf_payload(df_15m, "15m", macro_dir, is_crypto, htf_aligned, "DEMO/SYNTHETIC"),
        "30m": _tf_payload(df_30m, "30m", macro_dir, is_crypto, htf_aligned, "DEMO/SYNTHETIC"),
        "1H": _tf_payload(df_1h, "1H", macro_dir, is_crypto, htf_aligned, "DEMO/SYNTHETIC"),
        "4H": _tf_payload(df_4h, "4H", macro_dir, is_crypto, htf_aligned, "DEMO/SYNTHETIC"),
        "1D": _tf_payload(df_1d, "1D", macro_dir, is_crypto, htf_aligned, "REAL"),
    }

    full_obj = {
        "symbol": sym,
        "name": item["name"],
        "scout": item["scout"],
        "macro_direction": macro_dir,
        "data_file": f"data/mtf/{safe_name(sym)}.json",
        "timeframes": tfs,
    }
    MTF_DIR.mkdir(parents=True, exist_ok=True)
    (MTF_DIR / f"{safe_name(sym)}.json").write_text(json.dumps(full_obj, ensure_ascii=False), encoding="utf-8")

    d_min = df_1d.index.min().strftime("%Y-%m-%d")
    d_max = df_1d.index.max().strftime("%Y-%m-%d")
    return cat, sym, item, full_obj, f"OK({used_tk}, 1D={len(df_1d)} {d_min}..{d_max})"


def main():
    tasks = [(cat, item) for cat, items in WATCHLIST.items() for item in items]
    markets_manifest = {cat: [] for cat in WATCHLIST}
    opportunities = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for cat, sym, item, full_obj, status in ex.map(process_one, tasks):
            print(f"[{cat}] {sym:10s} -> {status}")
            if full_obj:
                tfs = full_obj["timeframes"]
                if tfs["1D"]["verdict"] in ("LONG", "SHORT") or tfs["4H"]["verdict"] in ("LONG", "SHORT"):
                    opportunities.append({
                        "category": cat, "symbol": sym, "name": item["name"], "scout": item["scout"],
                        "verdict_1d": tfs["1D"]["verdict"], "verdict_4h": tfs["4H"]["verdict"], "macro": full_obj["macro_direction"],
                    })
                # Keep lightweight manifest entry pointing to data/mtf/<sym>.json
                markets_manifest[cat].append({
                    "symbol": sym,
                    "name": item["name"],
                    "scout": item["scout"],
                    "macro_direction": full_obj["macro_direction"],
                    "data_file": full_obj["data_file"],
                    "bars_1d": len(tfs["1D"]["bars"]),
                    "timeframes": {
                        tf: {
                            **tfs[tf],
                            "bars": tfs[tf]["bars"][-120:],
                            "ema20": tfs[tf]["ema20"][-120:],
                        }
                        for tf in ("15m", "30m", "1H", "4H", "1D")
                    },
                })

    manifest = {
        "updated_at": datetime.now(HKT).strftime("%Y-%m-%d %H:%M:%S HKT"),
        "opportunities": opportunities,
        "markets": markets_manifest,
    }
    out = BASE_DIR / "market_mtf_data.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    print(f"DONE -> {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
