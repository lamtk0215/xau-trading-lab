#!/usr/bin/env python3
"""
Daily Macro Close Check (Tue-Sat 07:00 Asia/Hong_Kong)
Updates GC=F 1D/4H data to data/, checks 1D > 200 EMA, 1D trend,
4H BUY-GR06 compression, Modified MACD (3-10-16 SMA), and Keltner Channel.
Outputs concise report to reports/daily_brief/YYYY-MM-DD_daily_macro.md.
"""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf


HKT = ZoneInfo("Asia/Hong_Kong")
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
BRIEF_DIR = BASE_DIR / "reports" / "daily_brief"


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={c: str(c).strip().title() for c in df.columns})
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index, utc=True)
    return df[~df.index.duplicated(keep="first")].sort_index().dropna()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["EMA20"] = out["Close"].ewm(span=20, adjust=False).mean()
    out["EMA50"] = out["Close"].ewm(span=50, adjust=False).mean()
    out["EMA200"] = out["Close"].ewm(span=200, adjust=False).mean()

    prev_c = out["Close"].shift(1)
    tr = pd.concat(
        [out["High"] - out["Low"], (out["High"] - prev_c).abs(), (out["Low"] - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    out["ATR20"] = tr.rolling(20).mean()
    out["ATR5"] = tr.rolling(5).mean()

    # Modified MACD (3-10-16 SMA)
    sma3 = out["Close"].rolling(3).mean()
    sma10 = out["Close"].rolling(10).mean()
    out["ModMACD"] = sma3 - sma10
    out["ModMACD_Sig"] = out["ModMACD"].rolling(16).mean()

    # Keltner Channel (20 EMA +/- 2.25 * ATR20)
    out["KC_Upper"] = out["EMA20"] + 2.25 * out["ATR20"]
    out["KC_Lower"] = out["EMA20"] - 2.25 * out["ATR20"]
    out["prev20_high"] = out["High"].rolling(20).max().shift(1)
    return out


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    BRIEF_DIR.mkdir(parents=True, exist_ok=True)

    now_hkt = datetime.now(HKT)
    date_str = now_hkt.strftime("%Y-%m-%d")

    df_1d = _clean(yf.download("GC=F", period="2y", interval="1d", auto_adjust=True, progress=False))
    df_1h = _clean(yf.download("GC=F", period="90d", interval="1h", auto_adjust=True, progress=False))
    df_4h = (
        df_1h.resample("4h", origin="start_day")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        .dropna()
        if not df_1h.empty
        else pd.DataFrame()
    )

    if df_1d.empty or df_4h.empty:
        out_path = BRIEF_DIR / f"{date_str}_daily_macro.md"
        out_path.write_text(f"# 每日長線收盤檢查 ({date_str} HKT)\n\n> ⚠️ 無法取得 GC=F 數據，請檢查網路或數據源。\n", encoding="utf-8")
        print(f"Saved (no data): {out_path}")
        return

    df_1d.to_csv(DATA_DIR / "GCF_1D.csv")
    df_4h.to_csv(DATA_DIR / "GCF_4H.csv")

    d1 = add_indicators(df_1d).iloc[-1]
    h4 = add_indicators(df_4h).iloc[-1]

    above_200 = bool(d1["Close"] > d1["EMA200"])
    d1_trend_up = bool(d1["EMA20"] > d1["EMA50"])
    h4_compressed = bool(h4["ATR5"] < h4["ATR20"])
    mod_macd_bull = bool(d1["ModMACD"] > d1["ModMACD_Sig"])
    overbought_kc = bool(d1["Close"] >= d1["KC_Upper"] or h4["Close"] >= h4["KC_Upper"])

    if not above_200 or not d1_trend_up:
        status = "【今日主線建議：觀望（1D 未滿足多頭趨勢）】"
    elif overbought_kc:
        status = "【今日主線建議：觀望（觸及 Keltner 上軌，嚴禁追高）】"
    elif h4_compressed:
        status = "【今日主線建議：留意準備（1D 多頭 + 4H GR-06 壓縮就緒）】"
    else:
        status = "【今日主線建議：觀望（等待 4H 波動壓縮）】"

    report = f"""# 每日長線收盤檢查 — {date_str} (HKT {now_hkt.strftime('%H:%M')})

{status}

## 1. 客觀指標狀態（GC=F）
- **1D 收盤價**：`{d1['Close']:.2f}` | **1D 200 EMA**：`{d1['EMA200']:.2f}`（`1D > 200 EMA`: `{above_200}`）
- **1D 趨勢（EMA20 > EMA50）**：`{'UP' if d1_trend_up else 'DOWN/FLAT'}`
- **4H 波動壓縮（ATR5 < ATR20）**：`{h4_compressed}`（4H ATR5=`{h4['ATR5']:.2f}`, ATR20=`{h4['ATR20']:.2f}`）
- **Modified MACD (3-10-16 SMA)**：`{d1['ModMACD']:.2f}` vs Sig `{d1['ModMACD_Sig']:.2f}`（`{'多頭動能' if mod_macd_bull else '動能轉弱'}`）
- **Keltner 通道位置（20 EMA ± 2.25 ATR20）**：
  - 1D 上軌 `{d1['KC_Upper']:.2f}` / 中軌 `{d1['EMA20']:.2f}` / 下軌 `{d1['KC_Lower']:.2f}`
  - 追高風險：`{'⚠️ 超買區，禁止追高' if overbought_kc else '✅ 未超買'}`

## 2. 參考價位區間（僅依 Playbook 客觀條件判定，非投資建議）
- **4H EMA20 支撐區**：`{h4['EMA20']:.2f}`
- **4H prev20_high 突破參考**：`{h4['prev20_high']:.2f}`
- **4H 標準止損距離（1.5 × ATR20）**：`{1.5 * h4['ATR20']:.2f}`
"""
    out_path = BRIEF_DIR / f"{date_str}_daily_macro.md"
    out_path.write_text(report, encoding="utf-8")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
