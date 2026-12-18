#!/usr/bin/env python3
"""
London / US Session 30m Sniper Check (Mon-Fri 16:30 & 21:00 Asia/Hong_Kong)
- Checks NFP / CPI / FOMC +/- 30 min blackout window
- Checks if 4H BUY-GR06 is ready; if not, outputs 【禁開｜禁止 30m SOLO 獨立開倉】
- If 4H ready, checks 30m close > 4H prev20_high trigger and reminds risk limits
"""

from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf


HKT = ZoneInfo("Asia/Hong_Kong")
BASE_DIR = Path(__file__).resolve().parent.parent
BRIEF_DIR = BASE_DIR / "reports" / "daily_brief"

# Optional manual/updated macro event UTC timestamps (YYYY-MM-DD HH:MM)
BLACKOUT_EVENTS_UTC = []


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={c: str(c).strip().title() for c in df.columns})
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index, utc=True)
    return df[~df.index.duplicated(keep="first")].sort_index().dropna()


def in_news_blackout(now_utc: datetime) -> bool:
    for ev_str in BLACKOUT_EVENTS_UTC:
        ev = datetime.strptime(ev_str, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        if abs((now_utc - ev).total_seconds()) <= 1800:
            return True
    return False


def main():
    BRIEF_DIR.mkdir(parents=True, exist_ok=True)
    now_hkt = datetime.now(HKT)
    now_utc = datetime.now(timezone.utc)
    date_str = now_hkt.strftime("%Y-%m-%d")
    time_tag = now_hkt.strftime("%H%M")
    out_path = BRIEF_DIR / f"{date_str}_{time_tag}_sniper.md"

    if in_news_blackout(now_utc):
        out_path.write_text(
            f"# 短線 Sniper 檢查 — {date_str} {now_hkt.strftime('%H:%M')} HKT\n\n"
            f"## 狀態：【禁開｜新聞黑窗】\n\n"
            f"- 處於 NFP / CPI / FOMC 公佈前後 ±30 分鐘內，依 Playbook 嚴禁開立 `30m Sniper`。\n",
            encoding="utf-8",
        )
        print(f"Saved (blackout): {out_path}")
        return

    df_1d = _clean(yf.download("GC=F", period="1y", interval="1d", auto_adjust=True, progress=False))
    df_1h = _clean(yf.download("GC=F", period="60d", interval="1h", auto_adjust=True, progress=False))
    df_30m = _clean(yf.download("GC=F", period="15d", interval="30m", auto_adjust=True, progress=False))

    if df_1d.empty or df_1h.empty or df_30m.empty:
        out_path.write_text(
            f"# 短線 Sniper 檢查 — {date_str} {now_hkt.strftime('%H:%M')} HKT\n\n"
            f"> ⚠️ 無法取得完整 GC=F 日內數據。\n",
            encoding="utf-8",
        )
        print(f"Saved (no data): {out_path}")
        return

    df_4h = (
        df_1h.resample("4h", origin="start_day")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        .dropna()
    )

    d1_ema20 = df_1d["Close"].ewm(span=20, adjust=False).mean().iloc[-1]
    d1_ema50 = df_1d["Close"].ewm(span=50, adjust=False).mean().iloc[-1]
    d1_ema200 = df_1d["Close"].ewm(span=200, adjust=False).mean().iloc[-1]
    d1_ok = bool((df_1d["Close"].iloc[-1] > d1_ema200) and (d1_ema20 > d1_ema50))

    prev_c = df_4h["Close"].shift(1)
    tr4 = pd.concat(
        [df_4h["High"] - df_4h["Low"], (df_4h["High"] - prev_c).abs(), (df_4h["Low"] - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    atr20_4h = tr4.rolling(20).mean().iloc[-1]
    atr5_4h = tr4.rolling(5).mean().iloc[-1]
    h4_prev20_high = df_4h["High"].rolling(20).max().shift(1).iloc[-1]
    h4_ready = bool(d1_ok and (atr5_4h < atr20_4h))

    last_30m_close = float(df_30m["Close"].iloc[-1])

    if not h4_ready:
        verdict = "【禁開｜禁止 30m SOLO 獨立開倉】"
        detail = f"1D 多頭={d1_ok}、4H 壓縮={atr5_4h < atr20_4h}。4H BUY-GR06 尚未就緒，嚴禁單獨開立 30m Sniper。"
    elif last_30m_close > h4_prev20_high:
        verdict = "【觸發｜30m Sniper 突破 4H prev20_high】"
        detail = (
            f"30m 收盤 `{last_30m_close:.2f}` > 4H prev20_high `{h4_prev20_high:.2f}`。\n"
            f"- **風控提醒**：共用 `<= 1.0%–1.5%` 主題風險額度、預設 `0.25%–0.35%`（請確認目前連虧狀態決定是否減半至 `0.125%–0.175%`）。"
        )
    else:
        verdict = "【觀察｜4H 就緒，等待 30m 突破確認】"
        detail = f"30m 收盤 `{last_30m_close:.2f}` 尚未突破 4H prev20_high `{h4_prev20_high:.2f}`。"

    report = f"""# 短線 Sniper 檢查 — {date_str} {now_hkt.strftime('%H:%M')} HKT ({now_utc.strftime('%H:%M')} UTC)

## 狀態：{verdict}

- {detail}
"""
    out_path.write_text(report, encoding="utf-8")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
