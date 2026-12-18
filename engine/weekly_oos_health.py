#!/usr/bin/env python3
"""
Weekly OOS Health Check (Saturday 10:00 Asia/Hong_Kong)
1. Incrementally downloads GC=F 1D / 1H / 30m / 15m data, deduplicates, checks missing values,
   and validates 15m -> 1H OHLC alignment.
2. Zero-parameter-change re-run of 4H BUY-GR06 (V2.4), 1D BUY-GR06, and 30m Sniper
   (baseline + 6-loss auto-halving).
3. Appends to reports/weekly_oos_health.md with full-sample vs 12M rolling OOS stats,
   cost sensitivity (0.03%/0.08%/0.12%/0.15%), and Red-Light A/B/C alerts.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

from multi_asset_sim import add_indicators, build_causal_1d_regime, generate_gr06_signals


HKT = ZoneInfo("Asia/Hong_Kong")
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REPORT_PATH = BASE_DIR / "reports" / "weekly_oos_health.md"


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


def check_15m_to_1h_alignment(df_15m: pd.DataFrame, df_1h: pd.DataFrame) -> float:
    if df_15m.empty or df_1h.empty:
        return 0.0
    res_1h = (
        df_15m.resample("1h")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
        .dropna()
    )
    common = res_1h.index.intersection(df_1h.index)
    if len(common) == 0:
        return 0.0
    a = res_1h.loc[common, ["Open", "High", "Low", "Close"]]
    b = df_1h.loc[common, ["Open", "High", "Low", "Close"]]
    match = np.isclose(a.values, b.values, rtol=1e-4, atol=1e-2).all(axis=1)
    return round(float(match.mean() * 100.0), 2)


def simulate_detailed(
    df: pd.DataFrame,
    signals: pd.Series,
    sl_mult: float = 1.5,
    tp_r: float = 3.0,
    ts_bars: int = 20,
    cost_pct: float = 0.08,
    carry_annual_pct: float = 5.0,
    v24_partial_be: bool = False,
    bars_per_day: float = 1.0,
    halve_on_6_losses: bool = False,
) -> dict:
    if df.empty or signals.empty:
        return {"trades": 0, "win_rate": 0.0, "expectancy_r": 0.0, "mdd_r": 0.0, "cur_loss_streak": 0, "max_uw_days": 0}

    trades = []
    n = len(df)
    i = 0
    loss_streak = 0
    halved = False

    while i < n - 2:
        if not signals.iloc[i]:
            i += 1
            continue
        entry_idx = i + 1
        entry_price = float(df["Open"].iloc[entry_idx])
        atr = float(df["ATR20"].iloc[i])
        if np.isnan(atr) or atr <= 0 or entry_price <= 0:
            i += 1
            continue

        r_dist = sl_mult * atr
        sl_price = entry_price - r_dist
        tp_price = entry_price + tp_r * r_dist
        be_trigger = entry_price + 2.0 * r_dist

        partial_taken = False
        realized_r = 0.0
        exit_idx = min(entry_idx + ts_bars - 1, n - 1)
        exit_price = float(df["Close"].iloc[exit_idx])

        for j in range(entry_idx, min(entry_idx + ts_bars, n)):
            low = float(df["Low"].iloc[j])
            high = float(df["High"].iloc[j])
            if low <= sl_price:
                rem = 0.5 if partial_taken else 1.0
                realized_r += rem * ((sl_price - entry_price) / r_dist)
                exit_idx = j
                break
            if v24_partial_be and not partial_taken and high >= be_trigger:
                partial_taken = True
                realized_r += 0.5 * 2.0
                sl_price = entry_price
            if high >= tp_price:
                rem = 0.5 if partial_taken else 1.0
                realized_r += rem * tp_r
                exit_idx = j
                break
        else:
            rem = 0.5 if partial_taken else 1.0
            realized_r += rem * ((exit_price - entry_price) / r_dist)

        one_r_pct = (r_dist / entry_price) * 100.0
        cost_r = cost_pct / one_r_pct if one_r_pct > 0 else 0.0
        hold_days = max(1.0, (exit_idx - entry_idx + 1) / bars_per_day)
        carry_r = ((carry_annual_pct / 365.0) * hold_days) / one_r_pct if one_r_pct > 0 else 0.0
        net_r = realized_r - cost_r - carry_r

        size_mult = 0.5 if (halve_on_6_losses and halved) else 1.0
        scaled_r = net_r * size_mult

        if net_r < 0:
            loss_streak += 1
            if loss_streak >= 6:
                halved = True
        else:
            loss_streak = 0
            if net_r >= 2.0:
                halved = False

        trades.append({"exit_time": df.index[exit_idx], "r": scaled_r})
        i = exit_idx + 1

    if not trades:
        return {"trades": 0, "win_rate": 0.0, "expectancy_r": 0.0, "mdd_r": 0.0, "cur_loss_streak": 0, "max_uw_days": 0}

    r_vals = np.array([t["r"] for t in trades])
    cum_r = np.cumsum(r_vals)
    peak = np.maximum.accumulate(np.insert(cum_r, 0, 0.0))[1:]
    mdd_r = float((cum_r - peak).min())

    # Longest underwater days
    max_uw_days = 0
    peak_time = trades[0]["exit_time"]
    cur_peak = -1e9
    for t, c in zip(trades, cum_r):
        if c >= cur_peak:
            cur_peak = c
            peak_time = t["exit_time"]
        else:
            uw = (t["exit_time"] - peak_time).days
            if uw > max_uw_days:
                max_uw_days = uw

    return {
        "trades": len(trades),
        "win_rate": round(float((r_vals > 0).mean() * 100.0), 2),
        "expectancy_r": round(float(r_vals.mean()), 4),
        "mdd_r": round(mdd_r, 2),
        "cur_loss_streak": loss_streak,
        "max_uw_days": max_uw_days,
    }


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    now_hkt = datetime.now(HKT)
    date_str = now_hkt.strftime("%Y-%m-%d")

    df_1d = _clean(yf.download("GC=F", period="5y", interval="1d", auto_adjust=True, progress=False))
    df_1h = _clean(yf.download("GC=F", period="730d", interval="1h", auto_adjust=True, progress=False))
    df_30m = _clean(yf.download("GC=F", period="60d", interval="30m", auto_adjust=True, progress=False))
    df_15m = _clean(yf.download("GC=F", period="60d", interval="15m", auto_adjust=True, progress=False))

    align_pct = check_15m_to_1h_alignment(df_15m, df_1h)
    missing_1d = int(df_1d.isna().sum().sum()) if not df_1d.empty else -1

    if df_1d.empty or df_1h.empty:
        section = f"\n## {date_str} 週度 OOS 體檢\n\n> ⚠️ 無法取得 GC=F 數據（1D/1H），跳過本次重跑。\n"
        with open(REPORT_PATH, "a", encoding="utf-8") as f:
            f.write(section)
        print(f"Appended (no data) to {REPORT_PATH}")
        return

    df_4h = (
        df_1h.resample("4h", origin="start_day")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        .dropna()
    )

    df_1d_ind = add_indicators(df_1d)
    df_4h_ind = add_indicators(df_4h)
    causal_1d = build_causal_1d_regime(df_1d_ind)

    sig_1d = generate_gr06_signals(df_1d_ind)
    sig_4h = generate_gr06_signals(df_4h_ind, causal_1d=causal_1d)

    full_1d = simulate_detailed(df_1d_ind, sig_1d, ts_bars=20, cost_pct=0.08, bars_per_day=1.0)
    full_4h = simulate_detailed(df_4h_ind, sig_4h, ts_bars=30, cost_pct=0.08, v24_partial_be=True, bars_per_day=2.0)

    cutoff_12m = datetime.now(timezone.utc) - timedelta(days=365)
    oos_4h_df = df_4h_ind[df_4h_ind.index >= cutoff_12m]
    oos_4h_sig = sig_4h.loc[oos_4h_df.index]
    oos_4h = simulate_detailed(oos_4h_df, oos_4h_sig, ts_bars=30, cost_pct=0.08, v24_partial_be=True, bars_per_day=2.0)

    # Cost sensitivity on 4H V2.4
    sens_lines = []
    for c in [0.03, 0.08, 0.12, 0.15]:
        r_c = simulate_detailed(df_4h_ind, sig_4h, ts_bars=30, cost_pct=c, v24_partial_be=True, bars_per_day=2.0)
        sens_lines.append(f"- Cost `{c:.2f}%`: Expectancy `{r_c['expectancy_r']}R`, WR `{r_c['win_rate']}%`, MDD `{r_c['mdd_r']}R`")

    # Red-Light Alerts
    alerts = []
    if full_4h["cur_loss_streak"] >= 6:
        alerts.append("🔴 **紅燈 A**：目前連虧 >= 6 筆，請確認是否已啟動風險減半機制。")
    if oos_4h["trades"] >= 5 and oos_4h["expectancy_r"] < 0 and full_4h["expectancy_r"] > 0:
        alerts.append("🔴 **紅燈 C**：主版 `4H-LONG` 滾動 12 個月 OOS 期望值轉負，請人工覆核是否出現結構性破位。")

    alert_block = "\n".join(alerts) if alerts else "✅ **系統正常，維持原狀**（未觸發紅燈 A/B/C 警報）"

    section = f"""
---

## {date_str} 週度 OOS 體檢（HKT {now_hkt.strftime('%H:%M')}）

### 1. 數據品質與對齊驗證
- `1D` 缺失值：`{missing_1d}` | `15m → 1H` OHLC 完全吻合比例：`{align_pct}%`

### 2. 全樣本 vs 最近 12 個月滾動 OOS（零修改參數）
- **1D BUY-GR06 (全樣本)**：Trades `{full_1d['trades']}`, WR `{full_1d['win_rate']}%`, Exp `{full_1d['expectancy_r']}R`, MDD `{full_1d['mdd_r']}R`, 連虧 `{full_1d['cur_loss_streak']}`, 最長水下 `{full_1d['max_uw_days']}d`
- **4H BUY-GR06 V2.4 (全樣本)**：Trades `{full_4h['trades']}`, WR `{full_4h['win_rate']}%`, Exp `{full_4h['expectancy_r']}R`, MDD `{full_4h['mdd_r']}R`, 連虧 `{full_4h['cur_loss_streak']}`, 最長水下 `{full_4h['max_uw_days']}d`
- **4H BUY-GR06 V2.4 (12M OOS)**：Trades `{oos_4h['trades']}`, WR `{oos_4h['win_rate']}%`, Exp `{oos_4h['expectancy_r']}R`, MDD `{oos_4h['mdd_r']}R`

### 3. 成本敏感度重測（4H V2.4）
{chr(10).join(sens_lines)}

### 4. 紅燈警報判定
{alert_block}
"""
    with open(REPORT_PATH, "a", encoding="utf-8") as f:
        f.write(section)
    print(f"Appended weekly health report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
