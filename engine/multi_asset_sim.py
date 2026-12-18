#!/usr/bin/env python3
"""
Multi-Asset Horizontal Simulation Engine (xau-trading-lab)
Strictly adheres to AGENTS.md & playbook_rules_v24_v11.md:
- Next Open execution
- 0.08% round-trip cost (1D/4H), 0.03% + 0.08%/0.12%/0.15% stress tests (30m Sniper)
- 5% annualized long carry cost
- +1 day causal shift for 1D indicators (no lookahead bias)
- Identical strategy logic across all assets (no per-asset parameter tuning)
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf


DEFAULT_SYMBOLS = ["QQQ", "SPY", "SLV"]
EXTENSIBLE_SYMBOLS = ["GLD", "BTC-USD", "TLT"]


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={c: str(c).strip().title() for c in df.columns})
    req = ["Open", "High", "Low", "Close", "Volume"]
    for col in req:
        if col not in df.columns:
            return pd.DataFrame()
    df = df[req].copy()
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    return df


def fetch_asset_data(symbol: str) -> Dict[str, pd.DataFrame]:
    """Fetch 1D (max), 4H (from 1h 730d), 30m (60d), 15m (60d) from yfinance."""
    data = {}

    df_1d = _clean_df(yf.download(symbol, period="max", interval="1d", auto_adjust=True, progress=False))
    data["1D"] = df_1d

    df_1h = _clean_df(yf.download(symbol, period="730d", interval="1h", auto_adjust=True, progress=False))
    if not df_1h.empty:
        df_4h = (
            df_1h.resample("4h", origin="start_day")
            .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
            .dropna(subset=["Open", "High", "Low", "Close"])
        )
        data["4H"] = df_4h
    else:
        data["4H"] = pd.DataFrame()

    df_30m = _clean_df(yf.download(symbol, period="60d", interval="30m", auto_adjust=True, progress=False))
    data["30m"] = df_30m

    df_15m = _clean_df(yf.download(symbol, period="60d", interval="15m", auto_adjust=True, progress=False))
    data["15m"] = df_15m

    return data


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or len(df) < 30:
        return df
    out = df.copy()
    out["EMA20"] = out["Close"].ewm(span=20, adjust=False).mean()
    out["EMA50"] = out["Close"].ewm(span=50, adjust=False).mean()
    out["EMA200"] = out["Close"].ewm(span=200, adjust=False).mean()

    prev_close = out["Close"].shift(1)
    tr = pd.concat(
        [
            out["High"] - out["Low"],
            (out["High"] - prev_close).abs(),
            (out["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["ATR20"] = tr.rolling(20).mean()
    out["ATR5"] = tr.rolling(5).mean()
    out["ATR20_pct"] = (out["ATR20"] / out["Close"]) * 100.0
    out["prev20_high"] = out["High"].rolling(20).max().shift(1)
    return out


def compute_friction_table(data: Dict[str, pd.DataFrame]) -> Dict[str, dict]:
    """Compute ATR20 median (%) and 0.03%/0.08%/0.12% cost as % of 1R (1.5*ATR20)."""
    table = {}
    for tf, df in data.items():
        if df.empty or "ATR20_pct" not in df.columns:
            continue
        valid = df["ATR20_pct"].dropna()
        if valid.empty:
            continue
        med_atr_pct = float(valid.median())
        one_r_pct = 1.5 * med_atr_pct
        table[tf] = {
            "bars": int(len(df)),
            "start": str(df.index.min().date()),
            "end": str(df.index.max().date()),
            "atr20_median_pct": round(med_atr_pct, 4),
            "one_r_pct": round(one_r_pct, 4),
            "cost_003_pct_of_1r": round((0.03 / one_r_pct) * 100.0, 2) if one_r_pct > 0 else None,
            "cost_008_pct_of_1r": round((0.08 / one_r_pct) * 100.0, 2) if one_r_pct > 0 else None,
            "cost_012_pct_of_1r": round((0.12 / one_r_pct) * 100.0, 2) if one_r_pct > 0 else None,
        }
    return table


def build_causal_1d_regime(df_1d: pd.DataFrame) -> pd.Series:
    """Strictly +1 day shifted 1D regime: True if 1D Close > EMA200 and EMA20 > EMA50."""
    if df_1d.empty:
        return pd.Series(dtype=bool)
    regime = (df_1d["Close"] > df_1d["EMA200"]) & (df_1d["EMA20"] > df_1d["EMA50"])
    # Strict +1 day causal shift
    shifted = regime.shift(1).fillna(False)
    shifted.index = shifted.index.normalize()
    return shifted


def generate_gr06_signals(df: pd.DataFrame, causal_1d: Optional[pd.Series] = None) -> pd.Series:
    """
    Grimes GR-06 Pullback Long:
    - Trend UP (1D causal if provided, else local EMA20 > EMA50 & Close > EMA200)
    - Prior impulse touched EMA20 + 2.25*ATR20 within last 3..10 bars
    - Pullback holds near EMA20, volatility contraction (ATR5 < ATR20), bullish close
    """
    if df.empty or len(df) < 210:
        return pd.Series(False, index=df.index)

    if causal_1d is not None and not causal_1d.empty:
        bar_dates = df.index.normalize()
        trend_ok = bar_dates.map(lambda d: bool(causal_1d.get(d, False)))
        trend_ok = pd.Series(trend_ok, index=df.index)
    else:
        trend_ok = (df["Close"] > df["EMA200"]) & (df["EMA20"] > df["EMA50"])

    impulse = df["High"] >= (df["EMA20"] + 2.25 * df["ATR20"])
    # Impulse occurred 3 to 10 bars ago
    impulse_window = impulse.shift(3).rolling(8).max().fillna(0).astype(bool)

    hold_ema = (df["Low"] <= df["EMA20"] * 1.015) & (df["Close"] >= df["EMA20"] * 0.99)
    vol_contract = df["ATR5"] < df["ATR20"]
    bull_trigger = df["Close"] > df["Open"]

    signals = trend_ok & impulse_window & hold_ema & vol_contract & bull_trigger
    return signals.fillna(False)


def simulate_trades(
    df: pd.DataFrame,
    signals: pd.Series,
    sl_mult: float = 1.5,
    tp_r: float = 3.0,
    ts_bars: int = 20,
    cost_pct: float = 0.08,
    carry_annual_pct: float = 5.0,
    v24_partial_be: bool = False,
    bars_per_day: float = 1.0,
) -> Dict:
    """Simulate trades with Next Open execution, exact SL/TP/TS, round-trip cost, and 5% carry."""
    if df.empty or signals.empty:
        return {"trades": 0, "win_rate": 0.0, "expectancy_r": 0.0, "total_r": 0.0, "mdd_r": 0.0, "top_year_share": 0.0}

    trades = []
    n = len(df)
    i = 0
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
                sl_r = (sl_price - entry_price) / r_dist
                realized_r += rem * sl_r
                exit_idx = j
                break

            if v24_partial_be and not partial_taken and high >= be_trigger:
                partial_taken = True
                realized_r += 0.5 * 2.0
                sl_price = entry_price  # Move SL to BE

            if high >= tp_price:
                rem = 0.5 if partial_taken else 1.0
                realized_r += rem * tp_r
                exit_idx = j
                break
        else:
            # Time stop
            rem = 0.5 if partial_taken else 1.0
            ts_r = (exit_price - entry_price) / r_dist
            realized_r += rem * ts_r

        # Subtract friction: round-trip cost + 5% annualized carry
        one_r_pct = (r_dist / entry_price) * 100.0
        cost_r = cost_pct / one_r_pct if one_r_pct > 0 else 0.0
        hold_days = max(1.0, (exit_idx - entry_idx + 1) / bars_per_day)
        carry_pct = (carry_annual_pct / 365.0) * hold_days
        carry_r = carry_pct / one_r_pct if one_r_pct > 0 else 0.0

        net_r = realized_r - cost_r - carry_r
        trades.append(
            {
                "entry_time": str(df.index[entry_idx]),
                "year": int(df.index[entry_idx].year),
                "net_r": net_r,
            }
        )
        i = exit_idx + 1

    if not trades:
        return {"trades": 0, "win_rate": 0.0, "expectancy_r": 0.0, "total_r": 0.0, "mdd_r": 0.0, "top_year_share": 0.0}

    r_vals = np.array([t["net_r"] for t in trades])
    wins = int((r_vals > 0).sum())
    win_rate = (wins / len(r_vals)) * 100.0
    expectancy_r = float(r_vals.mean())
    total_r = float(r_vals.sum())

    cum_r = np.cumsum(r_vals)
    peak = np.maximum.accumulate(np.insert(cum_r, 0, 0.0))[1:]
    dd = cum_r - peak
    mdd_r = float(dd.min()) if len(dd) > 0 else 0.0

    # Annual concentration
    by_year = {}
    for t in trades:
        by_year[t["year"]] = by_year.get(t["year"], 0.0) + t["net_r"]
    top_year_r = max(by_year.values()) if by_year else 0.0
    top_year_share = (top_year_r / total_r * 100.0) if total_r > 0 else 0.0

    return {
        "trades": len(trades),
        "win_rate": round(win_rate, 2),
        "expectancy_r": round(expectancy_r, 4),
        "total_r": round(total_r, 2),
        "mdd_r": round(mdd_r, 2),
        "top_year_share": round(top_year_share, 1),
    }


def run_symbol(symbol: str, output_dir: Path) -> Dict:
    data = fetch_asset_data(symbol)
    for tf in list(data.keys()):
        data[tf] = add_indicators(data[tf])

    friction = compute_friction_table(data)
    causal_1d = build_causal_1d_regime(data["1D"])

    # 1. 1D BUY-GR06
    sig_1d = generate_gr06_signals(data["1D"])
    res_1d = simulate_trades(
        data["1D"], sig_1d, sl_mult=1.5, tp_r=3.0, ts_bars=20, cost_pct=0.08, v24_partial_be=False, bars_per_day=1.0
    )

    # 2. 4H BUY-GR06 (Baseline vs V2.4)
    sig_4h = generate_gr06_signals(data["4H"], causal_1d=causal_1d)
    res_4h_base = simulate_trades(
        data["4H"], sig_4h, sl_mult=1.5, tp_r=3.0, ts_bars=30, cost_pct=0.08, v24_partial_be=False, bars_per_day=2.0
    )
    res_4h_v24 = simulate_trades(
        data["4H"], sig_4h, sl_mult=1.5, tp_r=3.0, ts_bars=30, cost_pct=0.08, v24_partial_be=True, bars_per_day=2.0
    )

    # 3. 30m Sniper (if >= 200 bars)
    res_30m = {}
    df_30m = data["30m"]
    if not df_30m.empty and len(df_30m) >= 200 and not data["4H"].empty:
        # Map 4H compression & prev20_high to 30m
        df_4h = data["4H"]
        comp_4h = (df_4h["ATR5"] < df_4h["ATR20"]).reindex(df_30m.index, method="ffill").fillna(False)
        p20_4h = df_4h["prev20_high"].reindex(df_30m.index, method="ffill")
        d1_ok = pd.Series(df_30m.index.normalize().map(lambda d: bool(causal_1d.get(d, False))), index=df_30m.index)
        utc_ok = (df_30m.index.hour >= 7) & (df_30m.index.hour < 19)
        sig_30m = d1_ok & comp_4h & utc_ok & (df_30m["Close"] > p20_4h)

        for cost in [0.03, 0.08, 0.12, 0.15]:
            res_30m[f"cost_{cost:.2f}"] = simulate_trades(
                df_30m, sig_30m, sl_mult=1.5, tp_r=3.0, ts_bars=30, cost_pct=cost, v24_partial_be=False, bars_per_day=13.0
            )

    result = {
        "symbol": symbol,
        "friction_table": friction,
        "1D_BUY_GR06": res_1d,
        "4H_BUY_GR06_baseline": res_4h_base,
        "4H_BUY_GR06_v24": res_4h_v24,
        "30m_Sniper": res_30m,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{symbol}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return result


def main():
    parser = argparse.ArgumentParser(description="Multi-Asset Horizontal Simulation Engine")
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS, help="Symbols to test")
    parser.add_argument("--output-dir", default="data/sim_results", help="Directory for JSON outputs")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    for sym in args.symbols:
        print(f"Running simulation for {sym}...")
        res = run_symbol(sym, out_dir)
        print(f"Done {sym}: 1D={res['1D_BUY_GR06']}, 4H_V24={res['4H_BUY_GR06_v24']}")


if __name__ == "__main__":
    main()
