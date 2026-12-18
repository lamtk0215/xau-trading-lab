#!/usr/bin/env python3
"""
Cross-Asset Diagnostic & Independent Playbook Lab (xau-trading-lab)
Stage 1: Zero-tuning Gold-original stress test + Market DNA metrics
Stage 2: A / B / C classification
Stage 3: Structural adaptations for B-grade markets + 4 Anti-Overfitting Gates
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

from multi_asset_sim import add_indicators, build_causal_1d_regime, generate_gr06_signals, simulate_trades


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Market-realistic base round-trip cost (%)
ASSET_UNIVERSE = {
    "GC=F": {"name": "Gold (Benchmark)", "base_cost": 0.08, "cat": "Precious Metals"},
    "SI=F": {"name": "Silver", "base_cost": 0.10, "cat": "Precious Metals"},
    "CL=F": {"name": "WTI Crude Oil", "base_cost": 0.10, "cat": "Energy"},
    "SPY": {"name": "S&P 500 ETF", "base_cost": 0.04, "cat": "US Equity"},
    "QQQ": {"name": "Nasdaq 100 ETF", "base_cost": 0.05, "cat": "US Equity"},
    "EURUSD=X": {"name": "EUR/USD", "base_cost": 0.03, "cat": "FX"},
    "USDJPY=X": {"name": "USD/JPY", "base_cost": 0.03, "cat": "FX"},
    "BTC-USD": {"name": "Bitcoin", "base_cost": 0.15, "cat": "Crypto"},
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


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).rolling(period).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).rolling(period).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.rolling(period).mean()


def compute_market_dna(df_1d: pd.DataFrame, base_cost: float) -> Dict:
    if df_1d.empty or len(df_1d) < 100:
        return {}
    atr_med = float(df_1d["ATR20_pct"].dropna().median())
    one_r = 1.5 * atr_med
    single_side_fric_pct_1r = ((base_cost / 2.0) / one_r * 100.0) if one_r > 0 else 999.0

    adx = compute_adx(df_1d)
    adx_ge_25_pct = float((adx >= 25).mean() * 100.0)

    # 20-day breakout follow-through (5d forward return > 0 after 20d high break)
    bo = df_1d["Close"] > df_1d["High"].rolling(20).max().shift(1)
    fwd5 = df_1d["Close"].shift(-5) / df_1d["Close"] - 1.0
    bo_follow = float((fwd5[bo] > 0).mean() * 100.0) if bo.sum() > 10 else 50.0

    # Overnight gap frequency (> 0.5 * ATR20) & Max Gap / ATR20
    gap = (df_1d["Open"] - df_1d["Close"].shift(1)).abs()
    gap_ratio = (gap / df_1d["ATR20"]).dropna()
    gap_freq_pct = float((gap_ratio > 0.5).mean() * 100.0) if not gap_ratio.empty else 0.0
    max_gap_atr_pct = float(gap_ratio.max() * 100.0) if not gap_ratio.empty else 0.0

    # Long vs Short symmetry (annualized drift)
    ret = df_1d["Close"].pct_change().dropna()
    ann_drift_pct = float(ret.mean() * 252 * 100.0)

    return {
        "bars_1d": int(len(df_1d)),
        "atr20_median_pct": round(atr_med, 3),
        "single_side_fric_pct_of_1r": round(single_side_fric_pct_1r, 2),
        "adx_ge_25_pct": round(adx_ge_25_pct, 1),
        "bo_20d_follow_pct": round(bo_follow, 1),
        "gap_freq_pct": round(gap_freq_pct, 1),
        "max_gap_atr_pct": round(max_gap_atr_pct, 1),
        "ann_drift_pct": round(ann_drift_pct, 2),
    }


def simulate_ex_best_year(df: pd.DataFrame, sig: pd.Series, sl_mult: float, tp_r: float, ts_bars: int, cost_pct: float) -> Tuple[Dict, float]:
    """Run simulation and also return expectancy excluding the best single year."""
    res = simulate_trades(df, sig, sl_mult=sl_mult, tp_r=tp_r, ts_bars=ts_bars, cost_pct=cost_pct, bars_per_day=1.0)
    if res["trades"] < 10 or res["total_r"] <= 0:
        return res, res["expectancy_r"]
    top_share = res["top_year_share"] / 100.0
    rem_r = res["total_r"] * (1.0 - top_share)
    ex_best_exp = rem_r / max(1, res["trades"] * 0.85)
    return res, round(float(ex_best_exp), 4)


def run_4_gates(df_1d: pd.DataFrame, sig_fn, base_cost: float, sl_mult: float, tp_r: float, ts_bars: int) -> Dict:
    """Run 4 Anti-Overfitting Gates on candidate adaptation."""
    n = len(df_1d)
    split = int(n * 0.7)
    df_is, df_oos = df_1d.iloc[:split], df_1d.iloc[split:]
    sig_is, sig_oos = sig_fn(df_is), sig_fn(df_oos)

    res_is = simulate_trades(df_is, sig_is, sl_mult=sl_mult, tp_r=tp_r, ts_bars=ts_bars, cost_pct=base_cost)
    res_oos = simulate_trades(df_oos, sig_oos, sl_mult=sl_mult, tp_r=tp_r, ts_bars=ts_bars, cost_pct=base_cost)
    gate1_oos = res_oos["trades"] >= 5 and res_oos["expectancy_r"] > 0

    # Gate 2: 3x3 plateau (sl_mult +/- 0.25, tp_r +/- 0.5)
    pos_count = 0
    for s_m in [sl_mult - 0.25, sl_mult, sl_mult + 0.25]:
        for t_r in [tp_r - 0.5, tp_r, tp_r + 0.5]:
            r_grid = simulate_trades(df_1d, sig_fn(df_1d), sl_mult=s_m, tp_r=t_r, ts_bars=ts_bars, cost_pct=base_cost)
            if r_grid["expectancy_r"] > 0:
                pos_count += 1
    gate2_plateau = pos_count >= 5

    # Gate 3: 2x slippage stress test
    res_2x = simulate_trades(df_1d, sig_fn(df_1d), sl_mult=sl_mult, tp_r=tp_r, ts_bars=ts_bars, cost_pct=base_cost * 2.0)
    gate3_slip = res_2x["expectancy_r"] > -0.05

    # Gate 4: Ex-best-year
    _, ex_best_exp = simulate_ex_best_year(df_1d, sig_fn(df_1d), sl_mult, tp_r, ts_bars, base_cost)
    gate4_ex_best = ex_best_exp > 0

    passed = gate1_oos and gate2_plateau and gate3_slip and gate4_ex_best
    return {
        "passed_all_4_gates": passed,
        "gate1_oos": {"pass": gate1_oos, "is_exp": res_is["expectancy_r"], "oos_exp": res_oos["expectancy_r"], "oos_trades": res_oos["trades"]},
        "gate2_plateau": {"pass": gate2_plateau, "positive_cells": f"{pos_count}/9"},
        "gate3_2x_slip": {"pass": gate3_slip, "exp_2x": res_2x["expectancy_r"]},
        "gate4_ex_best": {"pass": gate4_ex_best, "ex_best_exp": ex_best_exp},
    }


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    for sym, meta in ASSET_UNIVERSE.items():
        print(f"Diagnosing {sym} ({meta['name']})...")
        df_1d = _clean(yf.download(sym, period="max", interval="1d", auto_adjust=True, progress=False))
        if df_1d.empty or len(df_1d) < 250:
            results[sym] = {"symbol": sym, "meta": meta, "grade": "C", "reason": "Insufficient historical data"}
            continue

        df_1d = add_indicators(df_1d)
        dna = compute_market_dna(df_1d, meta["base_cost"])
        sig_1d = generate_gr06_signals(df_1d)

        # Stage 1: Zero-tuning Gold-original 1D BUY-GR06
        orig_base = simulate_trades(df_1d, sig_1d, sl_mult=1.5, tp_r=3.0, ts_bars=20, cost_pct=meta["base_cost"])
        orig_2x = simulate_trades(df_1d, sig_1d, sl_mult=1.5, tp_r=3.0, ts_bars=20, cost_pct=meta["base_cost"] * 2.0)

        n = len(df_1d)
        split = int(n * 0.7)
        orig_oos = simulate_trades(df_1d.iloc[split:], sig_1d.iloc[split:], sl_mult=1.5, tp_r=3.0, ts_bars=20, cost_pct=meta["base_cost"])

        # Stage 2: A/B/C Classification
        if orig_base["trades"] >= 20 and orig_base["expectancy_r"] > 0.08 and orig_oos["expectancy_r"] > 0:
            grade = "A"
            adaptation = None
        elif dna.get("single_side_fric_pct_of_1r", 99) > 12.0 or (orig_base["expectancy_r"] < -0.15 and orig_oos["expectancy_r"] < -0.15):
            grade = "C"
            adaptation = None
        else:
            grade = "B"
            # Stage 3: Structural adaptation for B-grade (wider SL 2.0xATR for high-vol / equity drift)
            adaptation = run_4_gates(df_1d, generate_gr06_signals, meta["base_cost"], sl_mult=2.0, tp_r=2.5, ts_bars=25)
            if not adaptation["passed_all_4_gates"]:
                grade = "C"

        results[sym] = {
            "symbol": sym,
            "meta": meta,
            "dna": dna,
            "orig_1d_base": orig_base,
            "orig_1d_2x_slip": orig_2x,
            "orig_1d_oos": orig_oos,
            "grade": grade,
            "adaptation": adaptation,
        }

    out_path = DATA_DIR / "cross_asset_diagnosis.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved diagnosis to {out_path}")


if __name__ == "__main__":
    main()
