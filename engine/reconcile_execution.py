#!/usr/bin/env python3
"""
Execution Reconciliation Engine (Module 1)
Computes per-trade & rolling-20 actual round-trip friction (spread + slippage %)
and annualized swap %, comparing against backtest baselines (0.08% main, 0.03% Sniper, 5% swap).
"""

import json
from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
RECON_PATH = BASE_DIR / "logs" / "execution_reconciliation.csv"


def analyze_execution(csv_path: Path = RECON_PATH) -> dict:
    if not csv_path.exists():
        return {"trades": 0, "alerts": ["execution_reconciliation.csv not found"]}

    df = pd.read_csv(csv_path)
    if df.empty:
        return {"trades": 0, "avg_cost_pct": 0.0, "rolling20_cost_pct": 0.0, "avg_ann_swap_pct": 0.0, "alerts": [], "records": []}

    for col in ["spread_pct", "actual_slippage_pct", "actual_swap_usd", "hold_days", "actual_entry_px"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["total_friction_pct"] = df["spread_pct"] + df["actual_slippage_pct"]
    # Approximate annualized swap % assuming $10,000 notional per trade if not specified
    df["ann_swap_pct"] = df.apply(
        lambda r: (r["actual_swap_usd"] / 10000.0) * (365.0 / max(1.0, r["hold_days"])) * 100.0 if r["hold_days"] > 0 else 0.0,
        axis=1,
    )

    avg_cost = round(float(df["total_friction_pct"].mean()), 4)
    roll20_cost = round(float(df["total_friction_pct"].tail(20).mean()), 4)
    avg_swap = round(float(df["ann_swap_pct"].mean()), 2)

    alerts = []
    if roll20_cost > 0.12:
        alerts.append("🔴 【強制暫停 30m Sniper｜滑點已吞噬邊際】（滾動真實成本 > 0.12%）")
    elif roll20_cost > 0.08:
        alerts.append("🟡 警告：真實平均成本 > 0.08%，請重新用真實成本重跑 `30m Sniper` 期望值。")

    high_slip = df[df["actual_slippage_pct"] > 0.15]
    for _, row in high_slip.iterrows():
        alerts.append(f"⚠️ 單筆滑點 > 0.15%：發生於 `{row['date']}`（{row['asset']} {row['timeframe']}，滑點 {row['actual_slippage_pct']:.3f}%），請檢查是否誤踩新聞黑窗或低流動時段。")

    return {
        "trades": int(len(df)),
        "avg_cost_pct": avg_cost,
        "rolling20_cost_pct": roll20_cost,
        "avg_ann_swap_pct": avg_swap,
        "baseline_main_pct": 0.08,
        "baseline_sniper_pct": 0.03,
        "baseline_swap_pct": 5.0,
        "alerts": alerts,
        "records": df[["date", "asset", "timeframe", "total_friction_pct", "actual_slippage_pct", "ann_swap_pct"]].to_dict(orient="records"),
    }


if __name__ == "__main__":
    print(json.dumps(analyze_execution(), indent=2, ensure_ascii=False))
